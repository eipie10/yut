"""리그 평가: 기준 상대(random, greedy)와 체크포인트들을 총당전으로 붙여
승률(Wilson 95% CI)과 Bradley-Terry Elo(부트스트랩 95% CI)를 계산한다.

    cd yut_rl
    python -m selfplay.evaluate --run runs/sp1 --games 2000 --every 5

윷놀이는 운 요소가 커서 수백 판으로는 차이가 잘 안 보인다. 실력 비교에는 쌍마다 2000판 이상을 권장.
선공 유불리를 없애려고 선공을 번갈아가며 둔다.
결과는 run 폴더의 league.md / league.json 에 저장된다.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # 대국 프로세스마다 BLAS 스레드가 늘어나 서로 CPU 를 뺏지 않도록

import numpy as np  # noqa: E402

from yut_env.policies import POLICIES  # noqa: E402

from selfplay.agents import NumpyPolicy  # noqa: E402
from selfplay.arena import bradley_terry_elo, match_ci, play_match, wilson_ci  # noqa: E402


def _load(spec: str, stochastic: bool):
    if spec in POLICIES:
        return POLICIES[spec]
    if spec.startswith("after"):  # "after<깊이>:<afterstate 가치.npz>"
        from selfplay.afterstate import AfterstatePolicy
        head, val = spec.split(":", 1)
        return AfterstatePolicy(val, budget=int(head[len("after"):] or 0))
    if spec.startswith("search"):  # "search<깊이>:<정책.npz>:<가치.npz>"
        from selfplay.search import SearchPolicy
        head, pol, val = spec.split(":", 2)
        return SearchPolicy(pol, val, budget=int(head[len("search"):] or 1))
    return NumpyPolicy(spec, deterministic=not stochastic)


def _job(args):
    a, b, n, seed, stochastic, paired = args
    return play_match(_load(a, stochastic), _load(b, stochastic), n, seed=seed, paired=paired)


def select_checkpoints(ckpt_dir: str, every: int, gens=None):
    files = sorted(f for f in os.listdir(ckpt_dir) if re.fullmatch(r"gen_\d+\.npz", f))
    nums = [int(f[4:-4]) for f in files]
    if not nums or gens == []:  # 체크포인트가 없거나 --gens 를 빈 값으로 주면 --extra 만 평가
        return []
    if gens:
        keep = set(gens)
    else:
        keep = {g for g in nums if g % every == 0} | {nums[-1]}
    return [(f"gen_{g:03d}", os.path.join(ckpt_dir, f"gen_{g:03d}.npz")) for g in nums if g in keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--games", type=int, default=2000, help="쌍마다 대전 수")
    ap.add_argument("--every", type=int, default=5, help="몇 세대마다 체크포인트를 리그에 넣을지 (마지막은 항상 포함)")
    ap.add_argument("--gens", type=int, nargs="*", help="특정 세대만 지정")
    ap.add_argument("--extra", nargs="*", default=[],
                    help="플레이어 추가 (이름=경로.npz, 이름=search2:정책.npz:가치.npz, 이름=after1:가치.npz)")
    ap.add_argument("--stochastic", action="store_true", help="체크포인트를 확률적으로 두게 함 (기본: 최빈 수)")
    ap.add_argument("--unpaired", action="store_true", help="짝지은 평가 대신 판마다 새 난수")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    players = [("random", "random"), ("greedy", "greedy")]
    players += select_checkpoints(os.path.join(args.run, "checkpoints"), args.every, args.gens)
    for e in args.extra:
        name, path = e.split("=", 1)
        players.append((name, path))
    names = [p[0] for p in players]
    n = len(players)

    chunk = int(np.ceil(args.games / args.workers))
    jobs, owners = [], []
    for (i, a), (j, b) in itertools.combinations(enumerate(players), 2):
        for k in range(0, args.games, chunk):
            m = min(chunk, args.games - k)
            if m % 2:  # 선공 균형을 위해 짝수로
                m += 1
            jobs.append((a[1], b[1], m, args.seed + 7919 * (i * n + j) + k, args.stochastic,
                         not args.unpaired))
            owners.append((i, j))
    print(f"{n}명 총당전, 쌍마다 ~{args.games}판, 총 {sum(j[2] for j in jobs):,}판 ...", flush=True)
    with get_context("spawn").Pool(args.workers) as mp:
        results = mp.map(_job, jobs, chunksize=1)

    per_pair = {}
    for (i, j), r in zip(owners, results):
        per_pair.setdefault((i, j), []).append(r)
    per_pair = {k: np.concatenate(v) for k, v in per_pair.items()}

    wins = np.zeros((n, n))
    games = np.zeros((n, n))
    for (i, j), r in per_pair.items():
        wins[i, j], wins[j, i] = r.sum(), len(r) - r.sum()
        games[i, j] = games[j, i] = len(r)
    elo = bradley_terry_elo(names, wins, games)

    rng = np.random.default_rng(args.seed)
    boots = []
    for _ in range(args.bootstrap):
        bw = np.zeros((n, n))
        for (i, j), r in per_pair.items():
            s = rng.choice(r, size=len(r), replace=True).sum()
            bw[i, j], bw[j, i] = s, len(r) - s
        boots.append(bradley_terry_elo(names, bw, games, iters=300))
    elo_ci = {nm: (float(np.percentile([b[nm] for b in boots], 2.5)),
                   float(np.percentile([b[nm] for b in boots], 97.5))) for nm in names}

    order = sorted(range(n), key=lambda i: -elo[names[i]])
    lines = [f"# 리그 평가 ({args.run})", "",
             f"쌍마다 {int(games.max())}판, 체크포인트는 {'확률적' if args.stochastic else '최빈 수'} 플레이.",
             ("짝지은 평가: 같은 윷 결과로 선후공만 바꿔 2판씩." if not args.unpaired else "판마다 새 난수.") + " Elo 는 random = 1000 기준 Bradley-Terry 추정 (괄호는 부트스트랩 95% CI).", "",
             "| 순위 | 플레이어 | Elo | vs random | vs greedy |", "|---|---|---|---|---|"]
    ir, ig = names.index("random"), names.index("greedy")

    def cell(i, j):
        if i == j:
            return "-"
        r = per_pair[(i, j)] if (i, j) in per_pair else 1.0 - per_pair[(j, i)]
        m, lo, hi = match_ci(r, paired=not args.unpaired)
        return f"{m:.1%} [{lo:.1%}, {hi:.1%}]"

    for rank, i in enumerate(order, 1):
        nm = names[i]
        lines.append(f"| {rank} | {nm} | {elo[nm]:.0f} ({elo_ci[nm][0]:.0f}~{elo_ci[nm][1]:.0f}) "
                     f"| {cell(i, ir)} | {cell(i, ig)} |")
    lines += ["", "## 승률표 (행이 열에게 이긴 비율)", "",
              "| | " + " | ".join(names[i] for i in order) + " |",
              "|---" * (n + 1) + "|"]
    for i in order:
        lines.append(f"| {names[i]} | " + " | ".join(
            "-" if i == j else f"{wins[i, j] / games[i, j]:.0%}" for j in order) + " |")
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.run, "league.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(args.run, "league.json"), "w", encoding="utf-8") as f:
        json.dump({"names": names, "wins": wins.tolist(), "games": games.tolist(),
                   "elo": elo, "elo_ci": elo_ci}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
