"""afterstate 가치망을 TD(λ) 셀프플레이로 학습 (TD-Gammon / 논문 송승규 외 2024 / NHN 발표 방식).

    python -m selfplay.train_td --run runs/td1 --games 1000000

한 epoch = 현재 가치망(= target network 역할)으로 --games-per-epoch 판 셀프플레이 (병렬)
         → 각 플레이어의 afterstate 열에 대해 TD(λ) 목표값 계산 → 가치망을 회귀로 업데이트.
탐험은 윷의 무작위성에 맡기고 작은 ε 만 둔다. --eval-every epoch 마다 greedy 상대 짝지은 평가.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # 대국 프로세스마다 BLAS 스레드가 늘어나 서로 CPU 를 뺏지 않도록

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from yut_env.game import YutGame  # noqa: E402
from yut_env.policies import greedy_policy  # noqa: E402
from yut_env.rules import YutConfig  # noqa: E402

from selfplay.afterstate import AfterstatePolicy, AfterstateValue  # noqa: E402
from selfplay.arena import match_ci, play_match  # noqa: E402


def _selfplay(args):
    layers, seed, n_games, lam, eps = args
    v = AfterstateValue(layers=layers)
    pol = AfterstatePolicy(v, budget=0, epsilon=eps)
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for k in range(n_games):
        g = YutGame(YutConfig())
        g.reset(seed=int(rng.integers(2**62)), first_player=k % 2)
        traj = {0: [], 1: []}
        while not g.is_over() and g.turn_count < g.config.max_turns:
            p = g.current_player
            g.start_turn()
            while not g.turn_done():
                a = pol(g, g.legal_actions())
                if pol.last_after is not None:
                    traj[p].append(pol.last_after)
                g.apply_action(a)
            if not g.is_over():
                g.end_turn()
        for p in (0, 1):
            xs = traj[p]
            if not xs:
                continue
            z = 0.0 if g.winner is None else (1.0 if g.winner == p else -1.0)
            xs = np.stack(xs)
            vals = v(xs)
            G = np.empty(len(xs), np.float32)
            nxt = z
            for t in range(len(xs) - 1, -1, -1):
                G[t] = nxt
                nxt = (1 - lam) * vals[t] + lam * G[t]   # 이전 afterstate 의 목표값
            X.append(xs)
            Y.append(G)
    return np.rint(np.concatenate(X) * 4).astype(np.uint8), np.concatenate(Y)


def _eval(args):
    layers, budget, n, seed = args
    return play_match(AfterstatePolicy(AfterstateValue(layers=layers), budget=budget),
                      greedy_policy, n, seed=seed)


def to_layers(net: nn.Sequential):
    return [(m.weight.detach().numpy().astype(np.float32).copy(),
             m.bias.detach().numpy().astype(np.float32).copy())
            for m in net if isinstance(m, nn.Linear)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/td1")
    ap.add_argument("--games", type=int, default=1_000_000, help="총 셀프플레이 판 수")
    ap.add_argument("--games-per-epoch", type=int, default=4000)
    ap.add_argument("--lam", type=float, default=0.7, help="TD(λ) 의 λ")
    ap.add_argument("--eps", type=float, default=0.02, help="무작위 수 확률 (탐험)")
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--passes", type=float, default=1.0, help="epoch 데이터를 몇 번 훑을지")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(args.run, "checkpoints"), exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, min(4, args.workers)))
    obs_dim = 166
    layers, d = [], obs_dim
    for h in args.net:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers += [nn.Linear(d, 1)]
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    epoch, games_done = 0, 0
    ck = os.path.join(args.run, "latest.pt")
    if args.resume and os.path.exists(ck):
        st = torch.load(ck)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"])
        epoch, games_done = st["epoch"], st["games"]
        print(f"[resume] epoch {epoch}, {games_done:,}판", flush=True)

    mpath = os.path.join(args.run, "metrics.csv")
    new = not os.path.exists(mpath)
    mf = open(mpath, "a", newline="")
    w = csv.writer(mf)
    if new:
        w.writerow(["epoch", "games", "minutes", "samples", "loss", "vs_greedy", "lo", "hi"])
    t0 = time.time()
    rng = np.random.default_rng(args.seed + epoch)
    chunks = args.workers * 2
    per = int(np.ceil(args.games_per_epoch / chunks))

    with get_context("spawn").Pool(args.workers) as mp:
        while games_done < args.games:
            lay = to_layers(net)
            parts = mp.map(_selfplay, [(lay, int(rng.integers(2**62)), per, args.lam, args.eps)
                                       for _ in range(chunks)])
            X = torch.from_numpy(np.concatenate([p[0] for p in parts])).float() / 4.0
            Y = torch.from_numpy(np.concatenate([p[1] for p in parts]))
            games_done += per * chunks
            epoch += 1
            n = len(Y)
            losses = []
            for _ in range(max(1, int(round(args.passes * n / args.batch)))):
                b = torch.from_numpy(rng.integers(n, size=args.batch))
                loss = ((torch.tanh(net(X[b]).squeeze(-1)) - Y[b]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            row = [epoch, games_done, round((time.time() - t0) / 60, 2), n, round(float(np.mean(losses)), 4)]
            msg = f"[epoch {epoch:4d}] {games_done:>9,}판  샘플 {n:,}  loss {np.mean(losses):.4f}"
            if args.eval_every and epoch % args.eval_every == 0:
                lay = to_layers(net)
                k = args.workers * 2
                res = np.concatenate(mp.map(_eval, [(lay, 0, args.eval_games // k // 2 * 2,
                                                     900_000_000 + epoch * 1000 + i) for i in range(k)]))
                m, lo, hi = match_ci(res)
                row += [round(m, 4), round(lo, 4), round(hi, 4)]
                msg += f"  vs greedy {m:.3f} [{lo:.3f}, {hi:.3f}]"
                AfterstateValue(layers=lay).save(os.path.join(args.run, "checkpoints", f"ep{epoch:04d}.npz"))
            else:
                row += ["", "", ""]
            w.writerow(row); mf.flush()
            print(msg, flush=True)
            AfterstateValue(layers=to_layers(net)).save(os.path.join(args.run, "value.npz"))
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                        "games": games_done}, ck)
    mf.close()


if __name__ == "__main__":
    main()
