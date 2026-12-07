"""greedy 휴리스틱을 흉내내는 사전학습(behavior cloning) → 셀프플레이의 출발점.

AlphaGo 가 사람 기보로 먼저 지도학습한 뒤 셀프플레이로 넘어간 것과 같은 방식이다.
순수 셀프플레이만으로는 '낙이 없으면 먼저 던지기', '잡을 수 있으면 잡기' 같은 기본기를
승패 신호(±1)만으로 배우는 데 시간이 오래 걸려서, 출발점을 greedy 수준으로 끌어올린다.
정책은 greedy 의 수를 cross-entropy 로, 가치는 실제 대국 결과(할인)를 MSE 로 학습한다.

    python -m selfplay.pretrain --out runs/sp2/bc_init.zip --games 20000
    python -m selfplay.train --run runs/sp2 --init runs/sp2/bc_init.zip
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

from yut_env import YutConfig, YutEnv  # noqa: E402
from yut_env.env import encode_observation  # noqa: E402
from yut_env.game import YutGame  # noqa: E402
from yut_env.policies import greedy_policy  # noqa: E402


def _collect(args):
    """greedy(가끔 무작위 수) 끼리 대국하면서 양쪽 시점의 (관측, 마스크, greedy 수, 결과) 수집."""
    seed, n_games, eps, gamma = args
    rng = np.random.default_rng(seed)
    O, M, A, R = [], [], [], []
    for k in range(n_games):
        g = YutGame(YutConfig())
        g.reset(seed=int(rng.integers(2**62)), first_player=k % 2)
        traj = {0: [], 1: []}
        while not g.is_over() and g.turn_count < g.config.max_turns:
            p = g.current_player
            g.start_turn()
            while not g.turn_done():
                legal = g.legal_actions()
                target = greedy_policy(g, legal)
                if len(legal) > 1:
                    traj[p].append((encode_observation(g, p), g.action_mask(p).astype(bool), target))
                # 탐험: 가끔 무작위 수를 둬서 greedy 가 안 가는 상태도 보게 함 (라벨은 여전히 greedy 수)
                a = int(legal[rng.integers(len(legal))]) if rng.random() < eps else target
                g.apply_action(a)
            if not g.is_over():
                g.end_turn()
        for p in (0, 1):
            z = 0.0 if g.winner is None else (1.0 if g.winner == p else -1.0)
            n = len(traj[p])
            for i, (o, m, a) in enumerate(traj[p]):
                O.append(o); M.append(m); A.append(a); R.append(z * gamma ** (n - 1 - i))
    return (np.array(O, np.float32), np.array(M, bool), np.array(A, np.int64), np.array(R, np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--eps", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    per = int(np.ceil(args.games / args.workers))
    with get_context("spawn").Pool(args.workers) as mp:
        parts = mp.map(_collect, [(args.seed * 1000 + i, per, args.eps, args.gamma)
                                  for i in range(args.workers)])
    O, M, A, R = (np.concatenate([p[i] for p in parts]) for i in range(4))
    print(f"데이터: {len(A):,}개 결정 ({args.games:,}판)", flush=True)

    torch.manual_seed(args.seed)
    model = MaskablePPO("MlpPolicy", YutEnv(), gamma=args.gamma,
                        policy_kwargs=dict(net_arch=dict(pi=args.net, vf=args.net)))
    pol = model.policy
    opt = torch.optim.Adam(pol.parameters(), lr=args.lr)
    n = len(A)
    idx = np.random.default_rng(args.seed).permutation(n)
    val, tr = idx[: n // 20], idx[n // 20:]
    tO, tM, tA, tR = map(torch.as_tensor, (O, M, A, R))

    def forward(ix):
        feats = pol.extract_features(tO[ix])
        lp, lv = pol.mlp_extractor(feats)
        logits = pol.action_net(lp).masked_fill(~tM[ix], -1e8)
        return logits, pol.value_net(lv).squeeze(-1)

    for ep in range(args.epochs):
        pol.train()
        rng = np.random.default_rng(ep)
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 512)):
            logits, v = forward(b)
            loss = F.cross_entropy(logits, tA[b]) + 0.5 * F.mse_loss(v, tR[b])
            opt.zero_grad(); loss.backward(); opt.step()
        pol.eval()
        with torch.no_grad():
            logits, v = forward(val)
            acc = (logits.argmax(-1) == tA[val]).float().mean().item()
            vl = F.mse_loss(v, tR[val]).item()
        print(f"[epoch {ep + 1}] 검증 일치율 {acc:.3f}  가치 MSE {vl:.3f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    model.save(args.out)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
