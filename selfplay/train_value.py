"""전용 가치망 학습: 정책끼리 대량 셀프플레이 → 각 결정 상태의 최종 승패(±1)를 회귀.

PPO 의 가치망은 학습 중인 정책·섞인 상대 기준이라 부정확하다. 탐색의 품질은 잎 노드 평가에 달려 있으므로
최고 정책끼리 둔 대국 결과로 가치망을 따로 학습한다 (관측은 둘 차례인 플레이어 시점).

    python -m selfplay.train_value --policy runs/sp2/best.npz --out runs/sp2/value_v2.npz --games 100000
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from yut_env.env import encode_observation  # noqa: E402
from yut_env.game import YutGame  # noqa: E402
from yut_env.rules import YutConfig  # noqa: E402

from selfplay.agents import NumpyPolicy  # noqa: E402


def _collect(args):
    policy_path, seed, n_games = args
    pol = NumpyPolicy(policy_path, deterministic=False)  # 확률적으로 둬서 다양한 상태를 본다
    rng = np.random.default_rng(seed)
    O, Z = [], []
    for k in range(n_games):
        g = YutGame(YutConfig())
        g.reset(seed=int(rng.integers(2**62)), first_player=k % 2)
        states = []
        while not g.is_over() and g.turn_count < g.config.max_turns:
            p = g.current_player
            g.start_turn()
            while not g.turn_done():
                legal = g.legal_actions()
                if len(legal) > 1:
                    states.append((p, np.rint(encode_observation(g, p) * 4).astype(np.uint8)))
                g.apply_action(pol(g, legal))
            if not g.is_over():
                g.end_turn()
        for p, o in states:
            O.append(o)
            Z.append(0.0 if g.winner is None else (1.0 if g.winner == p else -1.0))
    return np.array(O, np.uint8), np.array(Z, np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    chunks = args.workers * 4
    per = int(np.ceil(args.games / chunks))
    with get_context("spawn").Pool(args.workers) as mp:
        parts = mp.map(_collect, [(args.policy, args.seed * 10_000 + i, per) for i in range(chunks)])
    O = np.concatenate([p[0] for p in parts])
    Z = np.concatenate([p[1] for p in parts])
    print(f"데이터: {len(Z):,}개 상태 ({per * chunks:,}판)", flush=True)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.workers)
    layers, d = [], O.shape[1]
    for h in args.net:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers += [nn.Linear(d, 1)]
    net = nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    n = len(Z)
    perm = np.random.default_rng(args.seed).permutation(n)
    val, tr = perm[: n // 50], perm[n // 50:]
    tO, tZ = torch.from_numpy(O), torch.from_numpy(Z)

    def pred(ix):
        return torch.tanh(net(tO[ix].float() / 4.0).squeeze(-1))

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * (len(tr) // 4096 + 1))
    for ep in range(args.epochs):
        rng = np.random.default_rng(ep)
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 4096)):
            loss = ((pred(b) - tZ[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            print(f"[epoch {ep + 1}] 검증 MSE {((pred(val) - tZ[val]) ** 2).mean().item():.4f}"
                  f"  (상수 예측 MSE {tZ[val].var().item():.4f})", flush=True)

    # NumpyValue 형식으로 저장 (출력은 tanh 대신 clip 으로 읽으므로 tanh 를 마지막 층에 반영할 수 없어 별도 표시)
    arrays, i = {}, 0
    for layer in net:
        if isinstance(layer, nn.Linear):
            arrays[f"W{i}"] = layer.weight.detach().numpy().astype(np.float32)
            arrays[f"b{i}"] = layer.bias.detach().numpy().astype(np.float32)
            i += 1
    np.savez(args.out, n_layers=i, activation="Tanh", output="tanh", **arrays)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
