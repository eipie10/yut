"""MaskablePPO + 과거 체크포인트 풀(PFSP) 셀프플레이 학습.

    cd yut_rl
    python -m selfplay.train --run runs/sp1 --total-steps 2000000

한 '세대(generation)' = gen-steps 만큼 PPO 학습 → 체크포인트를 풀에 추가 → 상대 분포 갱신.
학습 중 매 판의 승패로 상대별 승률을 추적하고, 그 승률로 PFSP 가중치를 정한다.
eval-every 세대마다 random/greedy 상대로 수백~수천 판 평가해서 metrics.csv 에 기록한다.
보상은 기본적으로 승 +1 / 패 -1 만 쓴다 (--progress-reward 로 약한 shaping 추가 가능).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import get_context
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from yut_env import YutConfig, YutEnv  # noqa: E402
from yut_env.policies import POLICIES  # noqa: E402

from selfplay.agents import NumpyPolicy, export_policy  # noqa: E402
from selfplay.arena import play_match, wilson_ci  # noqa: E402
from selfplay.pool import OpponentPool, resolve_policy  # noqa: E402


try:
    import tensorboard  # noqa: F401
    _HAS_TB = True
except ImportError:  # tensorboard 가 없으면 로그 없이 진행
    _HAS_TB = False


class SelfPlayYutEnv(YutEnv):
    """매 판 시작 시 상대 분포에서 상대를 하나 뽑는 YutEnv."""

    def __init__(self, **kw):
        super().__init__(opponent=self._opp_move, **kw)
        self._entries: List[Tuple[str, str]] = [("random", "random")]
        self._probs = np.array([1.0])
        self._cache: Dict[str, object] = {}
        self.opp_id, self._opp = "random", POLICIES["random"]

    def _opp_move(self, game, legal):
        return self._opp(game, legal)

    def set_opponents(self, entries, probs) -> None:
        self._entries = [tuple(e) for e in entries]
        self._probs = np.asarray(probs, dtype=np.float64)
        live = {src for _, src in self._entries}
        self._cache = {k: v for k, v in self._cache.items() if k in live}

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            super().reset(seed=seed)  # np_random 시드 고정용
        i = int(self.np_random.choice(len(self._entries), p=self._probs))
        self.opp_id = self._entries[i][0]
        self._opp = resolve_policy(self._entries[i], self._cache)
        obs, info = super().reset(options=options)
        if self.game.is_over():  # 상대가 에이전트 첫 결정 전에 이겨버린 경우는 사실상 없음
            pass
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if term or trunc:
            g = self.game
            info["sp_result"] = (self.opp_id, 0.5 if g.winner is None else float(g.winner == self.agent))
        return obs, r, term, trunc, info


class PoolStatsCallback(BaseCallback):
    def __init__(self, pool: OpponentPool):
        super().__init__()
        self.pool = pool
        self.results: List[float] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "sp_result" in info:
                oid, outcome = info["sp_result"]
                self.pool.record(oid, outcome)
                self.results.append(outcome)
        return True


def _eval_worker(args):
    npz, opp, n, seed = args
    agent = NumpyPolicy(npz, deterministic=True)
    return play_match(agent, POLICIES[opp], n, seed=seed)


def quick_eval(npz: str, n_games: int, workers: int, seed: int) -> Dict[str, Tuple[float, float, float]]:
    out = {}
    chunks = max(1, workers)
    per = int(np.ceil(n_games / chunks))
    with get_context("spawn").Pool(workers) as mp:
        for opp in ("random", "greedy"):
            jobs = [(npz, opp, per, seed + 1_000_000 * k) for k in range(chunks)]
            res = np.concatenate(mp.map(_eval_worker, jobs))
            lo, hi = wilson_ci(res.sum(), len(res))
            out[opp] = (float(res.mean()), lo, hi)
    return out


def make_env(rank: int, progress_reward: float):
    def _f():
        env = SelfPlayYutEnv(config=YutConfig(), progress_reward=progress_reward)
        env.reset(seed=12345 + rank)
        return env
    return _f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/selfplay")
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--gen-steps", type=int, default=50_000, help="세대당 학습 스텝 (체크포인트 간격)")
    ap.add_argument("--n-envs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n-steps", type=int, default=1024, help="환경당 rollout 길이")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--net", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--progress-reward", type=float, default=0.0)
    ap.add_argument("--p-latest", type=float, default=0.35)
    ap.add_argument("--p-baseline", type=float, default=0.10)
    ap.add_argument("--pool-size", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=2, help="몇 세대마다 baseline 평가할지 (0=안 함)")
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-vs-greedy", type=float, default=None,
                    help="평가에서 greedy 상대 승률의 95%% 신뢰구간 하한이 이 값을 넘으면 학습 종료 (예: 0.5)")
    ap.add_argument("--init", default=None, help="사전학습 모델(.zip)의 가중치로 시작 (selfplay.pretrain)")
    ap.add_argument("--resume", action="store_true", help="run 폴더의 마지막 모델/풀에서 이어서 학습")
    args = ap.parse_args()

    torch.set_num_threads(1)
    ckpt_dir = os.path.join(args.run, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    pool_path = os.path.join(args.run, "pool.json")
    metrics_path = os.path.join(args.run, "metrics.csv")
    pool_kw = dict(p_latest=args.p_latest, p_baseline=args.p_baseline, max_size=args.pool_size)

    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    venv = vec_cls([make_env(i, args.progress_reward) for i in range(args.n_envs)])

    if args.resume and os.path.exists(os.path.join(args.run, "latest.zip")):
        model = MaskablePPO.load(os.path.join(args.run, "latest.zip"), env=venv)
        pool = OpponentPool.load(pool_path, **pool_kw)
        gen = len([f for f in os.listdir(ckpt_dir) if f.endswith(".npz")]) - 1
        print(f"[resume] 세대 {gen}, 스텝 {model.num_timesteps}")
    else:
        with open(os.path.join(args.run, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
        model = MaskablePPO(
            "MlpPolicy", venv, learning_rate=args.lr, n_steps=args.n_steps,
            batch_size=args.batch_size, gamma=args.gamma, gae_lambda=0.95,
            ent_coef=args.ent_coef, n_epochs=6, clip_range=0.2, seed=args.seed,
            policy_kwargs=dict(net_arch=dict(pi=args.net, vf=args.net)), verbose=0,
            tensorboard_log=os.path.join(args.run, "tb") if _HAS_TB else None,
        )
        if args.init:
            model.policy.load_state_dict(MaskablePPO.load(args.init, device="cpu").policy.state_dict())
            print(f"[init] {args.init} 가중치로 시작", flush=True)
        pool = OpponentPool(**pool_kw)
        gen = 0
        npz = os.path.join(ckpt_dir, "gen_000.npz")
        export_policy(model, npz)
        pool.add("gen_000", npz)

    cb = PoolStatsCallback(pool)
    new_file = not os.path.exists(metrics_path)
    mf = open(metrics_path, "a", newline="")
    writer = csv.writer(mf)
    if new_file:
        writer.writerow(["gen", "timesteps", "minutes", "train_winrate", "pool_size",
                         "vs_random", "vs_random_lo", "vs_random_hi",
                         "vs_greedy", "vs_greedy_lo", "vs_greedy_hi"])
    t0 = time.time()

    while model.num_timesteps < args.total_steps:
        entries, probs = pool.distribution()
        venv.env_method("set_opponents", entries, probs.tolist())
        cb.results.clear()
        model.learn(total_timesteps=args.gen_steps, reset_num_timesteps=False,
                    callback=cb, tb_log_name="ppo")
        gen += 1
        oid = f"gen_{gen:03d}"
        npz = os.path.join(ckpt_dir, oid + ".npz")
        export_policy(model, npz)
        model.save(os.path.join(ckpt_dir, oid + ".zip"))
        model.save(os.path.join(args.run, "latest.zip"))
        pool.add(oid, npz)
        pool.save(pool_path)

        train_wr = float(np.mean(cb.results)) if cb.results else float("nan")
        row = [gen, model.num_timesteps, round((time.time() - t0) / 60, 2), round(train_wr, 4),
               len(pool.checkpoints)]
        msg = (f"[세대 {gen:3d}] 스텝 {model.num_timesteps:>9,}  학습 중 승률 {train_wr:.3f} "
               f"({len(cb.results)}판)  풀 {len(pool.checkpoints)}개")
        if args.eval_every and gen % args.eval_every == 0:
            ev = quick_eval(npz, args.eval_games, args.n_envs, seed=10_000_000 + gen)
            for opp in ("random", "greedy"):
                row += [round(v, 4) for v in ev[opp]]
                msg += f"  vs {opp} {ev[opp][0]:.3f} [{ev[opp][1]:.3f}, {ev[opp][2]:.3f}]"
        else:
            row += [""] * 6
        writer.writerow(row)
        mf.flush()
        print(msg, flush=True)
        print(f"           상대 분포 상위: {pool.summary()}", flush=True)
        if (args.stop_vs_greedy is not None and len(row) > 5 and row[8] != ""
                and row[9] > args.stop_vs_greedy):
            print(f"[종료] greedy 상대 승률 하한 {row[9]:.3f} > {args.stop_vs_greedy}", flush=True)
            break

    mf.close()
    venv.close()


if __name__ == "__main__":
    main()
