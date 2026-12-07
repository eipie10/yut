"""랜덤 에이전트 데모.

    python examples/random_agent.py            # 한 판을 말판과 함께 보여주고 승률 통계 출력
    python examples/random_agent.py --games 2000 --opponent greedy --nak 0.05
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym  # noqa: E402

import yut_env  # noqa: E402,F401
from yut_env import FINISHED, HOME, RESULT_NAMES, YutConfig  # noqa: E402


def where(node: int) -> str:
    return "대기" if node == HOME else "남" if node == FINISHED else str(node)


def play_one_verbose(seed: int, config: YutConfig, opponent: str) -> None:
    env = gym.make("Yut-v0", config=config, opponent=opponent, render_mode="ansi")
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    game = env.unwrapped.game
    print(env.render())
    step = 0
    while True:
        legal = np.flatnonzero(info["action_mask"])
        a = int(rng.choice(legal))
        print(f"\n[{step}] 에이전트(A) 남은 결과 {info['pending']}, 던질 권리 {info['throws_owed']}"
              f" → {game.describe_action(a)}")
        obs, r, term, trunc, info = env.step(a)
        for m in info["opponent_moves"]:
            cap = f", A의 말 {len(m.captured)}개 잡음" if m.captured else ""
            print(f"     상대(B): [{RESULT_NAMES[m.result]}] {where(m.start)}→{where(m.dest)}{cap}")
        step += 1
        if step % 10 == 0 or term or trunc:
            print(env.render())
        if term or trunc:
            print(f"\n종료: 보상 {r:+.0f}, 승자 {'A(에이전트)' if info['winner'] == 0 else 'B(상대)'}")
            break


def win_rate(n_games: int, config: YutConfig, opponent: str) -> None:
    env = gym.make("Yut-v0", config=config, opponent=opponent)
    rng = np.random.default_rng(0)
    wins, steps, turns = 0, [], []
    for seed in range(n_games):
        obs, info = env.reset(seed=seed)
        n = 0
        while True:
            a = int(rng.choice(np.flatnonzero(info["action_mask"])))
            obs, r, term, trunc, info = env.step(a)
            n += 1
            if term or trunc:
                wins += r > 0
                steps.append(n)
                turns.append(info["turn"])
                break
    print(f"\n랜덤 에이전트 vs {opponent}: {n_games}판 승률 {wins / n_games:.1%}, "
          f"평균 결정 수 {np.mean(steps):.1f}, 평균 총 턴 {np.mean(turns):.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--opponent", default="random", choices=["random", "greedy"])
    ap.add_argument("--nak", type=float, default=0.0, help="낙 확률")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true", help="한 판 상세 출력 생략")
    args = ap.parse_args()
    cfg = YutConfig(nak_prob=args.nak)
    if not args.quiet:
        play_one_verbose(args.seed, cfg, args.opponent)
    win_rate(args.games, cfg, args.opponent)
