"""(참고용 예시) sb3-contrib 의 MaskablePPO 로 학습하기.

    pip install sb3-contrib
    python examples/train_maskable_ppo.py

YutEnv 는 action_masks() 메서드를 제공하므로 MaskablePPO 가 그대로 합법 수만 고른다.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from sb3_contrib import MaskablePPO  # noqa: E402

from yut_env import YutConfig, YutEnv  # noqa: E402


def evaluate(model, opponent, n=300):
    env = YutEnv(YutConfig(), opponent=opponent)
    wins = 0
    for seed in range(n):
        obs, info = env.reset(seed=10_000 + seed)
        while True:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, r, t, tr, info = env.step(int(a))
            if t or tr:
                wins += r > 0
                break
    return wins / n


if __name__ == "__main__":
    env = YutEnv(YutConfig(), opponent="greedy", progress_reward=0.2)
    model = MaskablePPO("MlpPolicy", env, verbose=1, gamma=0.995, n_steps=4096, batch_size=256)
    model.learn(total_timesteps=500_000)
    model.save("yut_maskable_ppo")
    for opp in ("random", "greedy"):
        print(f"vs {opp}: 승률 {evaluate(model, opp):.1%}")
