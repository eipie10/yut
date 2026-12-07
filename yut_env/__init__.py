"""윷놀이 Gymnasium 환경.

    import gymnasium as gym
    import yut_env
    env = gym.make("Yut-v0", opponent="random")
"""

from gymnasium.envs.registration import register

from .env import YutEnv, encode_observation, observation_size
from .game import MoveInfo, YutGame
from .policies import POLICIES, greedy_policy, random_policy
from .render import render_text
from .rules import (
    BACKDO, DO, FINISHED, GAE, GEOL, HOME, MO, RESULT_NAMES, YUT, YutConfig,
)

register(id="Yut-v0", entry_point="yut_env.env:YutEnv")

__all__ = [
    "YutEnv", "YutGame", "YutConfig", "MoveInfo", "encode_observation", "observation_size",
    "random_policy", "greedy_policy", "POLICIES", "render_text",
    "HOME", "FINISHED", "BACKDO", "DO", "GAE", "GEOL", "YUT", "MO", "RESULT_NAMES",
]
