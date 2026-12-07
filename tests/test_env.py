import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import yut_env  # noqa: F401  (Yut-v0 등록)
from yut_env import YutConfig, YutEnv


def run_episode(env, seed, rng):
    obs, info = env.reset(seed=seed)
    total, steps = 0.0, 0
    while True:
        assert env.observation_space.contains(obs)
        mask = info["action_mask"]
        assert mask.sum() > 0
        assert np.array_equal(mask.astype(bool), env.unwrapped.action_masks())
        a = int(rng.choice(np.flatnonzero(mask)))
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        if term or trunc:
            return total, steps, info


def test_check_env():
    check_env(YutEnv(illegal_action="penalize"), skip_render_check=True)


def test_gym_make_and_spaces():
    env = gym.make("Yut-v0")
    assert env.action_space.n == 6 * 4 * 2 + 1
    assert env.observation_space.shape == (166,)


@pytest.mark.parametrize("opponent", ["random", "greedy"])
def test_episodes_end_with_win_or_loss(opponent):
    env = YutEnv(opponent=opponent)
    rng = np.random.default_rng(0)
    for seed in range(20):
        total, steps, info = run_episode(env, seed, rng)
        assert total in (1.0, -1.0)
        assert info["winner"] in (0, 1)
        assert (total == 1.0) == (info["winner"] == 0)


def test_seed_determinism():
    def trajectory(seed):
        env = YutEnv()
        obs, info = env.reset(seed=seed)
        out = [obs]
        for _ in range(30):
            a = int(np.flatnonzero(info["action_mask"])[0])
            obs, r, t, tr, info = env.step(a)
            out.append(obs)
            if t or tr:
                break
        return np.array(out)

    assert np.array_equal(trajectory(3), trajectory(3))


def test_illegal_action_modes():
    env = YutEnv()
    obs, info = env.reset(seed=0)
    illegal = int(np.flatnonzero(info["action_mask"] == 0)[0])
    with pytest.raises(ValueError):
        env.step(illegal)
    env = YutEnv(illegal_action="penalize")
    obs, info = env.reset(seed=0)
    obs2, r, t, tr, info2 = env.step(illegal)
    assert r < 0 and np.array_equal(obs, obs2) and info2["illegal"]


def test_shaped_rewards_and_nak_variant_run():
    env = YutEnv(YutConfig(nak_prob=0.05), opponent="greedy",
                 progress_reward=0.5, capture_reward=0.1)
    rng = np.random.default_rng(1)
    for seed in range(5):
        run_episode(env, seed, rng)


def test_render_ansi():
    env = YutEnv(render_mode="ansi")
    env.reset(seed=0)
    text = env.render()
    assert "플레이어 A" in text and "남은 윷 결과" in text


def test_greedy_beats_random():
    env = YutEnv(opponent="random", first_player="random")
    from yut_env.policies import greedy_policy
    wins, n = 0, 200
    for seed in range(n):
        obs, info = env.reset(seed=seed)
        while True:
            g = env.unwrapped.game
            a = greedy_policy(g, g.legal_actions())
            obs, r, t, tr, info = env.step(a)
            if t or tr:
                wins += r > 0
                break
    assert wins / n > 0.55
