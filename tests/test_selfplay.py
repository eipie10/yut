import numpy as np
import pytest

from selfplay.arena import bradley_terry_elo, play_match, wilson_ci
from selfplay.pool import OpponentPool
from yut_env.policies import greedy_policy, random_policy


def test_pool_distribution_and_pfsp():
    pool = OpponentPool(p_latest=0.4, p_baseline=0.1)
    for i in range(4):
        pool.add(f"gen_{i:03d}", f"/x/gen_{i:03d}.npz")
    for _ in range(50):
        pool.record("gen_000", 1.0)   # 쉬운 상대
        pool.record("gen_001", 0.0)   # 어려운 상대
    entries, p = pool.distribution()
    assert np.isclose(p.sum(), 1.0)
    prob = {e[0]: q for e, q in zip(entries, p)}
    assert np.isclose(prob["gen_003"], 0.4)
    assert np.isclose(prob["random"] + prob["greedy"], 0.1)
    assert prob["gen_001"] > prob["gen_002"] > prob["gen_000"]


def test_pool_pruning_keeps_first():
    pool = OpponentPool(max_size=5)
    for i in range(12):
        pool.add(f"gen_{i:03d}", "p")
    ids = [c[0] for c in pool.checkpoints]
    assert len(ids) == 5 and ids[0] == "gen_000" and ids[-1] == "gen_011"


def test_match_and_stats():
    r = play_match(greedy_policy, random_policy, 40, seed=1)
    assert len(r) == 40 and r.mean() > 0.6
    lo, hi = wilson_ci(30, 40)
    assert lo < 0.75 < hi
    wins = np.array([[0, 80], [20, 0]], float)
    games = np.array([[0, 100], [100, 0]], float)
    elo = bradley_terry_elo(["a", "random"], wins, games)
    assert elo["random"] == pytest.approx(1000)
    assert 200 < elo["a"] - 1000 < 280   # 80% 승률 ≈ +241 Elo


def test_numpy_policy_matches_sb3(tmp_path):
    sb3 = pytest.importorskip("sb3_contrib")
    import torch
    from selfplay.agents import NumpyPolicy, export_policy
    from yut_env import YutEnv

    env = YutEnv()
    model = sb3.MaskablePPO("MlpPolicy", env, n_steps=64, batch_size=32)
    path = str(tmp_path / "p.npz")
    export_policy(model, path)
    pol = NumpyPolicy(path)
    obs, _ = env.reset(seed=0)
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(obs[None]))
        ref = dist.distribution.logits.numpy()[0]
    lg = pol.logits(obs)
    ref_lg = ref - ref.max()
    np.testing.assert_allclose(lg - lg.max(), ref_lg, atol=1e-4)


def test_search_policy_plays_legal_games(tmp_path):
    sb3 = pytest.importorskip("sb3_contrib")
    from selfplay.agents import export_policy
    from selfplay.search import SearchPolicy, export_value
    from yut_env import YutEnv, YutConfig

    model = sb3.MaskablePPO("MlpPolicy", YutEnv(), n_steps=64, batch_size=32)
    pp, vp = str(tmp_path / "p.npz"), str(tmp_path / "v.npz")
    export_policy(model, pp)
    export_value(model, vp)
    for nak in (0.0, 0.1):
        sp = SearchPolicy(pp, vp, budget=1)
        r = play_match(sp, random_policy, 4, seed=3, config=YutConfig(nak_prob=nak))
        assert len(r) == 4 and sp.evals > 0


def test_paired_match_is_exactly_even_for_same_policy():
    r = play_match(greedy_policy, greedy_policy, 40, seed=7)
    assert r.mean() == 0.5


def test_afterstate_policy_runs(tmp_path):
    from selfplay.afterstate import AfterstatePolicy, AfterstateValue
    from yut_env import YutConfig
    rng = np.random.default_rng(0)
    layers = [(rng.normal(0, .1, (32, 166)).astype(np.float32), np.zeros(32, np.float32)),
              (rng.normal(0, .1, (1, 32)).astype(np.float32), np.zeros(1, np.float32))]
    path = str(tmp_path / "v.npz")
    AfterstateValue(layers=layers).save(path)
    for budget in (0, 1, 2):
        for nak in (0.0, 0.1):
            pol = AfterstatePolicy(path, budget=budget)
            r = play_match(pol, random_policy, 2, seed=1, config=YutConfig(nak_prob=nak))
            assert len(r) == 2
