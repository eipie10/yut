"""정책끼리 대전, 승률 신뢰구간, Bradley-Terry(Elo) 레이팅."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from yut_env.game import YutGame
from yut_env.rules import YutConfig

Policy = Callable[[YutGame, List[int]], int]


def play_game(p0: Policy, p1: Policy, seed: int, first_player: int,
              config: Optional[YutConfig] = None, throw_seeds=None) -> float:
    """p0 기준 결과: 1 승, 0 패, 0.5 무(max_turns 초과)."""
    g = YutGame(config or YutConfig())
    g.reset(seed=seed, first_player=first_player, throw_seeds=throw_seeds)
    pols = (p0, p1)
    while not g.is_over() and g.turn_count < g.config.max_turns:
        g.play_turn(pols[g.current_player])
    if g.winner is None:
        return 0.5
    return 1.0 if g.winner == 0 else 0.0


def play_match(p0: Policy, p1: Policy, n_games: int, seed: int = 0,
               config: Optional[YutConfig] = None, paired: bool = True) -> np.ndarray:
    """n_games 판, p0 기준 결과 배열.

    paired=True (기본): 짝지은 평가. 선공 자리용 윷 결과 열과 후공 자리용 윷 결과 열을 미리 정해 두고,
    같은 윷 결과로 두 정책의 선후공만 바꿔 2판씩 둔다 (논문 송승규 외 2024 방식).
    운의 영향이 상쇄돼서 같은 판 수로도 신뢰구간이 좁아지고, 같은 정책끼리는 정확히 50% 가 나온다.
    paired=False: 판마다 새 난수, 선공만 번갈아 둔다.
    """
    out = []
    for i in range(n_games):
        if paired:
            k = i // 2
            ts = [seed * 1_000_003 + 2 * k, seed * 1_000_003 + 2 * k + 1]  # [선공 자리, 후공 자리]
            if i % 2 == 0:
                out.append(play_game(p0, p1, seed=seed + k, first_player=0, config=config, throw_seeds=ts))
            else:
                out.append(1.0 - play_game(p1, p0, seed=seed + k, first_player=0, config=config,
                                           throw_seeds=ts))
        else:
            out.append(play_game(p0, p1, seed=seed + i, first_player=i % 2, config=config))
    return np.array(out)


def wilson_ci(wins: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """승률의 Wilson 95% 신뢰구간."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def match_ci(results: np.ndarray, paired: bool = True, z: float = 1.96) -> Tuple[float, float, float]:
    """(승률, 하한, 상한). paired 면 2판 묶음의 평균으로 표준오차를 계산 (짝지은 평가의 분산 감소 반영)."""
    r = np.asarray(results, dtype=float)
    if not paired or len(r) < 4:
        lo, hi = wilson_ci(r.sum(), len(r), z)
        return float(r.mean()), lo, hi
    m = len(r) // 2 * 2
    pairs = r[:m].reshape(-1, 2).mean(axis=1)
    se = pairs.std(ddof=1) / math.sqrt(len(pairs))
    mean = float(r.mean())
    return mean, max(0.0, mean - z * se), min(1.0, mean + z * se)


def bradley_terry_elo(names: Sequence[str], wins: np.ndarray, games: np.ndarray,
                      anchor: str = "random", anchor_elo: float = 1000.0,
                      iters: int = 2000) -> Dict[str, float]:
    """wins[i,j] = i 가 j 에게 이긴 수(무승부는 0.5), games[i,j] = 대전 수.

    MM 알고리즘으로 Bradley-Terry 강도를 MLE 추정 후 Elo 스케일(400 log10)로 변환.
    """
    n = len(names)
    w = wins + 0.5 * (games > 0)          # 전승/전패 발산 방지용 아주 약한 사전분포
    g = games + 1.0 * (games > 0)
    s = np.ones(n)
    for _ in range(iters):
        W = w.sum(axis=1)
        denom = np.array([sum(g[i, j] / (s[i] + s[j]) for j in range(n) if j != i and g[i, j] > 0)
                          for i in range(n)])
        new = W / np.maximum(denom, 1e-12)
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(s))) < 1e-10:
            s = new
            break
        s = new
    elo = 400.0 * np.log10(s)
    elo += anchor_elo - elo[list(names).index(anchor)]
    return dict(zip(names, elo.tolist()))
