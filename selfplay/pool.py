"""과거 체크포인트 풀과 PFSP(Prioritized Fictitious Self-Play) 상대 샘플링.

상대 분포 (기본값):
  - p_latest   : 가장 최근 체크포인트 (≈ 현재 자신과의 셀프플레이)
  - p_baseline : 고정 기준 상대 (random, greedy) — 기본기를 잊지 않도록
  - 나머지     : 과거 체크포인트 전체에서 PFSP 가중치로 샘플링
PFSP 가중치 f(w) = (1 - w)^power + eps  (w = 그 상대에 대한 최근 승률)
→ 자주 지는(어려운) 상대일수록 더 자주 뽑힌다 (AlphaStar 의 'hard' 가중치).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

BASELINES = ("random", "greedy")


@dataclass
class OpponentStats:
    wins: float = 0.0
    games: float = 0.0

    def update(self, outcome: float, decay: float) -> None:
        # 지수 감쇠 카운트: 에이전트가 변하므로 오래된 결과의 비중을 줄인다
        self.wins = self.wins * decay + outcome
        self.games = self.games * decay + 1.0

    def winrate(self, prior: float = 0.5, prior_games: float = 4.0) -> float:
        return (self.wins + prior * prior_games) / (self.games + prior_games)


@dataclass
class OpponentPool:
    p_latest: float = 0.35
    p_baseline: float = 0.10
    pfsp_power: float = 2.0
    pfsp_eps: float = 0.02
    max_size: int = 50                  # 풀 최대 크기 (넘으면 오래된 것부터 솎아냄, 첫 체크포인트는 유지)
    decay: float = 0.995
    checkpoints: List[Tuple[str, str]] = field(default_factory=list)  # (id, npz 경로)
    stats: Dict[str, OpponentStats] = field(default_factory=dict)

    # ---------------------------------------------------------------- 관리
    def add(self, opp_id: str, path: str) -> None:
        self.checkpoints.append((opp_id, path))
        self.stats.setdefault(opp_id, OpponentStats())
        if len(self.checkpoints) > self.max_size:
            # 첫 체크포인트와 최근 절반은 남기고, 나머지 중 가장 쉬운(승률 높은) 상대를 제거
            old = self.checkpoints[1:len(self.checkpoints) // 2]
            easiest = max(old, key=lambda c: self.stats[c[0]].winrate())
            self.checkpoints.remove(easiest)

    def record(self, opp_id: str, outcome: float) -> None:
        self.stats.setdefault(opp_id, OpponentStats()).update(outcome, self.decay)

    # ---------------------------------------------------------------- 샘플링 분포
    def distribution(self) -> Tuple[List[Tuple[str, str]], np.ndarray]:
        """[(id, 경로 또는 기준 상대 이름)], 확률."""
        entries: List[Tuple[str, str]] = [(b, b) for b in BASELINES]
        # 기준 상대끼리도 PFSP: 이미 쉽게 이기는 random 보다 어려운 greedy 를 더 자주
        bw = np.array([(1.0 - self.stats[b].winrate()) ** self.pfsp_power + self.pfsp_eps
                       if b in self.stats else 1.0 for b in BASELINES])
        probs = (bw / bw.sum() * self.p_baseline).tolist()
        if not self.checkpoints:
            return entries, np.full(len(entries), 1.0 / len(entries))
        latest = self.checkpoints[-1]
        past = self.checkpoints[:-1]
        p_latest = self.p_latest if past else 1.0 - self.p_baseline
        entries.append(latest)
        probs.append(p_latest)
        if past:
            w = np.array([(1.0 - self.stats[c[0]].winrate()) ** self.pfsp_power + self.pfsp_eps
                          for c in past])
            w = w / w.sum() * (1.0 - self.p_baseline - p_latest)
            entries.extend(past)
            probs.extend(w.tolist())
        p = np.asarray(probs)
        return entries, p / p.sum()

    # ---------------------------------------------------------------- 저장
    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "checkpoints": self.checkpoints,
                "stats": {k: [v.wins, v.games] for k, v in self.stats.items()},
            }, f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path: str, **kw) -> "OpponentPool":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        pool = cls(**kw)
        pool.checkpoints = [tuple(c) for c in d["checkpoints"]]
        pool.stats = {k: OpponentStats(*v) for k, v in d["stats"].items()}
        return pool

    def summary(self, top: int = 5) -> str:
        entries, p = self.distribution()
        order = np.argsort(-p)[:top]
        parts = []
        for i in order:
            oid = entries[i][0]
            wr = self.stats[oid].winrate() if oid in self.stats else float("nan")
            parts.append(f"{oid}(p={p[i]:.2f}, 승률~{wr:.2f})")
        return ", ".join(parts)


def resolve_policy(entry: Tuple[str, str], cache: Dict[str, object]):
    """(id, 경로/이름) → 정책 호출 객체. 프로세스별 캐시 사용."""
    from yut_env.policies import POLICIES
    from .agents import NumpyPolicy

    oid, src = entry
    if src in POLICIES:
        return POLICIES[src]
    if src not in cache:
        cache[src] = NumpyPolicy(src, deterministic=False, name=oid)
    return cache[src]
