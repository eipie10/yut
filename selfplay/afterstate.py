"""afterstate 가치망 (논문 송승규 외 2024, NHN FORWARD 2022 발표와 같은 방식).

윷놀이는 '던지기'와 '말 옮기기'가 분리돼 있어서, 말을 옮긴 직후 상태(afterstate)는 운 없이 결정된다.
그 상태의 승률 V(afterstate) 만 잘 배우면, 둘 수 있는 수들의 afterstate 를 바로 비교해 가장 좋은 수를 고를 수 있다.

- 인코딩: 옮긴 플레이어 시점의 encode_observation (남은 윷 결과·던질 권리 포함 → 내 턴이 이어지는지 구분됨)
- 정책 (budget=0): 낙이 없으면 던질 수 있을 때 먼저 던지고, 옮길 때는 V(afterstate) 최대인 수
- budget=1: 이번 턴에 남은 윷 결과를 모든 순서로 조합 + 내 추가 던지기는 확률로 기댓값
- budget=2: 거기에 턴이 끝난 뒤 상대의 첫 던지기 결과별 최선의 응수까지 기댓값으로 본다
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from yut_env.env import encode_observation
from yut_env.game import YutGame
from yut_env.rules import MO, YUT

from .search import _clone


class AfterstateValue:
    """numpy MLP (ReLU 은닉층, tanh 출력). 배치 평가 지원."""

    def __init__(self, path: Optional[str] = None, layers=None):
        if path is not None:
            d = np.load(path)
            layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_layers"]))]
        self.layers = layers

    def __call__(self, X: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(X)
        for W, b in self.layers[:-1]:
            x = np.maximum(x @ W.T + b, 0.0)
        W, b = self.layers[-1]
        return np.tanh(x @ W.T + b)[:, 0]

    def save(self, path: str) -> None:
        arrays = {}
        for i, (W, b) in enumerate(self.layers):
            arrays[f"W{i}"], arrays[f"b{i}"] = W, b
        np.savez(path, n_layers=len(self.layers), activation="ReLU", output="tanh", **arrays)


def _turn_continues(g: YutGame) -> bool:
    return g.winner is None and bool(g.legal_actions())


class AfterstatePolicy:
    """policy(game, legal) -> action."""

    def __init__(self, value, budget: int = 0, epsilon: float = 0.0, name: Optional[str] = None):
        self.v = value if isinstance(value, AfterstateValue) else AfterstateValue(value)
        self.budget, self.epsilon = budget, epsilon
        self.name = name or f"afterstate{budget}"
        self._outcomes = None
        self.last_after: Optional[np.ndarray] = None  # 직전에 고른 수의 afterstate 인코딩 (학습용)

    # ---------------------------------------------------------------- 공통
    def outcomes(self, config):
        if self._outcomes is None:
            dist = config.result_distribution()
            tot = sum(dist.values())
            nak = config.nak_prob
            self._outcomes = [(r, (1 - nak) * p / tot) for r, p in dist.items() if p > 0]
            if nak > 0:
                self._outcomes.append((None, nak))
        return self._outcomes

    @staticmethod
    def _throw(g: YutGame, r) -> YutGame:
        c = _clone(g)
        c.throws_owed -= 1
        if r is None:
            c.pending, c.throws_owed = [], 0
        else:
            c.pending.append(r)
            if c.config.extra_throw_on_yut_mo and r in (YUT, MO):
                c.throws_owed += 1
        return c

    def _children(self, g: YutGame, moves: List[int]):
        """각 수의 afterstate 와 (끝났으면) 확정값."""
        me = g.current_player
        kids, fixed = [], []
        for a in moves:
            c = _clone(g)
            c.apply_action(a)
            kids.append(c)
            fixed.append(None if c.winner is None else (1.0 if c.winner == me else -1.0))
        return kids, fixed

    def _leaf(self, kids: List[YutGame], fixed, me: int) -> np.ndarray:
        vals = np.array([f if f is not None else 0.0 for f in fixed], dtype=np.float64)
        idx = [i for i, f in enumerate(fixed) if f is None]
        if idx:
            X = np.stack([encode_observation(kids[i], me) for i in idx])
            vals[idx] = self.v(X)
        return vals

    # ---------------------------------------------------------------- 탐색
    def _node(self, g: YutGame, me: int, budget: int) -> float:
        """g: me 가 이어서 결정하는 상태(남은 결과/던질 권리 있음). me 시점 값."""
        legal = g.legal_actions()
        moves = [a for a in legal if a != g.throw_action]
        best = -np.inf
        if g.throws_owed > 0 and (g.config.nak_prob > 0 or not moves):
            best = self._chance(g, me, budget)
            if g.config.nak_prob == 0 or not moves:
                return best
        if moves:
            kids, fixed = self._children(g, moves)
            best = max(best, float(np.max(self._q(kids, fixed, me, budget))))
        return best

    def _q(self, kids, fixed, me: int, budget: int) -> np.ndarray:
        vals = self._leaf(kids, fixed, me)
        if budget <= 0:
            return vals
        for i, (c, f) in enumerate(zip(kids, fixed)):
            if f is not None:
                continue
            if _turn_continues(c):
                vals[i] = self._node(c, me, budget)
            elif budget >= 2:
                vals[i] = self._opp_reply(c, me)
        return vals

    def _chance(self, g: YutGame, me: int, budget: int) -> float:
        total = 0.0
        for r, p in self.outcomes(g.config):
            c = self._throw(g, r)
            if _turn_continues(c):
                total += p * (self._node(c, me, budget - 1) if budget > 0
                              else self._greedy_value(c, me))
            else:  # 낙이거나 옮길 수 없음 → 턴 종료 상태
                c.pending, c.throws_owed = [], 0
                total += p * float(self.v(encode_observation(c, me))[0])
        return total

    def _greedy_value(self, g: YutGame, me: int) -> float:
        moves = [a for a in g.legal_actions() if a != g.throw_action]
        if not moves:
            return float(self.v(encode_observation(g, me))[0])
        kids, fixed = self._children(g, moves)
        return float(np.max(self._leaf(kids, fixed, me)))

    def _opp_reply(self, c: YutGame, me: int) -> float:
        """내 턴이 끝난 afterstate c 에서 상대의 첫 던지기 결과별 최선 응수(상대 afterstate 값)의 기댓값."""
        g = _clone(c)
        g.end_turn()
        g.turn_count += 1
        g.throws_owed = 1
        opp = g.current_player
        total = 0.0
        for r, p in self.outcomes(g.config):
            t = self._throw(g, r)
            if _turn_continues(t):
                if t.throws_owed > 0 and t.config.nak_prob == 0:
                    # 상대도 먼저 던질 것이므로 지금 afterstate(던지기 전)로 근사
                    v_opp = float(self.v(encode_observation(t, opp))[0])
                else:
                    v_opp = self._greedy_value(t, opp)
            else:
                t.pending, t.throws_owed = [], 0
                v_opp = float(self.v(encode_observation(t, opp))[0])
            total += p * (-v_opp)
        return total

    # ---------------------------------------------------------------- 정책
    def __call__(self, game: YutGame, legal: List[int]) -> int:
        moves = [a for a in legal if a != game.throw_action]
        if game.throw_action in legal and (game.config.nak_prob == 0 or not moves):
            self.last_after = None
            return int(game.throw_action)
        me = game.current_player
        g = _clone(game)
        kids, fixed = self._children(g, moves)
        if self.epsilon and game.rng.random() < self.epsilon:
            i = int(game.rng.integers(len(moves)))
        elif len(moves) == 1:
            i = 0
        else:
            q = self._q(kids, fixed, me, self.budget)
            if game.throw_action in legal:  # 낙이 있을 때: 먼저 던지기 vs 옮기기
                qt = self._chance(g, me, self.budget)
                if qt > q.max():
                    self.last_after = None
                    return int(game.throw_action)
            i = int(np.argmax(q))
        self.last_after = encode_observation(kids[i], me) if fixed[i] is None else None
        return int(moves[i])
