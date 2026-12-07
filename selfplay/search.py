"""학습된 정책/가치망 위에 윷 결과에 대한 기댓값 탐색(expectimax)을 얹은 정책.

TD-Gammon 이 주사위 결과를 펼쳐 1~2수 앞을 본 것과 같은 방식이다.

- 내 결정 노드: 가능한 수 중 최댓값 (깊은 곳에서는 정책망 상위 top_k 수만)
- 던지기 노드(확률 노드): 도/개/걸/윷/모/빽도(/낙) 각각의 확률로 가중평균
- 상대 결정 노드 / 깊이 한계의 내 결정 노드: 가치망으로 평가 (상대 시점 값은 부호를 뒤집음)

budget 은 '내 쪽에서 펼칠 던지기 노드 수'다. budget=1 이면 이번 턴의 남은 수 + 먼저 던지기 1번 +
턴이 끝난 뒤 상대의 첫 던지기까지 펼친다.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from yut_env.env import encode_observation
from yut_env.game import YutGame
from yut_env.rules import MO, YUT

from .agents import NumpyPolicy, _ACTS


def export_value(model, path: str) -> None:
    """sb3 MaskablePPO 모델의 가치망(critic) 부분을 .npz 로 저장."""
    import torch.nn as nn

    pol = model.policy
    arrays, act_name, i = {}, "Tanh", 0
    for layer in list(pol.mlp_extractor.value_net) + [pol.value_net]:
        if isinstance(layer, nn.Linear):
            arrays[f"W{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
            arrays[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
            i += 1
        else:
            act_name = type(layer).__name__
    np.savez(path, n_layers=i, activation=act_name, **arrays)


class NumpyValue:
    def __init__(self, path: str):
        d = np.load(path)
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(int(d["n_layers"]))]
        self.act = _ACTS[str(d["activation"])]
        self.out_tanh = "output" in d and str(d["output"]) == "tanh"

    def __call__(self, obs: np.ndarray) -> float:
        x = obs
        for W, b in self.layers[:-1]:
            x = self.act(W @ x + b)
        W, b = self.layers[-1]
        y = float((W @ x + b)[0])
        return float(np.tanh(y)) if self.out_tanh else float(np.clip(y, -1.0, 1.0))


def _clone(g: YutGame) -> YutGame:
    c = object.__new__(YutGame)
    c.config = g.config
    c.rng = g.rng
    c.pos = g.pos.copy()
    c.came_from = [list(x) for x in g.came_from]
    c.current_player = g.current_player
    c.pending = list(g.pending)
    c.throws_owed = g.throws_owed
    c.turn_count = g.turn_count
    c.winner = g.winner
    c.throw_log, c.history = [], []
    c._auto_throw = lambda: None  # 탐색 중에는 무작위로 던지지 않고 확률 노드로 직접 펼친다
    return c


class SearchPolicy:
    """policy(game, legal) -> action. 정책망 + 가치망 + 기댓값 탐색."""

    def __init__(self, policy_path: str, value_path: str, budget: int = 1, top_k: int = 4,
                 name: Optional[str] = None):
        self.pi = NumpyPolicy(policy_path, deterministic=True)
        self.v = NumpyValue(value_path)
        self.budget, self.top_k = budget, top_k
        self.name = name or f"search{budget}"
        self.evals = 0
        self._outcomes: Optional[List[Tuple[Optional[int], float]]] = None

    def outcomes(self, config) -> List[Tuple[Optional[int], float]]:
        if self._outcomes is None:
            dist = config.result_distribution()
            tot = sum(dist.values())
            nak = config.nak_prob
            out = [(r, (1 - nak) * p / tot) for r, p in dist.items() if p > 0]
            if nak > 0:
                out.append((None, nak))
            self._outcomes = out
        return self._outcomes

    # ---------------------------------------------------------------- 평가
    def _V(self, g: YutGame, me: int) -> float:
        self.evals += 1
        p = g.current_player
        v = self.v(encode_observation(g, p))
        return v if p == me else -v

    def _chance(self, g: YutGame, me: int, budget: int) -> float:
        """g.current_player 가 던져야 하는 상태 (throws_owed > 0)."""
        if budget < -1:
            return 0.0
        total = 0.0
        for r, p in self.outcomes(g.config):
            c = _clone(g)
            c.throws_owed -= 1
            if r is None:          # 낙: 이번 턴 결과 전부 취소
                c.pending, c.throws_owed = [], 0
            else:
                c.pending.append(r)
                if c.config.extra_throw_on_yut_mo and r in (YUT, MO):
                    c.throws_owed += 1
            total += p * self._value(c, me, budget - (g.current_player == me))
        return total

    def _value(self, g: YutGame, me: int, budget: int) -> float:
        if g.winner is not None:
            return 1.0 if g.winner == me else -1.0
        legal = g.legal_actions()
        moves = [a for a in legal if a != g.throw_action]
        if not moves:
            if g.throws_owed > 0:          # 옮길 수 없고 던질 권리만 있음 → 던지기
                return self._chance(g, me, budget)
            c = _clone(g)                  # 턴 종료 → 다음 플레이어가 던짐
            c.end_turn()
            c.turn_count += 1
            c.throws_owed = 1
            return self._chance(c, me, budget)
        if g.current_player != me or budget <= 0:
            return self._V(g, me)
        return max(self._q(g, a, me, budget) for a in self._candidates(g, legal))

    def _q(self, g: YutGame, a: int, me: int, budget: int) -> float:
        if a == g.throw_action:
            return self._chance(g, me, budget)
        c = _clone(g)
        c.apply_action(a)
        return self._value(c, me, budget)

    def _candidates(self, g: YutGame, legal: List[int]) -> List[int]:
        if len(legal) <= self.top_k:
            return legal
        lg = self.pi.logits(encode_observation(g, g.current_player))[legal]
        return [legal[i] for i in np.argsort(-lg)[: self.top_k]]

    # ---------------------------------------------------------------- 정책
    def __call__(self, game: YutGame, legal: List[int]) -> int:
        if len(legal) == 1:
            return int(legal[0])
        me = game.current_player
        g = _clone(game)
        qs = [self._q(g, a, me, self.budget) for a in legal]  # 루트에서는 모든 수를 본다
        return int(legal[int(np.argmax(qs))])
