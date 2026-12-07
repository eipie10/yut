"""상대(또는 베이스라인) 정책. 시그니처: policy(game, legal_actions) -> action"""

from __future__ import annotations

from typing import List

import numpy as np

from .game import YutGame
from .rules import FINISHED, HOME, distance_to_finish


def random_policy(game: YutGame, legal: List[int]) -> int:
    return int(legal[game.rng.integers(len(legal))])


def greedy_policy(game: YutGame, legal: List[int]) -> int:
    """간단한 휴리스틱.

    - 낙 확률이 0이면 던질 권리를 먼저 다 쓰고(정보가 많을수록 유리), 낙이 있으면 먼저 옮긴다.
    - 옮길 때: 잡기 > 나기 > 업기 > 남은 거리를 가장 많이 줄이는 수.
    """
    me = game.current_player
    c = game.config
    moves = [a for a in legal if a != game.throw_action]
    if game.throw_action in legal and (c.nak_prob == 0 or not moves):
        return game.throw_action

    opp_nodes = {
        int(game.pos[o, j]) for o in range(c.n_players) if o != me
        for j in range(c.n_pieces) if 0 <= game.pos[o, j] < FINISHED
    }
    best, best_score = moves[0], -np.inf
    for a in moves:
        _, piece, _ = game.decode_action(a)
        start, dest, came = game.preview(a)
        group = game._group(me, piece)
        score = 0.0
        if dest == FINISHED:
            score += 10.0 * len(group)
        elif dest in opp_nodes:
            score += 15.0
        if dest != FINISHED and any(
            game.pos[me, j] == dest for j in range(c.n_pieces) if j not in group
        ):
            score += 3.0
        before = distance_to_finish(start, game.came_from[me][piece], c)
        after = 0 if dest == FINISHED else distance_to_finish(dest, came, c)
        score += (before - after) * 0.5 * len(group)
        if start == HOME:
            score += 0.5
        score += game.rng.random() * 1e-3  # 동점 깨기
        if score > best_score:
            best, best_score = a, score
    return int(best)


POLICIES = {"random": random_policy, "greedy": greedy_policy}
