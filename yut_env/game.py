"""윷놀이 게임 엔진 (gymnasium과 무관한 순수 규칙 구현).

턴 진행
  - 턴이 시작되면 '던질 권리(throws_owed)'가 1 생기고, 첫 던지기는 자동으로 한다.
  - 윷/모가 나오면 throws_owed 가 1 늘어난다. 상대 말을 잡아도 1 늘어난다.
    단, 윷/모 결과로 잡은 경우에는 추가로 늘지 않는다 (윷/모로 잡으면 한 번만 더).
  - 플레이어는 매 결정마다
      (a) 모아 둔 결과(pending) 하나로 말 하나를 옮기거나 (지름길 여부 선택 포함)
      (b) 남은 던질 권리로 먼저 던질 수 있다 (THROW).
  - 낙이 나오면 아직 옮기지 않은 이번 턴 결과가 전부 취소되고 턴이 끝난다.
    이미 옮긴 말은 그대로다.
  - 던질 권리만 남고 옮길 수 있는 수가 없으면 자동으로 던진다.
  - 옮길 수 있는 수도, 던질 권리도 없으면 턴 종료 (쓸 수 없는 빽도는 버려짐).

행동(action) 인코딩
  move  : action = (result_index * n_pieces + piece) * 2 + shortcut   (0 .. 12*n_pieces-1)
          result_index: 0=빽도, 1=도, 2=개, 3=걸, 4=윷, 5=모
          piece       : 움직일 말 번호. 업힌 말 묶음은 그 칸의 가장 작은 번호 말로,
                        대기 중인 말은 가장 작은 번호 하나로만 표현 (중복 행동 제거)
          shortcut    : 1 = 지름길(참먹이 쪽), 0 = 바깥길/직진.
                        선택지가 실제로 갈리지 않는 칸에서는 shortcut=0 만 합법.
  throw : action = 12 * n_pieces (마지막 번호)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from .rules import (
    BACKDO, FINISHED, HOME, MO, RESULT_INDEX, RESULT_NAMES, RESULT_VALUES, YUT,
    YutConfig, can_choose_shortcut, distance_to_finish, move_piece, throw_sticks,
)

NUM_RESULTS = len(RESULT_VALUES)


@dataclass
class MoveInfo:
    player: int
    result: int
    shortcut: bool
    pieces: List[int]            # 함께 움직인 말들 (업힌 말 포함)
    start: int
    dest: int
    path: List[int]
    captured: List[Tuple[int, int]] = field(default_factory=list)  # (상대 플레이어, 말 번호)
    stacked: bool = False        # 도착 칸에서 내 말을 업었는지
    finished: int = 0            # 이번 수로 난 말 수


class YutGame:
    def __init__(self, config: Optional[YutConfig] = None, seed: Optional[int] = None):
        self.config = config or YutConfig()
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ 상태
    def reset(self, seed: Optional[int] = None, first_player: int = 0,
              throw_seeds: Optional[List[int]] = None) -> None:
        """throw_seeds: 플레이어별 윷 던지기 난수 시드 (짝지은 평가용). 없으면 self.rng 하나로 던진다."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.throw_rngs = (None if throw_seeds is None
                           else [np.random.default_rng(s) for s in throw_seeds])
        c = self.config
        self.pos = np.full((c.n_players, c.n_pieces), HOME, dtype=np.int64)
        self.came_from: List[List[Optional[int]]] = [
            [None] * c.n_pieces for _ in range(c.n_players)
        ]
        self.current_player = first_player
        self.pending: List[int] = []
        self.throws_owed = 0
        self.turn_count = 0
        self.winner: Optional[int] = None
        self.throw_log: List[Tuple[int, Optional[int]]] = []  # (플레이어, 결과 / None=낙)
        self.history: List[MoveInfo] = []

    @property
    def n_move_actions(self) -> int:
        return NUM_RESULTS * self.config.n_pieces * 2

    @property
    def throw_action(self) -> int:
        return self.n_move_actions

    @property
    def n_actions(self) -> int:
        return self.n_move_actions + 1

    def is_over(self) -> bool:
        return self.winner is not None

    def n_finished(self, player: int) -> int:
        return int(np.sum(self.pos[player] == FINISHED))

    # ------------------------------------------------------------------ 던지기
    def _throw(self) -> Optional[int]:
        assert self.throws_owed > 0
        self.throws_owed -= 1
        rng = self.rng if self.throw_rngs is None else self.throw_rngs[self.current_player]
        r = throw_sticks(rng, self.config)
        self.throw_log.append((self.current_player, r))
        if r is None:  # 낙: 옮기지 않은 결과 전부 취소, 턴 종료
            self.pending = []
            self.throws_owed = 0
            return None
        self.pending.append(r)
        if self.config.extra_throw_on_yut_mo and r in (YUT, MO):
            self.throws_owed += 1
        return r

    def _auto_throw(self) -> None:
        """결정할 것이 없으면(옮길 수 없고 던질 권리만 있으면) 자동으로 던진다."""
        while not self.is_over() and self.throws_owed > 0 and not self.legal_moves():
            self._throw()

    def start_turn(self) -> None:
        assert not self.pending and self.throws_owed == 0, "이전 턴이 끝나지 않음"
        self.turn_count += 1
        self.throws_owed = 1
        self._auto_throw()

    def turn_done(self) -> bool:
        return self.is_over() or not self.legal_actions()

    def end_turn(self) -> None:
        self.pending = []
        self.throws_owed = 0
        self.current_player = (self.current_player + 1) % self.config.n_players

    # ------------------------------------------------------------------ 합법 수
    def _group(self, player: int, piece: int) -> List[int]:
        """piece 와 함께 움직이는 말 목록."""
        p = self.pos[player, piece]
        if p == HOME or not self.config.allow_stacking:
            return [piece]
        return [i for i in range(self.config.n_pieces) if self.pos[player, i] == p]

    def _representatives(self, player: int) -> List[int]:
        """중복을 제거한 '움직일 수 있는 말' 대표 목록."""
        reps, seen_nodes, home_taken = [], set(), False
        for i in range(self.config.n_pieces):
            p = int(self.pos[player, i])
            if p == FINISHED:
                continue
            if p == HOME:
                if home_taken:
                    continue
                home_taken = True
            elif self.config.allow_stacking:
                if p in seen_nodes:
                    continue
                seen_nodes.add(p)
            reps.append(i)
        return reps

    def _can_move(self, player: int, piece: int, result: int) -> bool:
        p = int(self.pos[player, piece])
        if p == FINISHED:
            return False
        if result == BACKDO and p == HOME:
            if not self.config.backdo_home_to_board:
                return False
            # 판 위에 내 말이 하나도 없을 때만
            return not any(0 <= x < FINISHED for x in self.pos[player])
        return True

    def legal_moves(self, player: Optional[int] = None) -> List[int]:
        player = self.current_player if player is None else player
        if self.is_over():
            return []
        acts = []
        n = self.config.n_pieces
        for r in sorted(set(self.pending), key=lambda v: RESULT_INDEX[v]):
            for i in self._representatives(player):
                if not self._can_move(player, i, r):
                    continue
                base = (RESULT_INDEX[r] * n + i) * 2
                acts.append(base)  # shortcut = 0
                if r != BACKDO and can_choose_shortcut(int(self.pos[player, i]),
                                                       self.came_from[player][i]):
                    acts.append(base + 1)
        return acts

    def legal_actions(self, player: Optional[int] = None) -> List[int]:
        acts = self.legal_moves(player)
        if not self.is_over() and self.throws_owed > 0:
            acts.append(self.throw_action)
        return acts

    def action_mask(self, player: Optional[int] = None) -> np.ndarray:
        mask = np.zeros(self.n_actions, dtype=np.int8)
        mask[self.legal_actions(player)] = 1
        return mask

    def decode_action(self, action: int) -> Tuple[int, int, bool]:
        """move 행동 → (결과값, 말 번호, 지름길 여부)."""
        n = self.config.n_pieces
        shortcut = bool(action % 2)
        rest = action // 2
        return RESULT_VALUES[rest // n], rest % n, shortcut

    def encode_action(self, result: int, piece: int, shortcut: bool = False) -> int:
        return (RESULT_INDEX[result] * self.config.n_pieces + piece) * 2 + int(shortcut)

    def _resolve_shortcut(self, player: int, piece: int, shortcut: bool) -> bool:
        """shortcut=0 이 '선택지가 없는 칸'에서 쓰였을 때 실제 이동 방향."""
        node = int(self.pos[player, piece])
        if can_choose_shortcut(node, self.came_from[player][piece]):
            return shortcut
        # 선택지가 없는 칸: 모퉁이가 아니면 상관없고, 방(26에서 진입)은 참먹이 쪽뿐
        return True

    def preview(self, action: int, player: Optional[int] = None) -> Tuple[int, int, Optional[int]]:
        """move 행동을 했을 때 (출발, 도착, 도착 칸의 직전 칸). 상태는 바꾸지 않음."""
        player = self.current_player if player is None else player
        result, piece, sc = self.decode_action(action)
        start = int(self.pos[player, piece])
        sc = self._resolve_shortcut(player, piece, sc)
        dest, came, _ = move_piece(start, self.came_from[player][piece], result, self.config, sc)
        return start, dest, came

    # ------------------------------------------------------------------ 수 두기
    def apply_action(self, action: int) -> Optional[MoveInfo]:
        """행동 실행. THROW 면 None, move 면 MoveInfo 반환."""
        if action not in self.legal_actions():
            raise ValueError(f"불법 행동: {action} ({self.describe_action(action)})")
        if action == self.throw_action:
            self._throw()
            self._auto_throw()
            return None

        player = self.current_player
        c = self.config
        result, piece, sc = self.decode_action(action)
        sc = self._resolve_shortcut(player, piece, sc)
        group = self._group(player, piece)
        start = int(self.pos[player, piece])
        dest, came, path = move_piece(start, self.came_from[player][piece], result, c, sc)
        self.pending.remove(result)

        info = MoveInfo(player=player, result=result, shortcut=sc, pieces=group,
                        start=start, dest=dest, path=path)

        if dest != FINISHED:
            for op in range(c.n_players):  # 잡기
                if op == player:
                    continue
                for j in range(c.n_pieces):
                    if self.pos[op, j] == dest:
                        self.pos[op, j] = HOME
                        self.came_from[op][j] = None
                        info.captured.append((op, j))
            if c.allow_stacking:  # 업기
                info.stacked = any(
                    self.pos[player, j] == dest for j in range(c.n_pieces) if j not in group
                )

        for g in group:
            self.pos[player, g] = dest
            self.came_from[player][g] = None if dest == FINISHED else came
        if dest == FINISHED:
            info.finished = len(group)
        if info.stacked:  # 업힌 말 전체가 같은 '직전 칸'을 공유
            for j in range(c.n_pieces):
                if self.pos[player, j] == dest:
                    self.came_from[player][j] = came

        if self.n_finished(player) == c.n_pieces:
            self.winner = player
            self.pending = []
            self.throws_owed = 0
        else:
            # 잡으면 한 번 더. 단, 윷/모로 잡으면 윷/모로 이미 받은 한 번 더와 합쳐 '한 번만' 더 (고정 규칙)
            yut_mo_bonus_given = c.extra_throw_on_yut_mo and result in (YUT, MO)
            if info.captured and c.extra_throw_on_capture and not yut_mo_bonus_given:
                self.throws_owed += 1
            self._auto_throw()

        self.history.append(info)
        return info

    # ------------------------------------------------------------------ 편의
    def play_turn(self, policy: Callable[["YutGame", List[int]], int]) -> None:
        """현재 플레이어의 한 턴 전체를 policy 로 진행 (상대 에이전트용)."""
        self.start_turn()
        while not self.turn_done():
            self.apply_action(policy(self, self.legal_actions()))
        if not self.is_over():
            self.end_turn()

    def progress(self, player: int) -> float:
        """0(모두 대기) ~ 1(모두 남) 사이의 진행도. 보상 shaping 용."""
        c = self.config
        full = distance_to_finish(HOME, None, c)
        total = 0.0
        for i in range(c.n_pieces):
            d = distance_to_finish(int(self.pos[player, i]), self.came_from[player][i], c)
            total += 1.0 - min(d, full) / full
        return total / c.n_pieces

    def describe_action(self, action: int) -> str:
        if action == self.throw_action:
            return "윷 던지기"
        if not 0 <= action < self.n_actions:
            return "범위 밖"
        result, piece, sc = self.decode_action(action)
        return f"[{RESULT_NAMES[result]}] 말{piece} 이동" + (" (지름길)" if sc else "")
