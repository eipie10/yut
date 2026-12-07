"""윷놀이 규칙: 설정(YutConfig), 말판 그래프, 윷 던지기.

말판 노드 번호 (총 29칸, 0 = 참먹이/출발·도착점)

    10 ─ 9 ─ 8 ─ 7 ─ 6 ─ 5
    11   25           20    4
    12       26   21        3
             22(방)
    13       23   27        2
    14   24           28    1
    15 ─16 ─17 ─18 ─19 ─ 0(참먹이)

    5  : 첫 모퉁이 — 여기서 출발하면 지름길/바깥길 선택
    10 : 뒷모 — 여기서 출발하면 지름길/바깥길 선택
    15 : 찌모
    22 : 방(중앙) — 첫 모퉁이 쪽에서 왔으면 직진(→찌모)/꺾기(→참먹이) 선택
    지름길 A: 5 → 20 → 21 → 22 → 23 → 24 → 15
    지름길 B: 10 → 25 → 26 → 22 → 27 → 28 → 0
    방에서 꺾기: 22 → 27 → 28 → 0

말은 반시계 방향(0 → 1 → … → 19 → 0)으로 돈다.
특수 위치: HOME(-1) = 아직 판에 올라가지 않은 말, FINISHED(29) = 난 말.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

HOME = -1
FINISHED = 29
NUM_NODES = 29  # 0..28
NUM_POSITIONS = NUM_NODES + 2  # HOME, 0..28, FINISHED

# 던지기 결과 값: 빽도 = -1, 도 = 1, 개 = 2, 걸 = 3, 윷 = 4, 모 = 5
BACKDO, DO, GAE, GEOL, YUT, MO = -1, 1, 2, 3, 4, 5
RESULT_VALUES: Tuple[int, ...] = (BACKDO, DO, GAE, GEOL, YUT, MO)
RESULT_NAMES: Dict[int, str] = {
    BACKDO: "빽도", DO: "도", GAE: "개", GEOL: "걸", YUT: "윷", MO: "모",
}
RESULT_INDEX: Dict[int, int] = {v: i for i, v in enumerate(RESULT_VALUES)}

CORNER_A = 5     # 첫 모퉁이: 서면 지름길 A로
CORNER_B = 10    # 뒷모: 서면 지름길 B로
CENTER = 22      # 방


@dataclass
class YutConfig:
    """규칙 변형(variant)을 모두 여기서 설정한다. 기본값은 가장 흔한 표준 규칙."""

    n_players: int = 2               # 2~4명 (각자 개인전)
    n_pieces: int = 4                # 말 개수 (보통 4개, 2~5)
    p_flat: float = 0.6              # 윷가락 한 개가 배(평평한 면)가 위로 나올 확률
    throw_probs: Optional[Dict[int, float]] = None  # {결과값: 확률} 직접 지정 시 p_flat 무시
    use_backdo: bool = True          # 빽도 사용 여부 (도 중 1/4 확률로 빽도)
    extra_throw_on_yut_mo: bool = True   # 윷/모가 나오면 한 번 더 (던지기 전에 먼저 말을 옮길 수도 있음)
    extra_throw_on_capture: bool = True  # 상대 말을 잡으면 한 번 더
    allow_stacking: bool = True      # 업기 허용 (False면 같은 칸에 공존하지만 따로 움직임)
    finish_on_arrival: bool = False  # True: 참먹이(0)에 도착만 해도 남. False: 참먹이를 지나가야 남
    center_pass_to_finish: bool = False  # 첫 모퉁이에서 들어와 방을 멈추지 않고 '지나칠 때' 참먹이 쪽으로 꺾을지 (False면 직진해 찌모로)
    backdo_home_to_board: bool = False   # 대기 말이 빽도로 출발점 뒤(19번)에 올라갈 수 있는지. False면 그 빽도는 무효
    nak_prob: float = 0.0            # 낙 확률. 낙이 나오면 아직 옮기지 않은 이번 턴 결과가 전부 취소되고 턴 종료
    max_turns: int = 1000            # 이 턴 수를 넘으면 truncated

    def __post_init__(self) -> None:
        if not 2 <= self.n_players <= 4:
            raise ValueError("n_players는 2~4")
        if not 1 <= self.n_pieces <= 6:
            raise ValueError("n_pieces는 1~6")
        if self.throw_probs is not None:
            total = sum(self.throw_probs.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError("throw_probs의 합은 1이어야 함")

    def result_distribution(self) -> Dict[int, float]:
        """각 결과값의 확률."""
        if self.throw_probs is not None:
            probs = {v: float(self.throw_probs.get(v, 0.0)) for v in RESULT_VALUES}
            if not self.use_backdo:
                probs[DO] += probs[BACKDO]
                probs[BACKDO] = 0.0
            return probs
        p = self.p_flat
        q = 1.0 - p
        # 배가 k개 나올 확률 (이항분포)
        pk = [q ** 4, 4 * p * q ** 3, 6 * p ** 2 * q ** 2, 4 * p ** 3 * q, p ** 4]
        probs = {MO: pk[0], DO: pk[1], GAE: pk[2], GEOL: pk[3], YUT: pk[4], BACKDO: 0.0}
        if self.use_backdo:
            # 4개 중 표시된 1개가 혼자 배로 나오면 빽도
            probs[BACKDO] = pk[1] / 4.0
            probs[DO] = pk[1] * 3.0 / 4.0
        return probs


def throw_sticks(rng: np.random.Generator, config: YutConfig) -> Optional[int]:
    """윷을 한 번 던진다. 낙이면 None."""
    if config.nak_prob > 0 and rng.random() < config.nak_prob:
        return None
    dist = config.result_distribution()
    values = list(dist.keys())
    probs = np.array([dist[v] for v in values], dtype=np.float64)
    probs /= probs.sum()
    return int(values[rng.choice(len(values), p=probs)])


# ---------------------------------------------------------------------------
# 말판 이동
# ---------------------------------------------------------------------------

# 뒤로 갈 때 기본 이전 칸 (경로상 직전 칸 정보가 없을 때 사용)
_DEFAULT_PREV: Dict[int, int] = {i: i - 1 for i in range(1, 20)}
_DEFAULT_PREV.update({
    0: 19,
    20: 5, 21: 20, 22: 21, 23: 22, 24: 23,
    25: 10, 26: 25, 27: 22, 28: 27,
})


def default_prev(node: int) -> int:
    return _DEFAULT_PREV[node]


def can_choose_shortcut(node: int, came_from: Optional[int]) -> bool:
    """이 칸에서 출발할 때 '지름길 vs 바깥길' 선택지가 실제로 갈리는지."""
    if node in (CORNER_A, CORNER_B):
        return True
    if node == CENTER:
        # 첫 모퉁이 쪽(21)에서 들어와 방에 선 경우에만 직진(→23, 찌모)과 꺾기(→27, 참먹이) 선택
        return came_from == 21
    return False


def _next_node(cur: int, prev: Optional[int], first_step: bool, config: YutConfig,
               shortcut: bool = True) -> int:
    """한 칸 앞으로. cur 은 판 위 노드 또는 HOME."""
    if cur == HOME:
        return 1
    if first_step:
        # 이동을 '시작'하는 칸이 모퉁이/방이면 지름길 선택 가능
        if cur == CORNER_A and shortcut:
            return 20
        if cur == CORNER_B and shortcut:
            return 25
        if cur == CENTER:
            return 27 if (shortcut or prev != 21) else 23
    if cur == 0:
        return FINISHED  # 참먹이에서 한 칸 더 가면 남
    if cur == CENTER:
        # 이동 중에 방을 지나가는 경우
        if prev == 21 and not config.center_pass_to_finish:
            return 23
        return 27
    if cur == 19:
        return 0
    if 0 < cur < 19:
        return cur + 1
    return {20: 21, 21: 22, 23: 24, 24: 15, 25: 26, 26: 22, 27: 28, 28: 0}[cur]


def move_piece(node: int, came_from: Optional[int], steps: int,
               config: YutConfig, shortcut: bool = True) -> Tuple[int, Optional[int], list]:
    """말(또는 업힌 말 묶음)을 steps 만큼 이동한 결과.

    Returns: (도착 노드, 도착 노드의 직전 칸, 지나간 경로 리스트)
    빽도(steps == -1)는 직전 칸으로 되돌아간다.
    shortcut: 출발 칸이 모퉁이(5, 10)나 방(22)일 때 지름길(참먹이 쪽)로 갈지 여부.
    """
    if node == FINISHED:
        raise ValueError("이미 난 말은 움직일 수 없음")
    if steps == BACKDO:
        if node == HOME:
            if not config.backdo_home_to_board:
                raise ValueError("대기 중인 말은 빽도로 움직일 수 없음")
            # 변형 규칙: 출발점에서 한 칸 뒤(19번)로 올라간다
            return 19, 18, [19]
        dest = came_from if came_from is not None else default_prev(node)
        return dest, default_prev(dest), [dest]

    cur, prev = node, came_from
    path = []
    for i in range(steps):
        nxt = _next_node(cur, prev, first_step=(i == 0), config=config, shortcut=shortcut)
        prev, cur = cur, nxt
        path.append(cur)
        if cur == FINISHED:
            break
        if cur == 0 and config.finish_on_arrival and prev != HOME:
            cur = FINISHED
            path[-1] = FINISHED
            break
    if prev == HOME:
        prev = 0  # 출발한 말의 직전 칸은 참먹이 (빽도 시 참먹이로)
    return cur, prev, path


def distance_to_finish(node: int, came_from: Optional[int], config: YutConfig) -> int:
    """현재 경로를 따라(중간에 멈추지 않고) 나기까지 남은 칸 수. 휴리스틱/보상용."""
    if node == FINISHED:
        return 0
    for n in range(1, 64):
        dest, _, _ = move_piece(node, came_from, n, config)
        if dest == FINISHED:
            return n
    return 64  # 도달 불가 (발생하지 않음)
