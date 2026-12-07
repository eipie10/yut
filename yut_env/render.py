"""텍스트(ANSI) 말판 렌더링."""

from __future__ import annotations

from typing import Dict, Tuple

from .game import YutGame
from .rules import CENTER, FINISHED, HOME, RESULT_NAMES

PLAYER_CHARS = "ABCD"


def _node_coords() -> Dict[int, Tuple[int, int]]:
    xy: Dict[int, Tuple[int, int]] = {0: (20, 40)}
    for k in range(1, 6):
        xy[k] = (20 - 4 * k, 40)          # 오른쪽 변 (위로)
    for k in range(1, 6):
        xy[5 + k] = (0, 40 - 8 * k)       # 윗변 (왼쪽으로)
    for k in range(1, 6):
        xy[10 + k] = (4 * k, 0)           # 왼쪽 변 (아래로)
    for k in range(1, 5):
        xy[15 + k] = (20, 8 * k)          # 아랫변 (오른쪽으로)
    xy.update({20: (3, 33), 21: (7, 27), CENTER: (10, 20), 23: (13, 13), 24: (17, 7),
               25: (3, 7), 26: (7, 13), 27: (13, 27), 28: (17, 33)})
    return xy


NODE_XY = _node_coords()
SPECIAL = {0, 5, 10, 15, CENTER}


def render_text(game: YutGame) -> str:
    c = game.config
    canvas = [[" "] * 42 for _ in range(21)]
    for node, (r, col) in NODE_XY.items():
        canvas[r][col], canvas[r][col + 1] = ("O", " ") if node in SPECIAL else (".", " ")
    for p in range(c.n_players):
        for node in set(int(x) for x in game.pos[p]):
            if node in NODE_XY:
                cnt = int((game.pos[p] == node).sum())
                r, col = NODE_XY[node]
                canvas[r][col] = PLAYER_CHARS[p]
                canvas[r][col + 1] = str(cnt)
    lines = ["".join(row).rstrip() for row in canvas]
    lines.append("")
    for p in range(c.n_players):
        home = int((game.pos[p] == HOME).sum())
        fin = int((game.pos[p] == FINISHED).sum())
        mark = "▶" if p == game.current_player and not game.is_over() else " "
        pieces = " ".join(
            f"{i}:{'대기' if x == HOME else '남' if x == FINISHED else x}"
            for i, x in enumerate(game.pos[p])
        )
        lines.append(f"{mark} 플레이어 {PLAYER_CHARS[p]}  대기 {home}  남 {fin}  | {pieces}")
    pend = ", ".join(RESULT_NAMES[r] for r in game.pending) or "-"
    lines.append(f"  턴 {game.turn_count}  남은 윷 결과: {pend}")
    if game.is_over():
        lines.append(f"  승자: 플레이어 {PLAYER_CHARS[game.winner]}")
    return "\n".join(lines)
