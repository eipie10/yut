import numpy as np
import pytest

from yut_env.rules import (
    BACKDO, DO, FINISHED, GAE, GEOL, HOME, MO, YUT, YutConfig, can_choose_shortcut,
    distance_to_finish, move_piece, throw_sticks,
)

C = YutConfig()


def dest(node, came, steps, shortcut=True, config=C):
    return move_piece(node, came, steps, config, shortcut)[0]


def test_distribution_sums_to_one_and_backdo_is_quarter_of_do():
    d = C.result_distribution()
    assert abs(sum(d.values()) - 1) < 1e-12
    assert abs(d[BACKDO] * 3 - d[DO]) < 1e-12
    d2 = YutConfig(use_backdo=False).result_distribution()
    assert d2[BACKDO] == 0 and abs(d2[DO] - (d[DO] + d[BACKDO])) < 1e-12


def test_sampling_matches_distribution():
    rng = np.random.default_rng(0)
    n = 40000
    samples = [throw_sticks(rng, C) for _ in range(n)]
    for v, p in C.result_distribution().items():
        assert abs(samples.count(v) / n - p) < 0.01


def test_nak_probability():
    rng = np.random.default_rng(0)
    cfg = YutConfig(nak_prob=0.3)
    s = [throw_sticks(rng, cfg) for _ in range(20000)]
    assert abs(s.count(None) / len(s) - 0.3) < 0.02


def test_outer_path_and_finish():
    assert dest(HOME, None, MO) == 5
    assert dest(HOME, None, DO) == 1
    assert dest(17, 16, GEOL) == 0          # 참먹이에 도착 (아직 안 남)
    assert dest(17, 16, YUT) == FINISHED   # 참먹이를 지나감
    assert dest(0, 19, DO) == FINISHED
    assert dest(19, 18, DO, config=YutConfig(finish_on_arrival=True)) == FINISHED


@pytest.mark.parametrize("start,steps,shortcut,expected", [
    (5, GEOL, True, 22), (5, GEOL, False, 8),
    (10, GEOL, True, 22), (10, GEOL, False, 13),
    (5, MO, True, 24), (5, MO, False, 10),
    (10, MO, True, 28), (10, MO, False, 15),
])
def test_corner_shortcut_choice(start, steps, shortcut, expected):
    assert dest(start, start - 1, steps, shortcut) == expected


def test_center_rules():
    # 방에 선 말: 지름길이면 참먹이 쪽, 아니면(첫 모퉁이에서 왔을 때) 직진해 찌모 쪽
    assert dest(22, 21, DO, True) == 27
    assert dest(22, 21, DO, False) == 23
    assert dest(22, 26, DO, False) == 27   # 뒷모에서 온 말은 직진이 곧 참먹이 쪽
    assert can_choose_shortcut(22, 21) and not can_choose_shortcut(22, 26)
    # 방을 멈추지 않고 지나갈 때
    assert dest(21, 20, GAE) == 23                      # 첫 모퉁이 쪽에서 지나가면 직진
    assert dest(21, 20, GAE, config=YutConfig(center_pass_to_finish=True)) == 27
    assert dest(26, 25, GAE) == 27
    assert dest(27, 22, GEOL) == FINISHED
    assert dest(28, 27, DO) == 0
    assert dest(24, 23, DO) == 15


def test_backdo():
    assert dest(1, 0, BACKDO) == 0          # 출발 직후 빽도 → 참먹이
    assert dest(0, 19, DO) == FINISHED
    assert dest(20, 5, BACKDO) == 5
    assert dest(15, 24, BACKDO) == 24       # 직전 칸을 기억
    assert dest(15, 14, BACKDO) == 14
    assert dest(22, 26, BACKDO) == 26
    with pytest.raises(ValueError):
        move_piece(HOME, None, BACKDO, C)
    assert dest(HOME, None, BACKDO, config=YutConfig(backdo_home_to_board=True)) == 19


def test_distance():
    assert distance_to_finish(HOME, None, C) == 21
    assert distance_to_finish(5, 4, C) == 12     # 5→20,21,22,23,24,15..19,0,남
    assert distance_to_finish(10, 9, C) == 7     # 10→25,26,22,27,28,0,남
    assert distance_to_finish(22, 21, C) == 4
    assert distance_to_finish(FINISHED, None, C) == 0
