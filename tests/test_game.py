import numpy as np
import pytest

import yut_env.game as game_mod
from yut_env.game import YutGame
from yut_env.policies import greedy_policy, random_policy
from yut_env.rules import BACKDO, DO, FINISHED, GAE, GEOL, HOME, MO, YUT, YutConfig


@pytest.fixture
def scripted(monkeypatch):
    """윷 결과를 미리 정한 순서대로 나오게 한다. None = 낙."""
    seq = []

    def fake(rng, config):
        return seq.pop(0)

    monkeypatch.setattr(game_mod, "throw_sticks", fake)
    return seq


def test_first_throw_is_automatic(scripted):
    scripted += [GAE]
    g = YutGame()
    g.start_turn()
    assert g.pending == [GAE] and g.throws_owed == 0
    assert g.legal_actions() == [g.encode_action(GAE, 0)]


def test_yut_gives_choice_to_move_before_throwing(scripted):
    scripted += [YUT, DO]
    g = YutGame()
    g.start_turn()
    assert g.pending == [YUT] and g.throws_owed == 1
    legal = g.legal_actions()
    assert g.throw_action in legal and g.encode_action(YUT, 0) in legal
    g.apply_action(g.encode_action(YUT, 0))   # 먼저 옮기면 결과가 없으니 바로 자동 던지기
    assert g.pos[0, 0] == 4
    assert g.pending == [DO] and g.throws_owed == 0


def test_nak_cancels_unmoved_results_but_not_moved_pieces(scripted):
    scripted += [MO, YUT, None]
    g = YutGame()
    g.start_turn()                             # 모 → 던질 권리 1
    g.apply_action(g.encode_action(MO, 0))     # 모를 먼저 옮김 (취소 안 됨) → 자동으로 윷
    assert g.pos[0, 0] == 5 and g.pending == [YUT]
    g.apply_action(g.throw_action)             # 윷을 들고 던졌더니 낙
    assert g.pending == [] and g.throws_owed == 0
    assert g.turn_done()
    assert g.pos[0, 0] == 5


def test_nak_on_first_throw_ends_turn(scripted):
    scripted += [None]
    g = YutGame()
    g.start_turn()
    assert g.turn_done() and g.pending == []


def test_capture_gives_extra_throw(scripted):
    g = YutGame()
    g.pos[1, 0] = 3
    g.came_from[1][0] = 2
    scripted += [GEOL, DO]
    g.start_turn()
    info = g.apply_action(g.encode_action(GEOL, 0))
    assert info.captured == [(1, 0)]
    assert g.pos[1, 0] == HOME
    assert g.pending == [DO]                   # 잡아서 한 번 더 던짐 (자동)


def test_capture_whole_stack(scripted):
    g = YutGame()
    g.pos[1, :2] = 7
    g.came_from[1][:2] = [6, 6]
    g.pos[0, 0] = 5
    g.came_from[0][0] = 4
    scripted += [GAE, GAE]
    g.start_turn()
    g.apply_action(g.encode_action(GAE, 0, shortcut=False))
    assert list(g.pos[1]) == [HOME, HOME, HOME, HOME]


def test_stacking_moves_together_and_finishes_together(scripted):
    g = YutGame()
    g.pos[0, 0], g.came_from[0][0] = 2, 1
    scripted += [GEOL, MO, DO]
    g.start_turn()                             # 말0(2번 칸)을 걸로 → 5
    g.apply_action(g.encode_action(GEOL, 0))
    assert g.pos[0, 0] == 5
    g.end_turn(); g.current_player = 0
    g.pos[0, 1], g.came_from[0][1] = 0, 19
    g.start_turn()                             # 모 → 던질 권리 1 (선택 가능)
    # 대기 말 하나를 모로 5칸 → 말0과 업힘
    g.apply_action(g.encode_action(MO, 2))
    assert g.pos[0, 2] == 5
    group = g._group(0, 0)
    assert sorted(group) == [0, 2]
    assert g.pending == [DO]
    # 업힌 말은 대표(가장 작은 번호)로만 행동 가능
    legal = g.legal_actions()
    assert g.encode_action(DO, 2) not in legal and g.encode_action(DO, 0) in legal


def test_shortcut_mask_only_at_corners_and_center(scripted):
    g = YutGame()
    g.pos[0, 0], g.came_from[0][0] = 5, 4
    g.pos[0, 1], g.came_from[0][1] = 22, 26
    g.pos[0, 2], g.came_from[0][2] = 8, 7
    scripted += [DO]
    g.start_turn()
    legal = set(g.legal_actions())
    assert g.encode_action(DO, 0, True) in legal and g.encode_action(DO, 0, False) in legal
    assert g.encode_action(DO, 1, True) not in legal and g.encode_action(DO, 1, False) in legal
    assert g.encode_action(DO, 2, True) not in legal
    g.apply_action(g.encode_action(DO, 1, False))
    assert g.pos[0, 1] == 27                   # 뒷모에서 온 방 말은 참먹이 쪽


def test_backdo_unusable_when_all_home(scripted):
    scripted += [BACKDO]
    g = YutGame()
    g.start_turn()
    assert g.turn_done()


def test_backdo_home_variant(scripted):
    scripted += [BACKDO]
    g = YutGame(YutConfig(backdo_home_to_board=True))
    g.start_turn()
    g.apply_action(g.encode_action(BACKDO, 0))
    assert g.pos[0, 0] == 19


def test_win_condition(scripted):
    g = YutGame()
    g.pos[0, :3] = FINISHED
    g.pos[0, 3], g.came_from[0][3] = 0, 19
    scripted += [YUT]
    g.start_turn()
    g.apply_action(g.encode_action(YUT, 3))
    assert g.is_over() and g.winner == 0 and g.legal_actions() == []


def test_illegal_action_raises():
    g = YutGame(seed=0)
    g.start_turn()
    illegal = [a for a in range(g.n_actions) if a not in g.legal_actions()]
    with pytest.raises(ValueError):
        g.apply_action(illegal[0])


@pytest.mark.parametrize("cfg", [
    YutConfig(),
    YutConfig(nak_prob=0.1),
    YutConfig(allow_stacking=False, finish_on_arrival=True, center_pass_to_finish=True),
    YutConfig(backdo_home_to_board=True, use_backdo=True),
    YutConfig(n_players=4, n_pieces=2),
])
def test_random_games_terminate_and_stay_consistent(cfg):
    for seed in range(30):
        g = YutGame(cfg, seed=seed)
        while not g.is_over() and g.turn_count < 2000:
            pol = random_policy if g.current_player % 2 == 0 else greedy_policy
            g.start_turn()
            while not g.turn_done():
                legal = g.legal_actions()
                assert len(set(legal)) == len(legal)
                g.apply_action(pol(g, legal))
                for p in range(cfg.n_players):          # 서로 다른 플레이어가 같은 칸에 있으면 안 됨
                    for q in range(p + 1, cfg.n_players):
                        a = {int(x) for x in g.pos[p] if 0 <= x < FINISHED}
                        b = {int(x) for x in g.pos[q] if 0 <= x < FINISHED}
                        assert not (a & b)
            if not g.is_over():
                g.end_turn()
        assert g.is_over(), f"seed {seed} did not finish"


def test_backdo_right_after_start_goes_to_start_point(scripted):
    scripted += [DO, BACKDO, DO]
    g = YutGame()
    g.start_turn()
    g.apply_action(g.encode_action(DO, 0))
    g.end_turn(); g.current_player = 0
    g.start_turn()
    g.apply_action(g.encode_action(BACKDO, 0))
    assert g.pos[0, 0] == 0
    g.end_turn(); g.current_player = 0
    g.start_turn()
    g.apply_action(g.encode_action(DO, 0))
    assert g.pos[0, 0] == FINISHED


def test_stacked_pieces_finish_together(scripted):
    g = YutGame()
    g.pos[0, :2] = 19
    g.came_from[0][:2] = [18, 18]
    scripted += [GAE]
    g.start_turn()
    info = g.apply_action(g.encode_action(GAE, 0))
    assert info.finished == 2 and list(g.pos[0, :2]) == [FINISHED, FINISHED]


@pytest.mark.parametrize("result", [YUT, MO])
def test_capture_with_yut_or_mo_gives_only_one_extra_throw(scripted, result):
    g = YutGame()
    g.pos[1, 0], g.came_from[1][0] = result, result - 1
    scripted += [result, DO]
    g.start_turn()
    assert g.throws_owed == 1                  # 윷/모로 받은 한 번 더
    info = g.apply_action(g.encode_action(result, 0))
    assert info.captured == [(1, 0)]
    # 잡아도 추가 권리가 늘지 않음: 남은 1번을 자동으로 던져 도가 나오고 권리는 0
    assert g.pending == [DO] and g.throws_owed == 0


def test_capture_with_yut_after_throwing_first(scripted):
    """윷 → 먼저 던져 개 → 윷으로 잡기: 이미 던질 권리를 썼으므로 더 던지지 않음."""
    g = YutGame()
    g.pos[1, 0], g.came_from[1][0] = 4, 3
    scripted += [YUT, GAE]
    g.start_turn()
    g.apply_action(g.throw_action)
    g.apply_action(g.encode_action(YUT, 0))
    assert g.pos[1, 0] == HOME and g.pending == [GAE] and g.throws_owed == 0


@pytest.mark.parametrize("came,expected", [(19, 19), (28, 28)])
@pytest.mark.parametrize("finish_on_arrival", [False, True])
def test_backdo_on_start_point_does_not_finish(scripted, came, expected, finish_on_arrival):
    """참먹이에 서 있는 말이 빽도를 받으면 나지 않고 왔던 칸으로 물러난다."""
    g = YutGame(YutConfig(finish_on_arrival=finish_on_arrival))
    g.pos[0, 0], g.came_from[0][0] = 0, came
    scripted += [BACKDO]
    g.start_turn()
    info = g.apply_action(g.encode_action(BACKDO, 0))
    assert info.finished == 0 and g.pos[0, 0] == expected and not g.is_over()


@pytest.mark.parametrize("finish_on_arrival", [False, True])
def test_backdo_onto_start_point_does_not_finish(scripted, finish_on_arrival):
    """1번 칸에서 빽도로 참먹이에 도착해도 나지 않는다."""
    g = YutGame(YutConfig(finish_on_arrival=finish_on_arrival))
    g.pos[0, 0], g.came_from[0][0] = 1, 0
    scripted += [BACKDO]
    g.start_turn()
    info = g.apply_action(g.encode_action(BACKDO, 0))
    assert info.finished == 0 and g.pos[0, 0] == 0
