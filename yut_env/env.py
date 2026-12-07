"""Gymnasium 환경: YutEnv (윷놀이, 에이전트 1명 vs 상대 정책)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .game import NUM_RESULTS, YutGame
from .policies import POLICIES
from .render import render_text
from .rules import (
    FINISHED, HOME, NUM_POSITIONS, RESULT_INDEX, RESULT_NAMES, YutConfig,
)

Policy = Callable[[YutGame, List[int]], int]
_SHORTCUT_SIDE = {24, 26, 28}  # 직전 칸이 지름길 쪽인지 (빽도 방향/방 선택지에 영향)


def observation_size(config: YutConfig) -> int:
    c = config
    return (c.n_pieces * NUM_POSITIONS      # 내 말 각각의 위치 one-hot
            + c.n_pieces                    # 내 말 각각: 직전 칸이 지름길 쪽인지
            + (c.n_players - 1) * NUM_POSITIONS  # 상대별 위치별 말 개수 비율
            + NUM_RESULTS                   # 남은 윷 결과 개수
            + 1)                            # 남은 던질 권리


def encode_observation(game: YutGame, player: int) -> np.ndarray:
    """player 시점의 관측 벡터. 자기 자신이 항상 맨 앞, 상대는 차례 순서대로."""
    c = game.config
    obs = np.zeros(observation_size(c), dtype=np.float32)
    k = 0
    for i in range(c.n_pieces):
        obs[k + int(game.pos[player, i]) + 1] = 1.0  # HOME=-1 → 0번 칸, FINISHED → 마지막
        k += NUM_POSITIONS
    for i in range(c.n_pieces):
        obs[k] = float(game.came_from[player][i] in _SHORTCUT_SIDE)
        k += 1
    for d in range(1, c.n_players):
        op = (player + d) % c.n_players
        for i in range(c.n_pieces):
            obs[k + int(game.pos[op, i]) + 1] += 1.0 / c.n_pieces
        k += NUM_POSITIONS
    for r in game.pending:
        obs[k + RESULT_INDEX[r]] += 0.25
    obs[k:k + NUM_RESULTS] = np.minimum(obs[k:k + NUM_RESULTS], 1.0)
    k += NUM_RESULTS
    obs[k] = min(game.throws_owed, 4) / 4.0
    return obs


class YutEnv(gym.Env):
    """윷놀이 강화학습 환경.

    - 에이전트는 플레이어 0. 나머지는 `opponent` 정책이 둔다 (환경 내부에서 자동 진행).
    - 한 step = 에이전트의 결정 하나 (말 옮기기 또는 먼저 던지기).
      에이전트 턴이 끝나면 상대 턴을 모두 진행한 뒤, 에이전트가 다시 결정할 수 있는 시점에서 관측을 돌려준다.
    - 합법 행동은 info["action_mask"] 와 env.action_masks() 로 제공 (sb3-contrib MaskablePPO 호환).

    Args:
        config: YutConfig (규칙 변형)
        opponent: "random" | "greedy" | policy(game, legal_actions) -> action
        render_mode: None | "human" | "ansi"
        first_player: "random" | 0 (에이전트 선) | 1 (상대 선)
        win_reward / lose_reward: 종료 보상
        progress_reward: 진행도 차이 shaping 계수 (기본 0 = 희소 보상)
        capture_reward: 잡기 1마리당 보상 (잡히면 음수). 기본 0
        illegal_action: "raise" | "penalize" (penalize면 상태 유지 + illegal_penalty)
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(
        self,
        config: Optional[YutConfig] = None,
        opponent: Union[str, Policy] = "random",
        render_mode: Optional[str] = None,
        first_player: Union[str, int] = "random",
        win_reward: float = 1.0,
        lose_reward: float = -1.0,
        progress_reward: float = 0.0,
        capture_reward: float = 0.0,
        illegal_action: str = "raise",
        illegal_penalty: float = -0.1,
    ):
        super().__init__()
        self.config = config or YutConfig()
        self.opponent: Policy = POLICIES[opponent] if isinstance(opponent, str) else opponent
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.first_player = first_player
        self.win_reward, self.lose_reward = win_reward, lose_reward
        self.progress_reward, self.capture_reward = progress_reward, capture_reward
        assert illegal_action in ("raise", "penalize")
        self.illegal_action, self.illegal_penalty = illegal_action, illegal_penalty

        self.agent = 0
        self.game = YutGame(self.config)
        self.action_space = spaces.Discrete(self.game.n_actions)
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=(observation_size(self.config),), dtype=np.float32
        )

    # ------------------------------------------------------------------ 내부
    def _obs(self) -> np.ndarray:
        return encode_observation(self.game, self.agent)

    def _info(self, **extra: Any) -> Dict[str, Any]:
        g = self.game
        return {
            "action_mask": g.action_mask(self.agent) if g.current_player == self.agent
            else np.zeros(g.n_actions, dtype=np.int8),
            "pending": [RESULT_NAMES[r] for r in g.pending],
            "throws_owed": g.throws_owed,
            "turn": g.turn_count,
            "winner": g.winner,
            **extra,
        }

    def _advance_to_agent(self) -> None:
        """에이전트가 결정해야 할 시점(또는 게임 종료)까지 진행."""
        g = self.game
        while not g.is_over() and g.turn_count < self.config.max_turns:
            if g.current_player != self.agent:
                g.play_turn(self.opponent)
                continue
            g.start_turn()
            if not g.turn_done():
                return
            if not g.is_over():
                g.end_turn()

    def _potential(self) -> float:
        g = self.game
        others = [g.progress(p) for p in range(self.config.n_players) if p != self.agent]
        return g.progress(self.agent) - max(others)

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        fp = (options or {}).get("first_player", self.first_player)
        if fp == "random":
            fp = int(self.np_random.integers(self.config.n_players))
        self.game.reset(seed=int(self.np_random.integers(2**63)), first_player=int(fp))
        self._advance_to_agent()
        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info()

    def action_masks(self) -> np.ndarray:
        """sb3-contrib MaskablePPO 가 호출하는 메서드."""
        return self._info()["action_mask"].astype(bool)

    def step(self, action):
        g = self.game
        action = int(action)
        if g.is_over():
            raise RuntimeError("게임이 끝났음. reset() 을 호출하세요.")
        if action not in g.legal_actions(self.agent):
            if self.illegal_action == "raise":
                raise ValueError(f"불법 행동 {action}: {g.describe_action(action)}")
            return self._obs(), self.illegal_penalty, False, False, self._info(illegal=True)

        pot_before = self._potential() if self.progress_reward else 0.0
        n_hist = len(g.history)
        move = g.apply_action(action)
        if g.turn_done() and not g.is_over():
            g.end_turn()
            self._advance_to_agent()

        reward = 0.0
        if self.capture_reward:
            for m in g.history[n_hist:]:
                if m.player == self.agent:
                    reward += self.capture_reward * len(m.captured)
                else:
                    reward -= self.capture_reward * sum(op == self.agent for op, _ in m.captured)
        if self.progress_reward:
            reward += self.progress_reward * (self._potential() - pot_before)

        terminated = g.is_over()
        if terminated:
            reward += self.win_reward if g.winner == self.agent else self.lose_reward
        truncated = (not terminated) and g.turn_count >= self.config.max_turns

        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, self._info(
            last_move=move, opponent_moves=[m for m in g.history[n_hist + (move is not None):]]
        )

    def render(self):
        text = render_text(self.game)
        if self.render_mode == "ansi":
            return text
        if self.render_mode == "human":
            print(text + "\n")
        return None
