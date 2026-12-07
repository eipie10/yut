"""학습된 MaskablePPO 정책을 numpy 만으로 실행하는 경량 정책.

상대 정책은 환경 내부에서 매 수마다 한 번씩 호출되므로 torch 대신 numpy 로 돌려 빠르게 만들고,
서브프로세스로 넘기기 쉽게 .npz 파일 하나로 저장한다.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from yut_env.env import encode_observation
from yut_env.game import YutGame

_ACTS = {
    "Tanh": np.tanh,
    "ReLU": lambda x: np.maximum(x, 0.0),
}


def export_policy(model, path: str) -> None:
    """sb3 MaskablePPO 모델의 행동 정책(actor) 부분만 .npz 로 저장."""
    import torch.nn as nn

    pol = model.policy
    if pol.share_features_extractor is False:
        pass  # MlpPolicy 의 features_extractor 는 Flatten 이라 무시해도 됨
    weights, act_name = [], None
    for layer in pol.mlp_extractor.policy_net:
        if isinstance(layer, nn.Linear):
            weights.append((layer.weight.detach().cpu().numpy(), layer.bias.detach().cpu().numpy()))
        else:
            act_name = type(layer).__name__
    an = pol.action_net
    weights.append((an.weight.detach().cpu().numpy(), an.bias.detach().cpu().numpy()))
    arrays = {}
    for i, (w, b) in enumerate(weights):
        arrays[f"W{i}"] = w.astype(np.float32)
        arrays[f"b{i}"] = b.astype(np.float32)
    np.savez(path, n_layers=len(weights), activation=act_name or "Tanh", **arrays)


class NumpyPolicy:
    """policy(game, legal) -> action 시그니처를 따르는 상대/평가용 정책.

    deterministic=True 면 가장 확률 높은 수, False 면 확률대로 샘플링 (game.rng 사용).
    """

    def __init__(self, path: str, deterministic: bool = False, name: Optional[str] = None):
        d = np.load(path)
        n = int(d["n_layers"])
        self.layers = [(d[f"W{i}"], d[f"b{i}"]) for i in range(n)]
        self.act = _ACTS[str(d["activation"])]
        self.deterministic = deterministic
        self.name = name or path

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = obs
        for W, b in self.layers[:-1]:
            x = self.act(W @ x + b)
        W, b = self.layers[-1]
        return W @ x + b

    def __call__(self, game: YutGame, legal: List[int]) -> int:
        if len(legal) == 1:
            return int(legal[0])
        obs = encode_observation(game, game.current_player)
        lg = self.logits(obs)[legal]
        if self.deterministic:
            return int(legal[int(np.argmax(lg))])
        p = np.exp(lg - lg.max())
        p /= p.sum()
        return int(legal[int(game.rng.choice(len(legal), p=p))])
