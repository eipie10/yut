"""학습된 모델로 윷놀이 두기 / 구경하기 / 빠른 평가.

    python play.py                          # 사람(나) vs 모델(td1 + 2step 탐색), 터미널에서 수를 고름
    python play.py --watch                  # 모델 vs greedy 한 판을 말판과 함께 구경
    python play.py --eval 400               # 모델 vs greedy 짝지은 평가 400판 승률과 95% 신뢰구간
    python play.py --budget 0 --eval 2000   # 탐색 없는 모델(빠름)로 평가

모델: runs/td1/value.npz (afterstate 가치망). --budget 0/1/2 는 탐색 깊이 (2 가 가장 강하고 느림).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from selfplay.afterstate import AfterstatePolicy  # noqa: E402
from selfplay.arena import match_ci, play_match  # noqa: E402
from yut_env import FINISHED, HOME, RESULT_NAMES, YutConfig  # noqa: E402
from yut_env.game import YutGame  # noqa: E402
from yut_env.policies import greedy_policy  # noqa: E402
from yut_env.render import render_text  # noqa: E402


def where(node: int) -> str:
    return "대기" if node == HOME else "남" if node == FINISHED else f"{node}번"


def human_policy(game: YutGame, legal):
    print("\n" + render_text(game))
    print(f"남은 윷 결과: {[RESULT_NAMES[r] for r in game.pending]}, 던질 권리: {game.throws_owed}")
    for i, a in enumerate(legal):
        desc = game.describe_action(a)
        if a != game.throw_action:
            _, piece, _ = game.decode_action(a)
            desc += f"  ({where(int(game.pos[game.current_player, piece]))}에서)"
        print(f"  {i}: {desc}")
    while True:
        s = input("번호를 고르세요> ").strip()
        if s.isdigit() and int(s) < len(legal):
            return legal[int(s)]
        print("잘못된 번호입니다.")


def logging(policy, name):
    def f(game: YutGame, legal):
        a = policy(game, legal)
        print(f"  {name}: {game.describe_action(a)}  (남은 결과 {[RESULT_NAMES[r] for r in game.pending]})")
        return a
    return f


def play(p0, p1, names, seed: int, show_every_turn: bool) -> None:
    g = YutGame(YutConfig())
    g.reset(seed=seed, first_player=int(np.random.default_rng(seed).integers(2)))
    pols = (p0, p1)
    while not g.is_over() and g.turn_count < g.config.max_turns:
        print(f"\n--- {g.turn_count + 1}번째 턴: {names[g.current_player]} ---")
        g.play_turn(pols[g.current_player])
        if show_every_turn:
            print(render_text(g))
    print("\n" + render_text(g))
    print(f"\n승자: {names[g.winner] if g.winner is not None else '없음(턴 제한)'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "runs/td1/value.npz"))
    ap.add_argument("--budget", type=int, default=2, choices=[0, 1, 2], help="탐색 깊이")
    ap.add_argument("--watch", action="store_true", help="모델 vs greedy 구경")
    ap.add_argument("--eval", type=int, default=0, metavar="N", help="모델 vs greedy N판 평가")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = AfterstatePolicy(args.model, budget=args.budget)
    name = f"모델(budget={args.budget})"
    if args.eval:
        t = time.time()
        res = play_match(model, greedy_policy, args.eval, seed=args.seed, paired=True)
        p, lo, hi = match_ci(res, paired=True)
        print(f"{name} vs greedy {args.eval}판: 승률 {p:.1%} [{lo:.1%}, {hi:.1%}]  ({time.time() - t:.0f}초)")
    elif args.watch:
        play(logging(model, name), logging(greedy_policy, "greedy"), (name, "greedy"), args.seed, True)
    else:
        play(human_policy, logging(model, name), ("나", name), args.seed, False)


if __name__ == "__main__":
    main()
