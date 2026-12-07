import sys, os, pickle, collections
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
sys.path.insert(0, sys.argv[1])
import numpy as np
from multiprocessing import get_context
from yut_env.game import YutGame
from yut_env.rules import YutConfig, HOME, FINISHED, RESULT_NAMES, move_piece, BACKDO
from yut_env.policies import greedy_policy
from yut_env.env import encode_observation
from selfplay.afterstate import AfterstatePolicy
from selfplay.search import _clone
VAL = sys.argv[2]

def opp_hit_prob(g, me):
    """다음 상대 한 번 던지기로 내 말이 잡힐 확률(근사: 한 번 던지기, 상대 모든 말/대기말 고려)."""
    c = g.config; op = 1 - me
    dist = c.result_distribution(); tot = sum(dist.values())
    mine = {int(x) for x in g.pos[me] if 0 <= x < FINISHED}
    if not mine: return 0.0
    p = 0.0
    starts = {(int(g.pos[op, j]), g.came_from[op][j]) for j in range(c.n_pieces) if g.pos[op, j] != FINISHED}
    for r, pr in dist.items():
        if pr <= 0: continue
        hit = False
        for (node, came) in starts:
            if node == HOME and r == BACKDO: continue
            for sc in (True, False):
                try:
                    dest, _, _ = move_piece(node, came, r, c, sc)
                except Exception:
                    continue
                if dest in mine: hit = True
        if hit: p += pr / tot
    return p

def features(g, a, me):
    r, piece, sc = g.decode_action(a)
    start = int(g.pos[me, piece])
    c = _clone(g); info = c.apply_action(a)
    return dict(result=r, piece=piece, sc=bool(info.shortcut), start=start, dest=info.dest,
                capture=len(info.captured) > 0, finish=info.finished, stack=info.stacked,
                n_moved=len(info.pieces), new=start == HOME, hitp=opp_hit_prob(c, me) if c.winner is None else 0.0,
                win=c.winner == me)

def classify(fm, fg):
    if fm['capture'] != fg['capture']: return '잡기 차이: 모델이 잡음' if fm['capture'] else '잡기 차이: greedy만 잡음'
    if bool(fm['finish']) != bool(fg['finish']): return '골인 차이: 모델이 골인' if fm['finish'] else '골인 차이: greedy만 골인'
    if fm['stack'] != fg['stack']: return '업기 차이: 모델이 업음' if fm['stack'] else '업기 차이: greedy만 업음'
    if fm['piece'] == fg['piece'] and fm['result'] == fg['result']: return '지름길 선택 차이'
    if fm['result'] == BACKDO or fg['result'] == BACKDO: return '빽도 사용 차이'
    if fm['new'] != fg['new']: return '새 말 내기 차이: 모델이 새 말' if fm['new'] else '새 말 내기 차이: greedy가 새 말'
    if fm['piece'] == fg['piece'] or fm['start'] == fg['start']: return '윷 결과 쓰는 순서 차이'
    return '어느 말을 움직일지 차이'

def worker(args):
    seed, n = args
    pol = AfterstatePolicy(VAL, budget=0)
    rng = np.random.default_rng(seed)
    out = []; total = 0
    for k in range(n):
        g = YutGame(YutConfig()); g.reset(seed=int(rng.integers(2**62)), first_player=k % 2)
        me = k % 2 if False else 0
        while not g.is_over() and g.turn_count < 1000:
            p = g.current_player
            g.start_turn()
            while not g.turn_done():
                legal = g.legal_actions()
                moves = [a for a in legal if a != g.throw_action]
                if p == 0:
                    a = pol(g, legal)
                    if a != g.throw_action and len(moves) > 1:
                        total += 1
                        gc = _clone(g); gc.rng = np.random.default_rng(1)
                        ga = greedy_policy(gc, legal)
                        if ga == g.throw_action:
                            pass
                        else:
                            fm, fg = features(g, a, 0), features(g, ga, 0)
                            same = (fm['dest'] == fg['dest'] and fm['start'] == fg['start'] and fm['result'] == fg['result'])
                            if a != ga and not same:
                                kids, fixed = pol._children(_clone(g), [a, ga])
                                vals = pol._leaf(kids, fixed, 0)
                                out.append(dict(type=classify(fm, fg), fm=fm, fg=fg, dv=float(vals[0]-vals[1]),
                                    vm=float(vals[0]), vg=float(vals[1]),
                                    state=dict(pos=g.pos.copy(), came=[list(x) for x in g.came_from], pending=list(g.pending),
                                               owed=g.throws_owed, turn=g.turn_count),
                                    a=a, ga=ga, desc_m=g.describe_action(a), desc_g=g.describe_action(ga)))
                else:
                    a = greedy_policy(g, legal)
                g.apply_action(a)
            if not g.is_over(): g.end_turn()
    return out, total

if __name__ == '__main__':
    N = int(sys.argv[3])
    with get_context('spawn').Pool(4) as mp:
        res = mp.map(worker, [(100 + i, N // 8) for i in range(8)])
    rows = [r for o, _ in res for r in o]; total = sum(t for _, t in res)
    pickle.dump(dict(rows=rows, total=total), open(sys.argv[4], 'wb'))
    cnt = collections.Counter(r['type'] for r in rows)
    print('decisions with choice', total, 'disagree', len(rows), f'{len(rows)/total:.1%}')
    for t, c in cnt.most_common():
        dv = np.mean([r['dv'] for r in rows if r['type'] == t])
        print(f'{t}: {c} ({c/len(rows):.1%})  mean dV {dv:.3f}')
