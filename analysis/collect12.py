import sys, os, pickle, collections, time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
ROOT = sys.argv[1]; sys.path.insert(0, ROOT)
import numpy as np
from multiprocessing import get_context
from yut_env.game import YutGame
from yut_env.rules import YutConfig, HOME, FINISHED, BACKDO, move_piece
from yut_env.env import encode_observation
from selfplay.afterstate import AfterstatePolicy
from selfplay.search import _clone
VAL = os.path.join(ROOT, "runs/td1/value.npz")

def opp_hit_prob(g, me):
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
                try: dest, _, _ = move_piece(node, came, r, c, sc)
                except Exception: continue
                if dest in mine: hit = True
        if hit: p += pr / tot
    return p

def features(g, a, me):
    r, piece, sc = g.decode_action(a)
    start = int(g.pos[me, piece])
    c = _clone(g); info = c.apply_action(a)
    ends = c.winner is None and not c.legal_actions()
    return dict(result=r, piece=piece, sc=bool(info.shortcut), start=start, dest=info.dest, path=list(info.path),
                capture=len(info.captured) > 0, finish=info.finished, stack=info.stack if hasattr(info,'stack') else info.stacked,
                n_moved=len(info.pieces), new=start == HOME, ends_turn=ends,
                hitp=opp_hit_prob(c, me) if c.winner is None else 0.0, win=c.winner == me)

def classify(f2, f1):
    if f2['capture'] != f1['capture']: return '잡기' , ('2step만 잡음' if f2['capture'] else '1step만 잡음')
    if bool(f2['finish']) != bool(f1['finish']): return '골인', ('2step만 골인' if f2['finish'] else '1step만 골인')
    if f2['stack'] != f1['stack']: return '업기', ('2step만 업음' if f2['stack'] else '1step만 업음')
    if f2['piece'] == f1['piece'] and f2['result'] == f1['result']: return '지름길', ('2step 지름길' if f2['sc'] else '1step 지름길')
    if f2['result'] == BACKDO or f1['result'] == BACKDO: return '빽도', ('2step이 빽도 먼저' if f2['result']==BACKDO else '1step이 빽도 먼저')
    if f2['new'] != f1['new']: return '새 말 내기', ('2step만 새 말' if f2['new'] else '1step만 새 말')
    if f2['piece'] == f1['piece'] or f2['start'] == f1['start']: return '윷 결과 순서', '같은 말, 다른 결과 먼저'
    return '말 고르기', '다른 말 이동'

def distinct_moves(pol, g, moves):
    kids, fixed = pol._children(_clone(g), moves)
    seen = {}; keep = []
    for a, k, f in zip(moves, kids, fixed):
        key = (k.pos.tobytes(), tuple(map(tuple, [[-9 if x is None else x for x in r] for r in k.came_from])), tuple(sorted(k.pending)), k.throws_owed, f)
        if key not in seen: seen[key] = a; keep.append(a)
    return keep

def worker(args):
    seed, n = args
    p2 = AfterstatePolicy(VAL, budget=2); p1 = AfterstatePolicy(VAL, budget=1); p0 = AfterstatePolicy(VAL, budget=0)
    rng = np.random.default_rng(seed)
    out = []; total = 0; ngames = 0
    for k in range(n):
        g = YutGame(YutConfig()); g.reset(seed=int(rng.integers(2**62)), first_player=k % 2)
        while not g.is_over() and g.turn_count < 1000:
            g.start_turn()
            while not g.turn_done():
                legal = g.legal_actions()
                moves = [a for a in legal if a != g.throw_action]
                if g.throw_action in legal or len(moves) <= 1:
                    g.apply_action(p2(g, legal)); continue
                me = g.current_player
                dm = distinct_moves(p2, g, moves)
                if len(dm) <= 1:
                    g.apply_action(dm[0]); continue
                total += 1
                kids, fixed = p2._children(_clone(g), dm)
                q2 = p2._q(kids, fixed, me, 2); q1 = p2._q(kids, fixed, me, 1); q0 = p2._leaf(kids, fixed, me)
                i2, i1 = int(np.argmax(q2)), int(np.argmax(q1))
                if i2 != i1:
                    a2, a1 = dm[i2], dm[i1]
                    f2, f1 = features(g, a2, me), features(g, a1, me)
                    cat, sub = classify(f2, f1)
                    out.append(dict(cat=cat, sub=sub, f2=f2, f1=f1, me=me,
                        q2=(float(q2[i2]), float(q2[i1])), q1=(float(q1[i2]), float(q1[i1])), q0=(float(q0[i2]), float(q0[i1])),
                        state=dict(pos=g.pos.copy(), came=[list(x) for x in g.came_from], pending=list(g.pending),
                                   owed=g.throws_owed, turn=g.turn_count, cur=me),
                        a2=a2, a1=a1, d2=g.describe_action(a2), d1=g.describe_action(a1), nmoves=len(dm)))
                g.apply_action(dm[i2])
            if not g.is_over(): g.end_turn()
        ngames += 1
    return out, total

if __name__ == '__main__':
    N = int(sys.argv[2]); t = time.time()
    with get_context('spawn').Pool(4) as mp:
        res = mp.map(worker, [(700 + i, N // 16) for i in range(16)])
    rows = [r for o, _ in res for r in o]; total = sum(tt for _, tt in res)
    pickle.dump(dict(rows=rows, total=total, games=N), open(sys.argv[3], 'wb'))
    print('time', time.time()-t, 'decisions', total, 'disagree', len(rows), f'{len(rows)/total:.1%}')
    cnt = collections.Counter((r['cat'], r['sub']) for r in rows)
    for t, c in cnt.most_common():
        print(t, c, f'{c/len(rows):.1%}')
