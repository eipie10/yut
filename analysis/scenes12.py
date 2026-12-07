import sys, os, pickle, json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
ROOT = sys.argv[1]; sys.path.insert(0, ROOT)
import numpy as np
from multiprocessing import get_context
from yut_env.game import YutGame
from yut_env.rules import YutConfig, RESULT_NAMES, HOME, FINISHED
from yut_env.env import encode_observation
from selfplay.afterstate import AfterstatePolicy, _turn_continues
from selfplay.search import _clone
VAL = os.path.join(ROOT, "runs/td1/value.npz")

def build(st, seed):
    g = YutGame(YutConfig()); g.reset(seed=seed, first_player=st['cur'])
    g.pos = st['pos'].copy(); g.came_from = [list(x) for x in st['came']]
    g.pending = list(st['pending']); g.throws_owed = st['owed']; g.turn_count = st['turn']; g.current_player = st['cur']
    return g

def job(args):
    st, a, seeds, b = args
    pol = AfterstatePolicy(VAL, budget=b)
    me = st['cur']; wins = 0
    for s in seeds:
        g = build(st, s)
        g.apply_action(a)
        while not g.is_over() and not g.turn_done():
            g.apply_action(pol(g, g.legal_actions()))
        if not g.is_over(): g.end_turn()
        while not g.is_over() and g.turn_count < 1000:
            g.play_turn(pol)
        wins += (g.winner == me)
    return wins

def opp_breakdown(pol, st, a):
    """a 를 둔 뒤 턴이 끝날 때: 상대 첫 던지기 결과별 (확률, 상대 최선 응수 후 내 승률, 상대 응수 설명, 잡힘 여부)."""
    g = build(st, 0); me = st['cur']
    c = _clone(g); c.apply_action(a)
    if c.winner is not None or _turn_continues(c): return None
    v_mine = float(pol.v(encode_observation(c, me))[0])
    gg = _clone(c); gg.end_turn(); gg.turn_count += 1; gg.throws_owed = 1; opp = gg.current_player
    rows = []
    for r, p in pol.outcomes(gg.config):
        t = pol._throw(gg, r)
        desc = ''; cap = False
        if _turn_continues(t):
            if t.throws_owed > 0:
                v_opp = float(pol.v(encode_observation(t, opp))[0]); desc = '한 번 더 던짐'
            else:
                moves = [x for x in t.legal_actions() if x != t.throw_action]
                kids, fixed = pol._children(t, moves)
                vals = pol._leaf(kids, fixed, opp); j = int(np.argmax(vals)); v_opp = float(vals[j])
                rr, pc, sc = t.decode_action(moves[j]); cc = _clone(t); info = cc.apply_action(moves[j])
                cap = len(info.captured) > 0
                desc = f"{RESULT_NAMES[rr]}: {'대기' if info.start == HOME else info.start}→{'골인' if info.dest == FINISHED else info.dest}" + (" 잡기" if cap else "")
        else:
            t.pending, t.throws_owed = [], 0
            v_opp = float(pol.v(encode_observation(t, opp))[0]); desc = '움직일 수 없음'
        rows.append(dict(r=RESULT_NAMES[r], p=p, win=(1 - v_opp) / 2, desc=desc, cap=cap))
    return dict(v_after=(v_mine + 1) / 2, rows=rows, exp=sum(x['p'] * x['win'] for x in rows))

if __name__ == '__main__':
    d = pickle.load(open(sys.argv[2], 'rb')); rows = d['rows']
    N = int(sys.argv[3]); per = int(sys.argv[4]); rb = int(sys.argv[5])
    rng = np.random.default_rng(1)
    pol = AfterstatePolicy(VAL, budget=2)
    cats = {}
    for r in rows: cats.setdefault((r['cat'], r['sub']), []).append(r)
    out = []
    with get_context('spawn').Pool(4) as mp:
        for cat, rs in sorted(cats.items(), key=lambda kv: -len(kv[1])):
            cand = [r for r in rs if r['state']['turn'] > 4 and r['state']['owed'] == 0 and len(r['state']['pending']) == 1
                    and (r['q2'][0] - r['q2'][1]) > 0.02 and (r['q1'][1] - r['q1'][0]) > 0.01]
            if len(cand) < per:
                cand = [r for r in rs if r['state']['turn'] > 4 and r['state']['owed'] == 0 and len(r['state']['pending']) <= 2]
            if not cand: continue
            picks = [cand[i] for i in rng.choice(len(cand), size=min(per, len(cand)), replace=False)]
            for r in picks:
                res = []
                for a in (r['a2'], r['a1']):
                    chunks = [(r['state'], a, list(range(9000 + k * N // 8, 9000 + (k + 1) * N // 8)), rb) for k in range(8)]
                    res.append(sum(mp.map(job, chunks)) / N)
                o = dict(r); o['roll2'], o['roll1'] = res
                o['bd2'] = opp_breakdown(pol, r['state'], r['a2']); o['bd1'] = opp_breakdown(pol, r['state'], r['a1'])
                out.append(o)
                print(cat, r['sub'], r['d2'], 'vs', r['d1'], f"q2 {r['q2']} q1 {r['q1']} roll {res}", flush=True)
    pickle.dump(out, open(sys.argv[6], 'wb'))
