import sys, os, pickle, json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
sys.path.insert(0, sys.argv[1])
import numpy as np
from multiprocessing import get_context
from yut_env.game import YutGame
from yut_env.rules import YutConfig, RESULT_NAMES
from yut_env.render import render_text
from selfplay.afterstate import AfterstatePolicy
VAL = sys.argv[2]

def build(st, seed):
    g = YutGame(YutConfig()); g.reset(seed=seed, first_player=0)
    g.pos = st['pos'].copy(); g.came_from = [list(x) for x in st['came']]
    g.pending = list(st['pending']); g.throws_owed = st['owed']; g.turn_count = st['turn']; g.current_player = 0
    return g

def job(args):
    st, a, seeds = args
    pol = AfterstatePolicy(VAL, budget=0)
    wins = 0
    for s in seeds:
        g = build(st, s)
        g.apply_action(a)
        while not g.is_over() and not g.turn_done():
            g.apply_action(pol(g, g.legal_actions()))
        if not g.is_over(): g.end_turn()
        while not g.is_over() and g.turn_count < 1000:
            g.play_turn(pol)
        wins += (g.winner == 0)
    return wins

if __name__ == '__main__':
    d = pickle.load(open(sys.argv[3], 'rb')); rows = d['rows']
    rng = np.random.default_rng(0)
    types = ['골인 차이: greedy만 골인', '새 말 내기 차이: greedy가 새 말', '업기 차이: greedy만 업음', '어느 말을 움직일지 차이',
             '지름길 선택 차이', '잡기 차이: greedy만 잡음', '새 말 내기 차이: 모델이 새 말', '빽도 사용 차이']
    N = int(sys.argv[4]); out = []
    with get_context('spawn').Pool(4) as mp:
        for t in types:
            cand = [r for r in rows if r['type'] == t and len(r['state']['pending']) == 1 and r['state']['owed'] == 0
                    and 0.05 < r['dv'] < 0.4 and r['state']['turn'] > 4]
            if t == '잡기 차이: greedy만 잡음':
                cand = [r for r in rows if r['type'] == t and r['state']['owed'] == 0 and 0.03 < r['dv'] < 0.5]
            picks = [cand[i] for i in rng.choice(len(cand), size=min(3, len(cand)), replace=False)]
            for r in picks:
                res = []
                for a in (r['a'], r['ga']):
                    chunks = [(r['state'], a, list(range(5000 + k * N // 8, 5000 + (k + 1) * N // 8))) for k in range(8)]
                    res.append(sum(mp.map(job, chunks)) / N)
                g = build(r['state'], 0)
                out.append(dict(type=t, board=render_text(g), desc_m=r['desc_m'], desc_g=r['desc_g'], fm=r['fm'], fg=r['fg'],
                                vm=(r['vm'] + 1) / 2, vg=(r['vg'] + 1) / 2, roll_m=res[0], roll_g=res[1]))
                o = out[-1]
                print(f"\n##### {t}\n{o['board']}\n모델: {o['desc_m']} → {r['fm']['start']}→{r['fm']['dest']} (잡힐확률 {r['fm']['hitp']:.2f}, 예측승률 {o['vm']:.3f}, 롤아웃 {o['roll_m']:.3f})"
                      f"\ngreedy: {o['desc_g']} → {r['fg']['start']}→{r['fg']['dest']} (잡힐확률 {r['fg']['hitp']:.2f}, 예측승률 {o['vg']:.3f}, 롤아웃 {o['roll_g']:.3f})", flush=True)
    pickle.dump(out, open(sys.argv[5], 'wb'))
