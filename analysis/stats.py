import pickle, collections, numpy as np, sys
sys.path.insert(0, sys.argv[1])
from yut_env.rules import RESULT_NAMES, HOME
d = pickle.load(open(sys.argv[2], 'rb')); rows = d['rows']
def name(n): return '대기' if n == HOME else ('남' if n == 29 else str(n))
for t in sorted(set(r['type'] for r in rows), key=lambda t: -sum(r['type']==t for r in rows)):
    rs = [r for r in rows if r['type'] == t]
    print(f'\n== {t} ({len(rs)})')
    print(' hitp model/greedy: %.3f / %.3f' % (np.mean([r['fm']['hitp'] for r in rs]), np.mean([r['fg']['hitp'] for r in rs])))
    print(' model result:', collections.Counter(RESULT_NAMES[r['fm']['result']] for r in rs).most_common(6))
    print(' greedy result:', collections.Counter(RESULT_NAMES[r['fg']['result']] for r in rs).most_common(6))
    print(' model start:', collections.Counter(name(r['fm']['start']) for r in rs).most_common(6), ' dest:', collections.Counter(name(r['fm']['dest']) for r in rs).most_common(5))
    print(' greedy start:', collections.Counter(name(r['fg']['start']) for r in rs).most_common(6), ' dest:', collections.Counter(name(r['fg']['dest']) for r in rs).most_common(5))
    print(' model new/stack/cap/sc:', np.mean([r['fm']['new'] for r in rs]).round(2), np.mean([r['fm']['stack'] for r in rs]).round(2), np.mean([r['fm']['capture'] for r in rs]).round(2), np.mean([r['fm']['sc'] for r in rs]).round(2),
          ' greedy:', np.mean([r['fg']['new'] for r in rs]).round(2), np.mean([r['fg']['stack'] for r in rs]).round(2), np.mean([r['fg']['capture'] for r in rs]).round(2), np.mean([r['fg']['sc'] for r in rs]).round(2))
    print(' pending>1:', np.mean([len(r['state']['pending'])>1 for r in rs]).round(2), ' n_moved model/greedy', np.mean([r['fm']['n_moved'] for r in rs]).round(2), np.mean([r['fg']['n_moved'] for r in rs]).round(2))
