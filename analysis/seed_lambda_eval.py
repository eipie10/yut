"""시드·λ 반복 실험 최종 평가: 각 가치망(탐색 없음) vs greedy, 새 시드 짝지은 4000판.

    python analysis/seed_lambda_eval.py
"""
import sys, json, numpy as np
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from multiprocessing import Pool
from selfplay.afterstate import AfterstatePolicy
from selfplay.arena import play_match, match_ci
from yut_env.policies import greedy_policy
N, SEED, K = 4000, 777, 4
R = lambda p: os.path.join(ROOT, 'runs', p)
models = {'s0': R('td1/value_200k.npz'), 's1': R('td_seed1/value.npz'), 's2': R('td_seed2/value.npz'),
          'l0.7': R('td1/value_100k.npz'), 'l0.0': R('td_lam0.0/value.npz'), 'l0.9': R('td_lam0.9/value.npz')}
def job(a):
    path, k = a
    return play_match(AfterstatePolicy(path, budget=0), greedy_policy, N // K, seed=SEED + k * 100000)
if __name__ == '__main__':
    out = {}
    with Pool(K) as p:
        for name, path in models.items():
            res = np.concatenate(p.map(job, [(path, k) for k in range(K)]))
            pr, lo, hi = match_ci(res)
            out[name] = dict(p=float(pr*100), lo=float(lo*100), hi=float(hi*100)); print(name, out[name], flush=True)
    json.dump(out, open(os.path.join(ROOT, 'analysis/seed_lambda_eval.json'), 'w'), indent=1)
