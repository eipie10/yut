# greedy와 다르게 두는 수 분석

```bash
cd yut_rl
python analysis/collect.py . runs/td1/value.npz 2000 disagree.pkl   # 모델 vs greedy 2000판, 불일치 수집·유형 분류
python analysis/stats.py . disagree.pkl                              # 유형별 통계
python analysis/rollout.py . runs/td1/value.npz disagree.pkl 2000 scenes.pkl   # 유형별 장면 롤아웃(수마다 2000판)
```

# 1step(budget=1) vs 2step(budget=2) 판단 차이 (2026-12-07)

```bash
python -I analysis/collect12.py . 2000 dis12.pkl                 # 2step 셀프플레이, 갈리는 수 수집·분류
python -I analysis/scenes12.py . dis12.pkl 4000 3 0 scenes12.pkl  # 유형별 3국면, 수마다 4000판 롤아웃(이어서는 budget=0)
python analysis/gen_report.py scenes.pkl disagree.pkl report.html  # 보고서 HTML
```

# 시드·λ 반복 실험 (2026-12-07)

```bash
python -m selfplay.train_td --run runs/td_seed1 --games 200000 --seed 1
python -m selfplay.train_td --run runs/td_lam0.0 --games 100000 --seed 0 --lam 0.0
python analysis/seed_lambda_eval.py      # 모든 모델 vs greedy 새 시드 짝지은 4000판
```
