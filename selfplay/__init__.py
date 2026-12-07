"""윷놀이 셀프플레이 학습 파이프라인.

- agents.py : 학습된 정책을 numpy 로 빠르게 돌리는 NumpyPolicy (상대/평가용)
- pool.py   : 과거 체크포인트 풀 + PFSP 상대 샘플링
- arena.py  : 두 정책 대전, Wilson 신뢰구간, Bradley-Terry Elo
- train.py  : MaskablePPO 셀프플레이 학습 (python -m selfplay.train)
- evaluate.py : 리그 평가표 + Elo (python -m selfplay.evaluate)
"""
