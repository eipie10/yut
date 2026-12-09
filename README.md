# 윷놀이 강화학습 (Yut RL)

한국 전통 놀이 **윷놀이**를 강화학습 환경으로 직접 구현하고, 셀프플레이로 윷놀이 에이전트를 학습시킨 프로젝트입니다.

작성: 동현석 (20201580, 1인 팀)

규칙 기반 휴리스틱(greedy)을 기준선으로 두고, **PPO 셀프플레이**와 **afterstate 가치망 TD(λ) 셀프플레이 + 기댓값 탐색**을 비교했습니다.

- 보고서(PPT): [`docs/report.pptx`](docs/report.pptx)
- 학습된 모델: [`runs/td1/value.npz`](runs/td1/value.npz) ([바로 다운로드](https://github.com/eipie10/yut/raw/main/runs/td1/value.npz)) · 아래 [학습된 모델](#학습된-모델) 참고

## 핵심 결과

규칙 기반 greedy 상대 승률 (짝지은 평가 2000판, 괄호는 95% 신뢰구간)

| 에이전트 | 방법 | vs greedy | Elo (random=1000) |
|---|---|---|---|
| **TD + 2step 탐색** | afterstate 가치망 + 상대 응수까지 기댓값 탐색 | **70.9%** [69.1, 72.6] | 1575 |
| TD + 1step 탐색 | afterstate 가치망 + 내 턴 안 기댓값 탐색 | 65.8% [64.1, 67.6] | 1550 |
| TD, 탐색 없음 | afterstate 가치망만 | 63.6% [61.8, 65.5] | 1537 |
| PPO + 2step 탐색 | sp2 정책망·가치망 + 기댓값 탐색 | 59.8% [57.9, 61.7] | 1465 |
| PPO (sp2) | greedy 흉내 사전학습 + PPO 셀프플레이 | 51.0% [49.2, 52.8] | 1415 |
| PPO (sp1) | 무작위 초기화 PPO 셀프플레이 530만 스텝 | 40.6% [39.1, 42.1] | 1343 |
| random | 무작위 합법 수 | 7.8% [6.6, 9.0] | 1000 |

- 같은 가치망이라도 탐색을 붙이면 63.6% → 70.9% 로 오른다. 2step 탐색은 결정의 19.4% 에서 1step 과 다른 수를 두고, 그 대부분은 "상대의 다음 한 번 던지기에 잡히는 자리"를 피하는 수였다 ([분석 보고서](docs/1step_vs_2step.html)).
- PPO 셀프플레이는 승패(±1) 보상만으로는 윷의 운 때문에 신호가 약해 greedy 수준(약 51%)에서 정체했다.
  afterstate TD 는 2만 판 만에 그 수준에 도달했고 100만 판에 탐색 없이 66% 까지 올랐다.
- 시드 3개로 다시 학습해도 greedy 상대 승률의 시드 간 표준편차는 0.6%p 였다 ([실험 결과](#시드-반복과-λ-비교)).

## 설치

Python 3.10 이상.

```bash
git clone https://github.com/eipie10/yut.git
cd yut
pip install -r requirements.txt      # 플레이·평가만 할 때는 gymnasium numpy 만 있으면 됨
python -m pytest -q tests            # 환경·규칙·셀프플레이 테스트 (57개 통과, 2개는 sb3 없을 때 건너뜀)
```

## 실행 방법

### 1. 학습된 모델과 두기 / 구경하기 / 평가 (`play.py`)

```bash
python play.py                          # 나 vs 모델(TD + 2step 탐색). 터미널에서 번호로 수를 고름
python play.py --watch                  # 모델 vs greedy 한 판을 말판과 함께 구경
python play.py --eval 400               # 모델 vs greedy 짝지은 평가 400판 승률 + 95% CI
python play.py --budget 0 --eval 2000   # 탐색 없는 모델로 평가 (빠름, 약 20초)
```

`--budget` 은 탐색 깊이입니다. 0 = 가치망만, 1 = 내 턴 안의 윷 결과 조합까지(1step), 2 = 상대의 다음 던지기와 응수까지(2step, 가장 강함, 1코어 약 0.15초/판).

코드에서 쓰기:

```python
from selfplay.afterstate import AfterstatePolicy
from selfplay.arena import play_match, match_ci
from yut_env.policies import greedy_policy

agent = AfterstatePolicy("runs/td1/value.npz", budget=2)    # policy(game, legal_actions) -> action
res = play_match(agent, greedy_policy, 400, paired=True)
print(match_ci(res))                                        # (승률, 하한, 상한)
```

### 2. 학습

```bash
# ★ afterstate TD(λ) 셀프플레이 (최종 모델, 4코어 CPU 약 70분)
python -m selfplay.train_td --run runs/td1 --games 1000000
python -m selfplay.train_td --run runs/td_s1 --games 200000 --seed 1 --lam 0.7   # 시드·λ 바꿔 짧게

# PPO 셀프플레이 (비교용)
python -m selfplay.train --run runs/sp1 --total-steps 1500000                     # 무작위 초기화
python -m selfplay.pretrain --out runs/sp2/bc_init.zip --games 20000              # greedy 흉내 사전학습
python -m selfplay.train --run runs/sp2 --init runs/sp2/bc_init.zip \
    --lr 1e-4 --ent-coef 0.003 --p-baseline 0.2 --eval-games 4000
```

> 학습 스크립트는 multiprocessing 을 쓰므로 네트워크 드라이브가 아닌 로컬 폴더에서 실행하세요.

### 3. 리그 평가 (여러 모델 총당전, 승률표 + Elo)

```bash
python -m selfplay.evaluate --run runs/td1 --games 2000 --gens \
    --extra td0=after0:runs/td1/value.npz td1=after1:runs/td1/value.npz td2=after2:runs/td1/value.npz \
            sp2=npz:runs/sp2/best.npz
```

결과는 `runs/td1/league.md` 처럼 run 폴더에 저장됩니다.

### 4. 분석 스크립트

1step 과 2step 이 다르게 두는 수를 모으고 롤아웃으로 검증하는 스크립트는 [`analysis/README.md`](analysis/README.md) 참고.

## 학습된 모델

| 파일 | 내용 | 크기 |
|---|---|---|
| [`runs/td1/value.npz`](runs/td1/value.npz) | **최종 모델.** afterstate 가치망 (166-256-256-1 MLP, numpy 가중치). TD(λ=0.7) 셀프플레이 100만 판 | 427 KB |
| [`runs/sp2/best.npz`](runs/sp2/best.npz) | PPO 정책망 (sp2 gen_040, 사전학습 + 셀프플레이 210만 스텝) | 475 KB |
| [`runs/sp2/best_value.npz`](runs/sp2/best_value.npz) | 위 PPO 의 가치망 (기댓값 탐색용) | 427 KB |

모델은 torch 없이 numpy 만으로 실행됩니다. 학습 곡선과 로그는 각 run 폴더의 `metrics.csv`, `train.log`, 리그 평가는 `league.md` 에 있습니다.

## 문제 정의

### 환경 (`yut_env/`, 직접 구현)

- 1:1, 말 4개. 지름길은 모퉁이(5, 10)와 방(22)에서 **선택** (행동에 포함), 빽도 있음, 낙 확률 설정 가능(기본 0).
- 윷·모 또는 잡기 → 한 번 더 던짐 (윷·모로 잡으면 합쳐서 한 번만). 윷·모가 나오면 다시 던지기 전에 먼저 말을 옮길 수도 있음.
- 윷가락 4개가 각각 배(평평한 면)로 나올 확률 0.6 의 이항분포: 빽도 3.8%, 도 11.5%, 개 34.6%, 걸 34.6%, 윷 13.0%, 모 2.6% (빽도는 도의 1/4).
- `gymnasium.Env` API (`Yut-v0`), sb3-contrib `MaskablePPO` 호환 행동 마스크. 규칙 엔진 `YutGame` 은 gym 과 분리돼 셀프플레이·탐색에서 재사용.
- 전체 규칙표와 말판 번호는 [`docs/DETAILS.md`](docs/DETAILS.md).

### State / Action / Reward

| | 설계 |
|---|---|
| **State** `Box(166)` | 내 말 4개 위치 one-hot (4×31) + 내 말 진입 방향 (4) + 칸별 상대 말 수 (31) + 남은 윷 결과 개수 (6) + 남은 던질 권리 (1). 항상 "둘 차례인 플레이어" 시점 |
| **Action** `Discrete(49)` | `(윷 결과 × 4 + 말 번호) × 2 + 지름길 여부` (48개) + "먼저 던지기" (1개). 불가능하거나 중복인 행동은 마스크로 제거 |
| **Reward** | 이기면 +1, 지면 −1, 그 외 0 (희소 보상). 진행도·잡기 shaping 옵션은 있으나 기본 0 |
| **한 step** | 에이전트의 결정 하나. 상대 턴은 환경 안에서 진행 → 상대 입장에서는 "확률적 상대 + 윷" 단일 에이전트 MDP |

## 알고리즘

### A. PPO 셀프플레이 (`selfplay/train.py`)
- MaskablePPO (MLP 256-256), gamma 0.995. 한 세대 = 5만 스텝마다 체크포인트를 상대 풀에 추가.
- 상대 분포: 최신 자신 35% / random·greedy 10~20% / 과거 체크포인트 PFSP (가중치 `(1−승률)²`).
- sp1: 무작위 초기화, lr 3e-4, ent 0.01. sp2: greedy 행동 복제(BC) 사전학습 후 lr 1e-4, ent 0.003.

### B. afterstate TD(λ) 셀프플레이 (`selfplay/train_td.py`, 최종)
- 윷놀이는 "던지기(운)"와 "옮기기(결정)"가 분리돼 있어, **말을 옮긴 직후 상태(afterstate)** 는 운 없이 정해진다.
  그 상태의 승률 V(afterstate) 하나만 배우면 합법 수들의 afterstate 를 바로 비교해 수를 고를 수 있다 (TD-Gammon 과 같은 발상).
- 가치망 V: MLP 166 → 256 → 256 → 1 (ReLU, tanh 출력). 정책망 없음.
- epoch 마다 현재 V 로 4000판 셀프플레이 (ε=0.02 무작위 수) → 플레이어별 afterstate 열에 λ-return 목표 계산 → 회귀(Adam, lr 1e-3, batch 512).
- 하이퍼파라미터: λ=0.7, 100만 판(250 epoch), 4 프로세스 병렬.

### C. 기댓값 탐색 (`selfplay/afterstate.py`)
- **1step** (budget=1): 이번 턴에 남은 윷 결과를 모든 순서로 조합 + 윷·모 추가 던지기는 확률로 평균 → 턴 끝 afterstate 를 V 로 평가.
- **2step** (budget=2): 여기에 턴이 끝난 뒤 상대의 첫 던지기 6가지 결과마다 상대의 최선 응수(V 기준)를 확률로 평균.

## 실험 결과

### 평가 방법
- **짝지은 평가**: 플레이어별 윷 결과 열을 미리 정해 두고, 같은 윷 결과로 선후공만 바꿔 2판씩 둔다. 운의 영향이 상쇄돼 같은 판 수로도 신뢰구간이 좁아진다 (같은 정책끼리는 정확히 50%).
- 승률의 95% 신뢰구간 (짝 단위 정규 근사 / Wilson), Bradley-Terry Elo (random=1000, 부트스트랩 CI).
- 학습 중 자동 평가로 고른 체크포인트는 선택 편향이 있어, 최종 수치는 새 시드로 다시 평가했다.

### 학습 곡선
- TD (`runs/td1/metrics.csv`): greedy 상대 승률 (탐색 없음) 10만 판 61.2% → 40만 판 63.4% → 80만 판 66.6% → 100만 판 65.9%. 50만 판 이후 완만.
- PPO sp1 (`runs/sp1/metrics.csv`): 16만 스텝 15% → 100만 스텝 33% → 270만 스텝 40% 이후 정체.
- PPO sp2 (`runs/sp2/metrics.csv`): 사전학습 직후 48% → 셀프플레이 200만 스텝 51~52% 에서 정체.

### 시드 반복과 λ 비교
과제 요건에 맞춰 시드와 λ 를 바꿔 다시 학습하고, 모든 모델을 같은 새 시드의 짝지은 4000판(탐색 없음, vs greedy)으로 평가했다
(`python analysis/seed_lambda_eval.py`, 결과 `analysis/seed_lambda_results.json`).

| 설정 | 학습량 | vs greedy [95% CI] |
|---|---|---|
| λ=0.7, seed 0 (`runs/td1/value_200k.npz`) | 20만 판 | 62.8% [61.5, 64.2] |
| λ=0.7, seed 1 (`runs/td_seed1`) | 20만 판 | 61.8% [60.5, 63.1] |
| λ=0.7, seed 2 (`runs/td_seed2`) | 20만 판 | 62.8% [61.5, 64.1] |
| **시드 3개 평균** | | **62.5%**, 시드 간 표준편차 0.6%p, 평균의 95% CI (t분포, n=3) 61.0~64.0% |
| λ=0.0, seed 0 (`runs/td_lam0.0`) | 10만 판 | 61.8% [60.4, 63.1] |
| λ=0.7, seed 0 (`runs/td1/value_100k.npz`) | 10만 판 | 60.0% [58.7, 61.3] |
| λ=0.9, seed 0 (`runs/td_lam0.9`) | 10만 판 | 58.1% [56.7, 59.4] |

- 학습 결과가 시드에 안정적이다 (세 시드 모두 62~63%).
- λ=0.9 가 가장 낮았다 (분산이 큰 몬테카를로 쪽 목표값). λ=0.0 이 0.7 보다 1.8%p 높았지만 λ마다 시드가 하나뿐이라 단정하기는 어렵다.

### 1step vs 2step 분석
- 2step 끼리 2000판을 두며 선택지가 2개 이상인 결정 65,162개를 1step 에게도 물었더니 **19.4%** 에서 수가 갈렸다.
- 갈린 대표 국면 42개를 수마다 4000판씩 끝까지 둬 보니 2step 의 수가 22개, 1step 의 수가 7개에서 더 이겼다 (13개는 1%p 이내).
- 2step 이 틀린 경우는 탐색 자체보다 가치망이 같은 국면을 내 시점과 상대 시점에서 일관되지 않게 평가하는 문제에서 왔다.
- 자세한 내용: [`docs/1step_vs_2step.html`](docs/1step_vs_2step.html) (다운로드해서 브라우저로 열기)

## 토의 및 한계
- 윷놀이는 운의 비중이 커서, 승패 보상만 쓰는 정책경사(PPO)는 기본기(먼저 던지기, 잡을 수 있을 때 잡기)조차 잘 배우지 못했다. 결정과 운을 분리하는 afterstate 가치 학습이 훨씬 효율적이었다.
- 2step 탐색은 강하지만 1step 보다 약 7배 느리다. 탐색 결과를 다시 가치망에 증류하면 탐색 없이도 강한 모델을 기대할 수 있다.
- 개선 후보: 상대 시점 afterstate 를 함께 학습해 가치망의 시점 일관성 높이기, 낙 확률이 있는 규칙에서 재학습, 사람 대국 데이터와의 비교.

## 프로젝트 구조

```
yut/
├── play.py              # 학습된 모델과 두기 / 구경 / 빠른 평가
├── yut_env/             # 윷놀이 규칙 엔진 + gymnasium 환경
│   ├── rules.py         #   YutConfig, 말판 그래프, 이동, 윷 확률
│   ├── game.py          #   YutGame 규칙 엔진
│   ├── env.py           #   YutEnv (Yut-v0), 관측 인코딩, 행동 마스크
│   ├── policies.py      #   random / greedy 기준 정책
│   └── render.py        #   텍스트 말판
├── selfplay/
│   ├── train_td.py      # ★ afterstate TD(λ) 셀프플레이
│   ├── afterstate.py    # ★ afterstate 가치망 정책 + 1step/2step 탐색
│   ├── train.py         # PPO 셀프플레이 (PFSP 상대 풀)
│   ├── pretrain.py      # greedy 행동 복제 사전학습
│   ├── search.py        # PPO 정책망·가치망 위 기댓값 탐색
│   ├── train_value.py   # (실험) 대국 결과 가치망
│   ├── evaluate.py      # 리그 평가 (승률표, Elo)
│   ├── arena.py         # 대전, 짝지은 평가, 신뢰구간
│   ├── pool.py, agents.py
├── analysis/            # 1step vs 2step 등 수 분석 스크립트
├── tests/               # pytest
├── runs/                # 학습 결과 (모델 npz, metrics.csv, train.log, league.md)
└── docs/                # 보고서 PPT, 상세 규칙 문서, 분석 보고서 HTML
```

## 참고
- G. Tesauro, "Temporal Difference Learning and TD-Gammon", 1995 (afterstate 가치 + TD(λ) 셀프플레이 발상).
- 송승규 외, 윷놀이 강화학습 관련 논문 (2024), NHN FORWARD 2022 윷놀이 AI 발표 (afterstate 학습, 짝지은 평가 아이디어). 코드는 모두 직접 구현.
