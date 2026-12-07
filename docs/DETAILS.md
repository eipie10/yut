# 윷놀이 강화학습 환경 (Gymnasium)

`gymnasium.Env` API를 따르는 윷놀이 시뮬레이터입니다. 에이전트 1명(플레이어 A) 대 상대 정책(플레이어 B)의 1:1, 말 4개가 기본입니다.

```
yut_rl/
├── yut_env/
│   ├── rules.py     # YutConfig(규칙 설정), 말판 그래프, 이동, 윷 던지기 확률
│   ├── game.py      # YutGame: 순수 규칙 엔진 (gym과 무관, self-play/MCTS에도 재사용 가능)
│   ├── env.py       # YutEnv(gym.Env), 관측 인코딩
│   ├── policies.py  # 상대 정책: random, greedy(휴리스틱)
│   └── render.py    # 텍스트 말판 렌더링
├── selfplay/        # 셀프플레이 학습 파이프라인 (아래 '셀프플레이 학습' 참고)
│   ├── train.py     # MaskablePPO + 과거 체크포인트 풀(PFSP) 셀프플레이
│   ├── pretrain.py  # greedy 흉내 사전학습(behavior cloning) → 셀프플레이 출발점
│   ├── train_td.py  # ★ afterstate 가치망 TD(λ) 셀프플레이 학습 (현재 최고)
│   ├── afterstate.py # afterstate 가치망 정책 + 기댓값 탐색
│   ├── search.py    # 정책망+가치망 위의 기댓값 탐색(expectimax) 정책
│   ├── train_value.py # (실험) 셀프플레이 대국 결과로 전용 가치망 학습
│   ├── evaluate.py  # 리그 총당전: 승률 Wilson CI + Bradley-Terry Elo
│   ├── pool.py      # 상대 풀과 PFSP 샘플링
│   ├── arena.py     # 대전/통계 유틸
│   └── agents.py    # 학습된 정책을 numpy 로 실행 (상대/평가용)
├── tests/           # pytest 56개
└── examples/
    ├── random_agent.py        # 랜덤 에이전트 데모 + 승률 통계
    └── train_maskable_ppo.py  # MaskablePPO 단일 상대 학습 예시
```

## 빠른 시작

```bash
pip install gymnasium numpy pytest
cd yut_rl
python -m pytest -q tests
python examples/random_agent.py               # 한 판 진행 과정 + 500판 승률
python examples/random_agent.py --opponent greedy --nak 0.05 --quiet --games 2000
```

```python
import gymnasium as gym
import numpy as np
import yut_env                      # "Yut-v0" 등록
from yut_env import YutConfig

env = gym.make("Yut-v0", config=YutConfig(nak_prob=0.05), opponent="greedy", render_mode="ansi")
obs, info = env.reset(seed=0)
done = False
while not done:
    action = np.random.choice(np.flatnonzero(info["action_mask"]))   # 합법 수 중 랜덤
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(env.render(), reward)
```

## 규칙 (확정본)

| 항목 | 내용 | 설정 |
|---|---|---|
| 인원 / 말 | 1:1, 각 4개 | `n_players=2`, `n_pieces=4` |
| 윷 확률 | 윷가락 4개가 각각 배(평평한 면)로 나올 확률 p. 배 개수 1=도, 2=개, 3=걸, 4=윷, 0=모 | `p_flat=0.6` 또는 `throw_probs={값: 확률}` |
| 빽도 | 도 중에서 표시된 가락 하나만 배로 나오면 빽도(도의 1/4). 직전 칸으로 한 칸 후퇴 | `use_backdo=True` |
| 빽도 (판에 말이 없을 때) | 기본: 쓸 수 없어서 버려짐 | `backdo_home_to_board=True`면 출발점 뒤(19번)에 올림 |
| 한 번 더 | 윷·모가 나오면 한 번 더. 잡아도 한 번 더. **윷·모로 잡으면 합쳐서 한 번만 더** (고정 규칙) | `extra_throw_on_yut_mo`, `extra_throw_on_capture` |
| 던지기 전 옮기기 | 윷·모가 나오면 **다시 던지기 전에 먼저 말을 옮길 수 있음**. 옮긴 수는 취소되지 않음 | 항상 |
| 낙 | 낙이 나오면 **아직 옮기지 않은 이번 턴 결과가 전부 취소**되고 턴 종료 | `nak_prob=0.0` (원하는 값으로) |
| 지름길 | 모퉁이(5, 10)에서 출발할 때 지름길/바깥길을 **선택**. 방(22)에 첫 모퉁이 쪽에서 들어와 섰다면 직진(찌모)/꺾기(참먹이) 선택. 뒷모 쪽에서 들어온 말은 참먹이 쪽뿐 | 행동에 포함 |
| 방을 지나칠 때 | 멈추지 않고 지나가면 직진 | `center_pass_to_finish=False` |
| 업기 / 잡기 | 내 말 위에 서면 업혀서 함께 이동, 상대 말 칸에 서면 그 칸의 상대 말 전부 잡음 | `allow_stacking=True` |
| 나기 | 참먹이(0)를 **지나가야** 남. 참먹이에 딱 서면 다음에 도~모 아무 결과로나 남. 빽도가 나오면 나지 않고 왔던 칸(19 또는 28)으로 물러남 | `finish_on_arrival=False` |
| 승리 | 말 4개가 먼저 모두 나면 승 | |

### 말판 번호

```
10 ─ 9 ─ 8 ─ 7 ─ 6 ─ 5          지름길 A: 5 → 20 → 21 → 22 → 23 → 24 → 15
11   25           20    4       지름길 B: 10 → 25 → 26 → 22 → 27 → 28 → 0
12       26   21        3       방에서 꺾기: 22 → 27 → 28 → 0
         22(방)
13       23   27        2       대기 = -1, 난 말 = 29
14   24           28    1
15 ─16 ─17 ─18 ─19 ─ 0(참먹이)
```

## 설계

### 한 step의 의미
- 에이전트의 **결정 하나** = 한 step 입니다. 결정은 "어떤 결과로 어떤 말을 (지름길로/아니게) 옮길지" 또는 "남은 던질 권리로 먼저 던지기" 입니다.
- 결정할 게 없는 던지기(턴 시작, 옮길 결과가 없을 때)는 자동으로 합니다.
- 에이전트 턴이 끝나면 상대 턴 전체를 환경 안에서 진행하고, 에이전트가 다시 결정할 수 있는 시점의 관측을 돌려줍니다. 그래서 상대 입장에서는 환경 = "확률적인 상대 + 윷"인 단일 에이전트 MDP 입니다.

### 행동 공간 `Discrete(49)`
- `0..47`: `action = (결과번호 * 4 + 말번호) * 2 + 지름길`
  - 결과번호 0=빽도, 1=도, 2=개, 3=걸, 4=윷, 5=모 / 지름길 1=지름길, 0=바깥길·직진
- `48`: 먼저 던지기 (던질 권리가 남아 있을 때만)
- **행동 마스크**: `info["action_mask"]` 와 `env.action_masks()` (sb3-contrib `MaskablePPO` 호환). 중복 행동은 마스크에서 제거합니다. 업힌 말 묶음은 가장 작은 번호 말로만, 대기 말은 가장 작은 번호 하나로만, 지름길 비트는 선택지가 갈리는 칸에서만 1을 허용합니다.
- 마스크 밖 행동은 기본적으로 `ValueError`. `illegal_action="penalize"`로 두면 상태는 그대로 두고 `illegal_penalty`(-0.1)를 줍니다 (마스크를 못 쓰는 알고리즘용).

### 관측 공간 `Box(0, 1, (166,), float32)` (에이전트 시점)
| 구간 | 크기 | 내용 |
|---|---|---|
| 내 말 위치 | 4 × 31 | 말마다 [대기, 0~28번 칸, 남] one-hot (말 번호가 행동과 연결되므로 말별로 표현) |
| 내 말 진입 방향 | 4 | 직전 칸이 지름길 쪽(24/26/28)인지. 빽도 방향과 방(22)의 선택지에 영향 |
| 상대 말 분포 | 31 | 칸별 상대 말 개수 / 4 |
| 남은 윷 결과 | 6 | 결과별 개수 × 0.25 (최대 1) |
| 남은 던질 권리 | 1 | min(권리, 4) / 4 |

`yut_env.encode_observation(game, player)`로 아무 플레이어 시점이든 같은 형식으로 만들 수 있어 self-play 상대를 붙이기 쉽습니다.

### 보상
- 기본은 희소 보상: 이기면 `+1`, 지면 `-1`, 그 외 0.
- 선택 shaping: `progress_reward`(내 진행도 − 상대 진행도 변화량 × 계수), `capture_reward`(잡으면 +, 잡히면 −). 기본 0.
- `max_turns`(1000)를 넘기면 `truncated=True`.

### 상대 처리
- `opponent="random" | "greedy" | 함수(game, legal_actions) -> action`.
- greedy: 잡기 > 나기 > 업기 > 남은 거리를 가장 많이 줄이는 수 (낙 확률이 0이면 던질 권리를 먼저 씀).
- 누가 먼저 할지는 `first_player="random"`(기본) / 0 / 1.
- self-play: 학습 중인 모델을 함수로 감싸 `opponent`에 넣으면 됩니다.
  ```python
  from yut_env import encode_observation
  def model_opponent(game, legal):
      obs = encode_observation(game, game.current_player)
      a, _ = model.predict(obs, action_masks=game.action_mask().astype(bool), deterministic=False)
      return int(a)
  env = YutEnv(opponent=model_opponent)
  ```

## 검증 결과
- `pytest` 52개 통과 (이동 경로, 지름길 선택, 빽도, 낙 취소, 잡기·추가 던지기, 업기, 승리 조건, `gymnasium.utils.env_checker.check_env`, 시드 재현성, 여러 규칙 변형에서 무작위 대국 종료).
- 랜덤 vs 랜덤 300판: 승률 53.0%, 대국당 에이전트 결정 약 28번.
- 랜덤 에이전트 vs greedy (낙 5%) 1000판: 랜덤 승률 8.6% → greedy가 학습 목표치로 쓸 만한 베이스라인입니다.

## 학습 팁
- `MaskablePPO`(sb3-contrib)로 시작하는 것을 권합니다: `examples/train_maskable_ppo.py`.
- 대국이 수십 step이라 `gamma`는 0.99~0.999 정도로 높게.
- random → greedy → 자기 자신(self-play) 순으로 상대를 바꾸는 커리큘럼이 효과적일 가능성이 큽니다.

## 셀프플레이 학습

```bash
pip install sb3-contrib          # torch, stable-baselines3 함께 설치됨
cd yut_rl
python -m selfplay.train --run runs/sp1 --total-steps 3000000      # 학습
python -m selfplay.train --run runs/sp1 --total-steps 6000000 --resume   # 이어서 학습
python -m selfplay.evaluate --run runs/sp1 --games 2000 --every 5  # 리그 평가 → runs/sp1/league.md
```

**구조 (한 세대 = `--gen-steps` 스텝, 기본 5만)**
1. 매 판 시작할 때 상대를 하나 뽑는다.
   - 35% 최신 체크포인트 (사실상 현재 자신과 대결)
   - 10% 고정 기준 상대 random / greedy (기본기를 잊지 않도록)
   - 55% 과거 체크포인트 전체에서 **PFSP**: 가중치 `(1 - 승률)^2`, 즉 내가 잘 못 이기는 상대를 더 자주 뽑는다.
2. 학습 중 나온 모든 판의 승패로 상대별 승률을 추적한다 (오래된 결과는 감쇠).
3. 세대가 끝나면 체크포인트를 풀에 추가한다 (최대 50개, 넘으면 가장 쉬운 옛 상대부터 제거, 첫 체크포인트는 유지).
4. `--eval-every` 세대마다 random/greedy 상대로 `--eval-games`판 평가해서 `metrics.csv` 에 Wilson 95% 신뢰구간과 함께 기록한다.

상대 체크포인트는 확률적으로(정책 분포에서 샘플링) 두어 다양성을 유지하고, 평가 때는 최빈 수로 둔다.
보상은 승 +1 / 패 -1 만 쓴다. `--progress-reward` 로 약한 진행도 shaping 을 켤 수 있지만, 이상한 전략에 빠질 수 있어 기본은 0.

**run 폴더 내용**: `checkpoints/gen_XXX.{zip,npz}` (sb3 모델 / numpy 정책), `latest.zip`, `pool.json` (풀과 상대별 승률),
`metrics.csv` (세대별 학습 승률, baseline 평가), `league.md` / `league.json` (리그 평가 결과).

**평가 읽는 법**: 윷놀이는 운이 커서 300판으로는 ±5%p 정도 흔들린다. 2000판이면 ±2%p 정도.
Elo 는 random = 1000 기준 Bradley-Terry 추정치로, 100점 차이 ≈ 64% 승률, 200점 ≈ 76%.
진짜 강해지고 있는지는 최신 체크포인트의 Elo 가 과거 체크포인트와 greedy 보다 계속 올라가는지로 판단한다.
최신 체크포인트가 과거 특정 체크포인트에게만 지는 패턴(가위바위보 순환)이 보이면 `--p-latest` 를 낮추고 풀 비중을 높이면 된다.

### greedy 사전학습 + 셀프플레이 (권장 순서)

```bash
python -m selfplay.pretrain --out runs/sp2/bc_init.zip --games 20000          # 약 2분
python -m selfplay.train --run runs/sp2 --init runs/sp2/bc_init.zip \
    --lr 1e-4 --ent-coef 0.003 --p-baseline 0.2 --eval-games 4000 --stop-vs-greedy 0.51
```

`--stop-vs-greedy` 로 멈춘 체크포인트는 여러 번 평가한 것 중 운 좋게 높게 나온 것일 수 있으니,
`evaluate.py` 로 다른 시드에서 다시 확인해야 한다.

### 학습 기록 (2026-11-30, 4코어 CPU)

| run | 방법 | 스텝 | vs greedy (새 시드 2만 판) |
|---|---|---|---|
| sp1 | 무작위 초기화 셀프플레이 | 530만 | 약 41% (정체, 100만 스텝당 +1%p) |
| sp2 gen_000 | greedy 흉내 사전학습만 | 0 | 47.6% [46.9, 48.3] |
| sp2 gen_040 (`runs/sp2/best.npz`) | 사전학습 + 셀프플레이 | 210만 | **51.5% [50.8, 52.2]** |

- sp1 이 정체된 이유: 낙이 없을 때 먼저 던지는 게 손해가 없는데도 절반만 던졌고, 잡을 수 있는 상황에서 62%만 잡았다.
  승패(±1)만으로 이런 기본기를 배우기엔 윷의 운 때문에 신호가 너무 약했다.
- sp2 는 200만 스텝 이후 greedy 대비 51~53% 에서 정체했다. 더 강해지려면 학습 규모를 크게 늘리거나,
  주사위 결과에 대한 기댓값 탐색(TD-Gammon 의 2-ply 탐색 같은)을 붙이는 것이 다음 단계다.

### 기댓값 탐색 (TD-Gammon 방식)

`selfplay/search.py` 의 `SearchPolicy` 는 둘 차례마다 윷 결과(도·개·걸·윷·모·빽도, 낙)를 확률대로 펼쳐서
내 수는 최댓값, 던지기는 기댓값으로 계산하고, 끝(상대 차례 또는 깊이 한계)은 가치망으로 평가한다.
`budget` 은 내 쪽에서 펼치는 던지기 횟수다 (2 = 이번 턴 + 한 번 더 던지는 경우까지, 그 뒤 상대의 첫 던지기까지).

```python
from selfplay.search import SearchPolicy
agent = SearchPolicy("runs/sp2/best.npz", "runs/sp2/best_value.npz", budget=2)   # policy(game, legal) -> action
```
```bash
python -m selfplay.evaluate --run runs/sp2 --gens 40 --games 2000 \
    --extra best_search2=search2:runs/sp2/best.npz:runs/sp2/best_value.npz
```

| 플레이어 (gen_040 기반) | vs greedy | 속도 (1코어) |
|---|---|---|
| 정책망만 | 50.6% [49.0, 52.1] (4000판) | 약 0.007초/판 |
| 탐색 budget=1 | 51.7% [50.2, 53.3] (4000판) | 약 0.03초/판 |
| **탐색 budget=2** | **58.0% [57.0, 59.1] (새 시드 8000판)** | 약 0.75초/판 |

- 대국 결과로 따로 학습한 가치망(`train_value.py`, 10만 판)은 오히려 탐색 성능이 낮았다 (budget=2 에서 53.5%).
  승패는 운이 커서 비슷한 상태끼리의 미세한 차이를 못 배우는 반면, PPO 가치망은 할인(gamma) 덕분에
  '빨리 이기는 상태'를 더 높게 쳐서 탐색에 더 쓸모 있는 신호를 준 것으로 보인다.
- 다음 단계 후보: 탐색 정책의 수를 다시 정책망이 흉내내도록 학습(전문가 반복, AlphaZero 방식)하면
  탐색 없이도 빠르게 강한 정책을 얻을 수 있다.

## afterstate TD 학습 (현재 최고, 2026-12-01)

논문(송승규 외, 2024)과 NHN FORWARD 2022 발표가 쓴 방식이다. 말을 옮긴 직후 상태(afterstate)는 운이 끼지 않으므로
그 상태의 승률만 배우면 수끼리 바로 비교할 수 있다. 정책망 없이 가치망 하나만 TD(λ) 셀프플레이로 학습한다.

```bash
python -m selfplay.train_td --run runs/td1 --games 1000000          # 4코어 약 70분
python -m selfplay.evaluate --run runs/td1 --games 2000 --gens \
    --extra td0=after0:runs/td1/value.npz td2=after2:runs/td1/value.npz
```
```python
from selfplay.afterstate import AfterstatePolicy
agent = AfterstatePolicy("runs/td1/value.npz", budget=2)   # budget 0(빠름) / 1 / 2(가장 강함)
```

**평가는 이제 기본이 짝지은 평가다** (`play_match(paired=True)`). 플레이어별로 윷 결과 열을 따로 정해 두고
같은 윷 결과로 선후공만 바꿔 2판씩 둔다. 같은 정책끼리는 정확히 50% 가 나오고 운의 영향이 상쇄된다.

리그 결과 (`runs/td1/league.md`, 짝지은 평가 쌍마다 2000판):

| 플레이어 | Elo | vs greedy | 속도 (1코어) |
|---|---|---|---|
| TD + 탐색 budget=2 | 1575 | **70.9%** [69.1, 72.6] | 0.15초/판 |
| TD + 탐색 budget=1 | 1550 | 65.8% | 0.02초/판 |
| TD, 탐색 없음 | 1537 | 63.6% | 0.01초/판 |
| sp2 (PPO) + 탐색 budget=2 | 1465 | 59.8% | 0.75초/판 |
| greedy | 1420 | - | |
| sp2 (PPO), 탐색 없음 | 1415 | 51.0% | |

- TD 는 2만 판 만에 PPO 가 수백만 스텝 걸린 수준(greedy 상대 46~50%)에 도달했고, 10만 판에 61%, 100만 판에 66% (탐색 없음).
- 학습 곡선은 `runs/td1/metrics.csv`. 50만 판 이후로는 상승이 완만하다.

