import pickle, json, collections, sys
import numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 사용법: python analysis/gen_report.py scenes.pkl disagree.pkl [out.html]
from yut_env.rules import RESULT_NAMES, HOME, FINISHED
S = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else 'scenes.pkl', 'rb'))
D = pickle.load(open(sys.argv[2] if len(sys.argv) > 2 else 'disagree.pkl', 'rb'))
rows = D['rows']; N = len(rows); TOT = D['total']

TEXT = {
18: dict(title="참먹이 앞 말을 먼저 빼서, 상대 걸 한 방을 없앤다", tag="골인",
  sit="내 말은 참먹이 바로 앞(19)에 하나, 방에서 참먹이로 가는 길(26)에 세 개가 업혀 있다. 상대는 아랫변 16에 두 개가 업혀 있다. 남은 윷은 걸.",
  one="업힌 세 개를 28로 당겨 놓는 수를 골랐다. 턴이 끝난 직후의 국면만 보면 세 개가 참먹이 바로 앞에 모여 승률이 82.6%로 가장 높아 보인다.",
  two="그 수를 두면 19의 말이 상대 16 업힌 말의 정확히 걸 거리에 남는다. 상대가 걸(35%)을 던지면 잡히고 승률은 47%로 떨어진다. 그래서 19의 말을 걸로 골인시키는 쪽(기대 승률 82.4% 대 73.0%)을 골랐다.",
  verdict="롤아웃에서 2step 83.0%, 1step 65.7%. 이번 분석에서 차이가 가장 큰 국면이다."),
19: dict(title="방으로 들어가는 지름길이 상대 걸 자리였다", tag="골인",
  sit="내 말은 28에 세 개가 업혀 있고 뒷모(10)에 하나. 상대는 첫 모퉁이(5)에 두 개, 3에 하나. 남은 윷은 걸.",
  one="뒷모의 말을 지름길로 걸만큼 보내 방(22)에 세운다. 업힌 세 개는 어차피 곧 날 테니 뒤처진 말을 당기는 게 낫다고 본 것이다(80.1%).",
  two="방은 상대 모퉁이 말이 지름길로 걸을 던지면 닿는 자리다. 상대가 걸(35%)이면 승률이 22%까지 떨어진다. 2step은 28의 세 개를 걸로 한꺼번에 골인시켰다(기대 승률 74.5% 대 58.6%).",
  verdict="롤아웃에서 2step 70.6%, 1step 62.2%."),
1: dict(title="업힌 말을 밀기 전에, 상대 바로 앞의 말부터 피신", tag="말 고르기",
  sit="내 말은 4에 하나, 지름길 26에 두 개가 업혀 있다(하나는 이미 남). 상대는 2와 3에 하나씩, 그리고 19에 하나. 남은 윷은 걸.",
  one="업힌 두 개를 28로 보내 골인을 앞당기는 수가 승률 68.0%로 가장 높다고 봤다.",
  two="그러면 4의 말이 상대 2와 3의 말 바로 앞에 남아 다음 상대 던지기에 잡힐 확률이 59%다. 2step은 4의 말을 7로 피신시켰다(잡힐 확률 16%).",
  verdict="롤아웃에서 2step 69.9%, 1step 64.3%."),
26: dict(title="모퉁이 셋 업기보다, 새 말로 바로 뒤의 상대를 잡는다", tag="잡기",
  sit="내 말은 3에 두 개, 첫 모퉁이(5)에 하나, 대기 하나. 상대는 2에 하나만 나와 있다. 남은 윷은 개.",
  one="3의 두 개를 모퉁이로 보내 세 개를 업는다(63.9%). 모퉁이에서 지름길을 타는 큰 묶음이 되니 좋아 보인다.",
  two="그 묶음은 상대 2의 말에서 정확히 걸 거리다. 상대가 걸(35%)이면 세 개가 한꺼번에 잡혀 승률이 40%가 된다. 2step은 대기 말을 개로 내서 2의 상대 말을 잡고, 잡은 덕에 한 번 더 던진다.",
  verdict="롤아웃에서 2step 64.4%, 1step 59.7%. 2step만 잡는 국면 3개는 모두 2step이 4%p 넘게 이겼다."),
8: dict(title="새 말을 상대 세 말의 사정거리 안에 내려놓지 않는다", tag="새 말 내기",
  sit="내 말은 방(22)에 하나, 나머지 셋은 대기. 상대는 1, 2, 7에 하나씩, 대기 하나. 남은 윷은 걸.",
  one="새 말을 3에 낸다(50.3%). 판에 말이 늘어나는 걸 높게 친다.",
  two="3은 상대의 1(개), 2(도), 대기 말(걸) 모두가 닿는 자리라 잡힐 확률이 81%다. 2step은 방의 말을 꺾어 참먹이(0)로 보낸다.",
  verdict="롤아웃에서 2step 51.8%, 1step 48.2%."),
3: dict(title="잡혀도 싼 말을 내놓고, 비싼 말을 지킨다", tag="새 말 내기",
  sit="내 말은 2에 하나, 셋은 대기. 상대는 뒷모(10)에 두 개, 첫 모퉁이(5)에 하나. 남은 윷은 윷.",
  one="2의 말을 6으로 보낸다(33.8%). 판 위 말 하나를 멀리 보내는 쪽이 좋아 보인다.",
  two="6은 모퉁이의 상대 말이 도만 던져도 닿는다. 2step은 새 말을 4에 낸다. 잡힐 확률은 오히려 51%로 높지만, 잡히는 말이 2나 4의 말이라 잃는 거리가 짧다. 상대 결과별로 보면 도·걸이 나올 때 2step 쪽이 훨씬 낫다.",
  verdict="롤아웃에서 2step 33.3%, 1step 29.3%. '2step만 새 말' 유형에서 2step 쪽 잡힐 확률이 더 높은 이유가 이것이다."),
27: dict(title="막판 경주에서는 안전한 바깥길이 너무 느리다", tag="지름길",
  sit="나는 셋이 났고 마지막 말이 뒷모(10)에 있다. 상대는 둘이 났고 28과 첫 모퉁이(5)에 하나씩. 남은 윷은 걸.",
  one="바깥길로 13에 간다(58.5%). 어떤 상대 말도 닿지 않는 안전한 자리다.",
  two="13에서 참먹이까지는 아직 멀다. 상대가 개만 던져도 28의 말이 나고, 윷·모가 나오면 거의 진다. 2step은 상대 걸(35%)에 잡힐 위험을 안고 지름길로 방(22)에 들어갔다. 방에서는 네 칸이면 난다.",
  verdict="롤아웃에서 2step 53.9%, 1step 50.2%. 2step이 늘 더 조심스러운 건 아니다."),
16: dict(title="2step이 틀린 경우: 모퉁이 셋 업기를 버렸다", tag="업기",
  sit="내 말은 첫 모퉁이(5)에 두 개, 1과 17에 하나씩. 상대는 16에 두 개가 업혀 있고 하나가 났다. 남은 윷은 윷.",
  one="1의 말을 윷으로 모퉁이에 보내 세 개를 업는다(61.3%).",
  two="모퉁이 두 개를 지름길로 23까지 보냈다. 1step 수는 턴 직후 값이 61.3%인데, 상대가 개·걸(합 70%)로 평범하게 응수한 뒤의 값은 53~55%로 떨어진다. 잡히는 것도 아닌데 값이 크게 빠지는 걸 보면, 가치망이 같은 국면을 내 시점과 상대 시점에서 다르게 보는 탓으로 보인다.",
  verdict="롤아웃에서 1step 61.9%, 2step 53.6%. 1step이 맞았다."),
20: dict(title="2step이 틀린 경우: 서두를 필요 없는 골인", tag="골인",
  sit="내 말 셋이 참먹이(0)에 업혀 있고 하나는 대기. 상대는 24에 하나, 11에 셋. 남은 윷은 걸.",
  one="새 말을 3에 낸다(41.8%). 참먹이의 세 개는 다음 턴에 무엇이 나와도 나니 서두를 필요가 없다.",
  two="세 개를 걸로 골인시켰다. 두 수 모두 상대 결과별 값이 턴 직후 값보다 13~20%p씩 낮게 나오는데, 그 낙폭이 1step 수 쪽에서 더 커서 판단이 뒤집혔다.",
  verdict="롤아웃에서 1step 35.7%, 2step 30.3%. 1step이 맞았다."),
}
ORDER = [18, 19, 1, 26, 8, 3, 27]
MIST = [16, 20]

def P(x): return round((x + 1) / 2 * 100, 1)
def scene(i):
    s = S[i]; st = s['state']; me = st['cur']; op = 1 - me
    def mv(f, d):
        return dict(start=int(f['start']), path=[int(x) for x in f['path']], dest=int(f['dest']), desc=d,
                    res=RESULT_NAMES[f['result']], cap=bool(f['capture']), hit=round(f['hitp'] * 100))
    bd = []
    if s['bd2'] and s['bd1']:
        for a, b in zip(s['bd2']['rows'], s['bd1']['rows']):
            bd.append(dict(r=a['r'], p=round(a['p'] * 100), w2=round(a['win'] * 100, 1), w1=round(b['win'] * 100, 1), d2=a['desc'], d1=b['desc']))
    return dict(id=i, me=[int(x) for x in st['pos'][me]], op=[int(x) for x in st['pos'][op]],
                pend=[RESULT_NAMES[r] for r in st['pending']], m2=mv(s['f2'], s['d2']), m1=mv(s['f1'], s['d1']),
                q2=[P(s['q2'][0]), P(s['q2'][1])], q1=[P(s['q1'][0]), P(s['q1'][1])],
                roll=[round(s['roll2'] * 100, 1), round(s['roll1'] * 100, 1)], bd=bd, **TEXT[i])

# 유형 표
DESC = {
 ('말 고르기','다른 말 이동'): "같은 윷으로 서로 다른 말을 옮긴다",
 ('새 말 내기','2step만 새 말'): "2step은 새 말을 내고, 1step은 판 위 말을 민다",
 ('새 말 내기','1step만 새 말'): "1step은 새 말을 내고, 2step은 판 위 말을 민다",
 ('업기','2step만 업음'): "2step만 내 말 위에 업는다",
 ('골인','1step만 골인'): "1step만 말을 골인시킨다",
 ('업기','1step만 업음'): "1step만 내 말 위에 업는다",
 ('골인','2step만 골인'): "2step만 말을 골인시킨다",
 ('윷 결과 순서','같은 말, 다른 결과 먼저'): "윷 결과가 둘 이상 남았을 때 쓰는 순서",
 ('잡기','2step만 잡음'): "2step만 상대 말을 잡는다",
 ('지름길','2step 지름길'): "같은 말, 2step만 지름길로",
 ('잡기','1step만 잡음'): "1step만 상대 말을 잡는다",
 ('빽도','2step이 빽도 먼저'): "빽도를 어느 말에 쓸지",
 ('지름길','1step 지름길'): "같은 말, 1step만 지름길로",
 ('빽도','1step이 빽도 먼저'): "1step이 빽도를 먼저 쓴다",
}
cnt = collections.defaultdict(list)
for r in rows: cnt[(r['cat'], r['sub'])].append(r)
roll = collections.defaultdict(list)
for s in S: roll[(s['cat'], s['sub'])].append(round((s['roll2'] - s['roll1']) * 100, 1))
types = []
for k, rs in sorted(cnt.items(), key=lambda kv: -len(kv[1])):
    import numpy as np
    types.append(dict(cat=k[0], sub=k[1], desc=DESC[k], n=len(rs), pct=round(len(rs) / N * 100, 1),
        h2=round(float(np.mean([r['f2']['hitp'] for r in rs])) * 100, 1), h1=round(float(np.mean([r['f1']['hitp'] for r in rs])) * 100, 1),
        roll=roll.get(k, [])))
single = sum(len(r['state']['pending']) == 1 for r in rows)
diffs = [s['roll2'] - s['roll1'] for s in S]
summary = dict(total=TOT, dis=N, pct=round(N / TOT * 100, 1), single=round(single / N * 100), games=D['games'],
               w2=sum(d > 0.01 for d in diffs), w1=sum(d < -0.01 for d in diffs), tie=sum(abs(d) <= 0.01 for d in diffs), ns=len(S), h2all=round(float(np.mean([r['f2']['hitp'] for r in rows]))*100,1), h1all=round(float(np.mean([r['f1']['hitp'] for r in rows]))*100,1))
data = dict(summary=summary, types=types, scenes=[scene(i) for i in ORDER], mist=[scene(i) for i in MIST])
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'report_tpl.html')).read()
html = tpl.replace('/*DATA*/null', json.dumps(data, ensure_ascii=False))
for k, v in summary.items(): html = html.replace('{{' + k + '}}', f"{v:,}" if isinstance(v, int) else str(v))
open(sys.argv[3] if len(sys.argv) > 3 else 'report.html', 'w').write(html)
print(summary)
