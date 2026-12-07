// 윷놀이 강화학습 보고서 PPT 생성: NODE_PATH=$(npm root -g) node deck.js [out.pptx]
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const OUT = process.argv[2] || "report.pptx";
const EXP = fs.existsSync("/home/user/exp/results.json")
  ? JSON.parse(fs.readFileSync("/home/user/exp/results.json", "utf8")) : null;

const THEME = {
  name: "Yut Danchung",
  headFontFace: "Malgun Gothic",
  bodyFontFace: "Malgun Gothic",
  colors: {
    dk1: "1B2433", lt1: "FFFFFF", dk2: "2B3A55", lt2: "EEF1F5",
    accent1: "B8352A", accent2: "2E7D6B", accent3: "D9A441", accent4: "3F6FA8",
    accent5: "8A94A6", accent6: "6B4C9A", hlink: "3F6FA8", folHlink: "6B4C9A",
  },
};
const HEX = THEME.colors;
const REPO = "https://github.com/eipie10/yut";

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "윷놀이 강화학습";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.9, w: 8.8, h: 0.9,
      fontSize: 40, bold: true, color: C.background1, fontFace: "+mj-lt", valign: "middle", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 1.8, w: 8.8, h: 0.6,
      fontSize: 18, color: "D9DEE7", valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.5, 0.5, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.65,
      fontSize: 26, bold: true, color: C.text1, fontFace: "+mj-lt", valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "윷놀이 강화학습", options: { x: 0.5, y: 5.25, w: 4, h: 0.25, fontSize: 9, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 9.1, y: 5.25, w: 0.4, h: 0.25, fontSize: 9, color: HEX.accent5, align: "right" },
});

const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 6, offset: 2, angle: 90 });
function card(s, x, y, w, h, fill, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || C.background2 },
    line: { type: "none" }, objectName: name || "card" });
}
function chip(s, x, y, label, color) { // 원형 번호 표시 (모티프: 윷가락 원)
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color }, line: { type: "none" }, objectName: "chip" });
  T(s, label, { x, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle" });
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
const AX = { catAxisLabelColor: "5A6475", valAxisLabelColor: "5A6475", catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 10, valAxisLabelFontSize: 10, dataLabelFontFace: "+mn-lt",
  dataLabelFontSize: 10, valGridLine: { color: "E3E7EE", size: 0.75 }, catGridLine: { style: "none" },
  titleFontFace: "+mn-lt", legendFontFace: "+mn-lt" };

// ================================================================ 1. 표지
pres.addSection({ title: "표지" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "표지" });
  s.addText("윷놀이 강화학습", { placeholder: "title" });
  s.addText("afterstate TD(λ) 셀프플레이와 기댓값 탐색으로 만든 윷놀이 AI", { placeholder: "body" });
  const head = { bold: true, color: HEX.dk1, fill: { color: HEX.accent3 }, fontSize: 13, align: "center", valign: "middle" };
  const cell = { color: HEX.lt1, fontSize: 13, align: "center", valign: "middle", fill: { color: "2B3A55" } };
  const rows = [[{ text: "학번", options: head }, { text: "이름", options: head }, { text: "GitHub", options: head }]];
  for (let i = 0; i < 3; i++) rows.push([{ text: "(학번)", options: cell }, { text: "(이름)", options: cell },
    { text: "(github.com/아이디)", options: cell }]);
  s.addTable(rows, { x: 0.6, y: 2.7, w: 6.2, colW: [1.6, 1.6, 3.0], rowH: 0.36, border: { type: "solid", color: HEX.dk1, pt: 1 },
    fontFace: "Malgun Gothic", objectName: "team-table" });
  T(s, "GitHub 저장소", { x: 0.6, y: 4.35, w: 3, h: 0.3, fontSize: 12, color: "AEB7C6" });
  T(s, [{ text: REPO, options: { hyperlink: { url: REPO }, color: HEX.accent3 } }], { x: 0.6, y: 4.62, w: 6, h: 0.35, fontSize: 16, bold: true });
  T(s, "강화학습 프로젝트 · 2026년 12월", { x: 6.4, y: 4.62, w: 3.0, h: 0.35, fontSize: 12, color: "AEB7C6", align: "right" });
  // 윷가락 모티프 4개
  for (let i = 0; i < 4; i++) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.35 + i * 0.5, y: 2.7, w: 0.3, h: 1.45, rectRadius: 0.15,
      fill: { color: i === 2 ? HEX.accent1 : "E8D9B5" }, line: { type: "none" }, objectName: "yut-stick" });
  }
  s.addNotes("첫 슬라이드: 팀원 학번, 이름, GitHub 아이디를 채워 주세요. 1인 팀이면 행을 하나만 남기면 됩니다.");
}

// ================================================================ 2. 요약
pres.addSection({ title: "요약" });
{
  const s = content("요약: 운을 분리해 배우면 셀프플레이가 빨라진다", "요약");
  const stats = [
    ["70.9%", "greedy 휴리스틱 상대 승률", "TD 가치망 + 2step 탐색 (짝지은 평가 2000판, 95% CI 69.1~72.6)", C.accent1],
    ["+19.9%p", "PPO 셀프플레이 대비", "같은 상대에게 PPO(sp2)는 51.0%에서 정체", C.accent2],
    ["19.4%", "2step이 1step과 다르게 둔 결정", "대부분 상대의 다음 던지기에 잡히는 자리를 피하는 수", C.accent4],
  ];
  stats.forEach(([big, lab, sub, col], i) => {
    const x = 0.5 + i * 3.08;
    card(s, x, 1.25, 2.84, 2.55);
    T(s, big, { x: x + 0.25, y: 1.45, w: 2.4, h: 0.95, fontSize: 38, bold: true, color: col, fontFace: "+mj-lt" });
    T(s, lab, { x: x + 0.25, y: 2.45, w: 2.4, h: 0.4, fontSize: 14, bold: true });
    T(s, sub, { x: x + 0.25, y: 2.9, w: 2.4, h: 0.8, fontSize: 11, color: "5A6475" });
  });
  T(s, "윷놀이를 강화학습 환경으로 직접 구현하고, 정책경사(PPO) 셀프플레이와 afterstate 가치 학습(TD(λ))을 비교했다. 말을 옮긴 직후의 상태는 운 없이 정해지므로 그 승률만 배우면 되고, 100만 판(4코어 70분) 학습으로 greedy를 크게 앞섰다.",
    { x: 0.5, y: 4.05, w: 9.0, h: 0.95, fontSize: 14 });
}

// ================================================================ 3. 주제 및 목표
pres.addSection({ title: "문제 정의" });
{
  const s = content("주제 및 목표", "문제 정의");
  card(s, 0.5, 1.2, 4.3, 3.8, C.background2);
  T(s, "왜 윷놀이인가", { x: 0.75, y: 1.4, w: 3.9, h: 0.4, fontSize: 18, bold: true, color: C.accent1 });
  T(s, [
    { text: "운(윷 던지기)과 결정(어느 말을 어디로)이 번갈아 나오는 확률 게임", options: { bullet: true, breakLine: true } },
    { text: "지름길 선택, 잡기, 업기, 추가 던지기 때문에 수 선택이 단순하지 않음", options: { bullet: true, breakLine: true } },
    { text: "공개된 표준 환경이 없어 규칙 엔진과 Gym 환경을 직접 설계", options: { bullet: true, breakLine: true } },
    { text: "운의 비중이 커서 승패 보상만으로는 학습 신호가 약함", options: { bullet: true } },
  ], { x: 0.75, y: 1.9, w: 3.9, h: 2.9, fontSize: 14, paraSpaceAfter: 8 });
  const goals = [
    ["환경 구현", "한국식 규칙(빽도, 지름길 선택, 윷·모 추가 던지기)을 gymnasium 환경으로 구현하고 테스트로 검증"],
    ["강한 에이전트", "규칙 기반 greedy 휴리스틱을 짝지은 평가에서 통계적으로 유의하게 이기기"],
    ["방법 비교와 분석", "PPO vs afterstate TD, 탐색 깊이(1step·2step), 시드·λ에 따른 성능 차이와 원인 분석"],
  ];
  goals.forEach(([h, d], i) => {
    const y = 1.25 + i * 1.27;
    chip(s, 5.15, y + 0.05, String(i + 1), [C.accent1, C.accent2, C.accent4][i]);
    T(s, h, { x: 5.75, y, w: 3.75, h: 0.4, fontSize: 16, bold: true });
    T(s, d, { x: 5.75, y: y + 0.42, w: 3.75, h: 0.75, fontSize: 12, color: "5A6475" });
  });
}

// ================================================================ 4. 환경
{
  const s = content("환경: 윷놀이 규칙 엔진과 Gym 환경 직접 구현", "문제 정의");
  T(s, [
    { text: "1:1, 말 4개. 4개를 먼저 모두 내보내면 승리", options: { bullet: true, breakLine: true } },
    { text: "윷·모 또는 잡기 → 한 번 더 던짐 (윷·모로 잡으면 한 번만)", options: { bullet: true, breakLine: true } },
    { text: "윷·모 뒤에는 다시 던지기 전에 먼저 옮길 수도 있음", options: { bullet: true, breakLine: true } },
    { text: "모퉁이(5, 10)와 방(22)에서 지름길 여부를 행동으로 선택", options: { bullet: true, breakLine: true } },
    { text: "빽도 있음, 낙 확률은 설정값 (실험은 0)", options: { bullet: true, breakLine: true } },
    { text: "규칙 엔진 YutGame은 Gym과 분리 → 셀프플레이·탐색에서 재사용", options: { bullet: true, breakLine: true } },
    { text: "pytest 59개로 이동·지름길·빽도·잡기·업기·종료 검증", options: { bullet: true } },
  ], { x: 0.5, y: 1.2, w: 4.6, h: 3.8, fontSize: 13, paraSpaceAfter: 6 });
  s.addChart(pres.charts.BAR, [{ name: "확률", labels: ["빽도", "도", "개", "걸", "윷", "모"], values: [3.8, 11.5, 34.6, 34.6, 13.0, 2.6] }], {
    x: 5.4, y: 1.15, w: 4.1, h: 3.4, barDir: "col", chartColors: [HEX.accent2], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0\"%\"", dataLabelColor: "1B2433", valAxisHidden: true, valAxisMaxVal: 42, showLegend: false,
    showTitle: true, title: "윷 결과 확률 (가락 하나가 배로 나올 확률 0.6)", titleFontSize: 11, titleColor: "1B2433", ...AX,
    objectName: "throw-prob-chart" });
  T(s, "각 가락이 독립적으로 배(0.6)·등(0.4) → 이항분포, 빽도는 도의 1/4", { x: 5.4, y: 4.6, w: 4.1, h: 0.4, fontSize: 10, color: "5A6475" });
}

// ================================================================ 5. MDP
{
  const s = content("State · Action · Reward 설계", "문제 정의");
  const cols = [
    ["State", "Box(166), 둘 차례인 플레이어 시점", [
      "내 말 4개 위치 one-hot (4×31)", "내 말 진입 방향 (4)", "칸별 상대 말 수 (31)", "남은 윷 결과 개수 (6)", "남은 던질 권리 (1)"], C.accent4],
    ["Action", "Discrete(49) + 합법 수 마스크", [
      "(윷 결과×4 + 말)×2 + 지름길 = 48개", "48번: 먼저 던지기", "업힌 말·대기 말 중복 행동은 마스크에서 제거", "MaskablePPO 호환 action_masks()"], C.accent2],
    ["Reward", "희소 보상", [
      "승 +1 / 패 −1 / 그 외 0", "진행도·잡기 shaping은 옵션 (기본 0)", "shaping은 이상한 전략을 부를 수 있어 쓰지 않음", "1000턴 초과 시 truncated"], C.accent1],
  ];
  cols.forEach(([h, sub, items, col], i) => {
    const x = 0.5 + i * 3.08;
    card(s, x, 1.2, 2.84, 3.5);
    chip(s, x + 0.22, 1.38, ["S", "A", "R"][i], col);
    T(s, h, { x: x + 0.75, y: 1.38, w: 1.9, h: 0.42, fontSize: 18, bold: true, valign: "middle" });
    T(s, sub, { x: x + 0.22, y: 1.92, w: 2.45, h: 0.5, fontSize: 11, bold: true, color: col });
    T(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })),
      { x: x + 0.22, y: 2.45, w: 2.45, h: 2.15, fontSize: 11, paraSpaceAfter: 4 });
  });
  T(s, "한 step = 에이전트의 결정 하나. 상대 턴은 환경 안에서 진행되므로 학습자 입장에서는 \"확률적 상대 + 윷\"으로 이뤄진 단일 에이전트 MDP.",
    { x: 0.5, y: 4.8, w: 9.0, h: 0.4, fontSize: 11, color: "5A6475" });
}

// ================================================================ 6. PPO
pres.addSection({ title: "방법" });
function flow(s, steps, y, colors) {
  const n = steps.length, w = (9.0 - (n - 1) * 0.35) / n;
  steps.forEach((t, i) => {
    const x = 0.5 + i * (w + 0.35);
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.95, rectRadius: 0.08, fill: { color: colors[i] }, line: { type: "none" }, objectName: "flow-box" });
    T(s, t, { x: x + 0.1, y, w: w - 0.2, h: 0.95, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
    if (i < n - 1) s.addShape(pres.shapes.CHEVRON, { x: x + w + 0.08, y: y + 0.35, w: 0.2, h: 0.25,
      fill: { color: HEX.accent5 }, line: { type: "none" }, flipH: false, objectName: "arrow" });
  });
}
{
  const s = content("방법 A: PPO 셀프플레이 (비교 기준)", "방법");
  flow(s, ["상대 뽑기\n최신 35% / 기준 10~20%\n과거 PFSP", "대국\n(MaskablePPO, 4 env)", "PPO 업데이트\n승패 ±1 보상", "5만 스텝마다\n체크포인트를 풀에 추가"],
    1.2, [HEX.dk2, HEX.accent4, HEX.accent2, HEX.accent5]);
  const hd = { bold: true, fill: { color: HEX.lt2 }, fontSize: 11 };
  const r = (a) => a.map((t) => ({ text: t, options: { fontSize: 11 } }));
  s.addTable([
    [{ text: "", options: hd }, { text: "sp1", options: hd }, { text: "sp2", options: hd }],
    r(["초기화", "무작위", "greedy 행동 복제(2만 판)"]),
    r(["학습률 / 엔트로피", "3e-4 / 0.01", "1e-4 / 0.003"]),
    r(["gamma / 망", "0.995 / MLP 256-256", "0.995 / MLP 256-256"]),
    r(["학습량", "530만 스텝", "470만 스텝"]),
  ], { x: 0.5, y: 2.5, w: 5.2, colW: [1.6, 1.6, 2.0], rowH: 0.34, border: { type: "solid", color: "D5DAE3", pt: 0.75 },
    color: HEX.dk1, fontFace: "Malgun Gothic", objectName: "ppo-hparams" });
  card(s, 6.0, 2.5, 3.5, 2.4);
  T(s, "PFSP 상대 선택", { x: 6.2, y: 2.62, w: 3.1, h: 0.35, fontSize: 14, bold: true, color: C.accent1 });
  T(s, "과거 체크포인트를 가중치 (1 − 승률)²로 뽑아, 내가 잘 못 이기는 상대와 더 자주 둔다. 가위바위보식 순환과 과거 전략 망각을 막기 위함.",
    { x: 6.2, y: 3.02, w: 3.1, h: 1.75, fontSize: 12 });
}

// ================================================================ 7. TD
{
  const s = content("방법 B: afterstate 가치망 TD(λ) 셀프플레이", "방법");
  flow(s, ["윷 던지기\n(운)", "후보 수마다\n옮긴 직후 상태 s′", "V(s′)가 가장 큰\n수를 선택", "판이 끝나면\nλ-return으로 V 회귀"],
    1.2, [HEX.accent5, HEX.accent4, HEX.accent2, HEX.accent1]);
  T(s, [
    { text: "핵심 아이디어", options: { bold: true, color: HEX.accent1, breakLine: true } },
    { text: "말을 옮긴 직후 상태(afterstate)는 운 없이 정해진다. 그 상태의 승률 V 하나만 배우면 수끼리 바로 비교할 수 있어, 정책망 없이도 둘 수 있다 (TD-Gammon과 같은 발상).", options: {} },
  ], { x: 0.5, y: 2.45, w: 4.4, h: 1.5, fontSize: 12 });
  T(s, [
    { text: "목표값", options: { bold: true, color: HEX.accent1, breakLine: true } },
    { text: "G_t = (1−λ)·V(s′_{t+1}) + λ·G_{t+1},  마지막은 승패 z = ±1", options: { breakLine: true } },
    { text: "epoch마다 현재 V로 4000판 셀프플레이 → (s′, G) 회귀", options: {} },
  ], { x: 0.5, y: 3.95, w: 4.4, h: 1.1, fontSize: 12 });
  const hd = { bold: true, fill: { color: HEX.lt2 }, fontSize: 11 };
  const r = (a) => a.map((t) => ({ text: t, options: { fontSize: 11 } }));
  s.addTable([
    [{ text: "하이퍼파라미터", options: hd }, { text: "값", options: hd }],
    r(["가치망", "MLP 166-256-256-1, tanh 출력"]), r(["λ", "0.7"]), r(["탐험 ε", "0.02 (나머지는 윷의 운)"]),
    r(["최적화", "Adam lr 1e-3, batch 512"]), r(["학습량", "100만 판 (250 epoch)"]), r(["시간", "4코어 CPU 약 70분"]),
  ], { x: 5.2, y: 2.45, w: 4.3, colW: [1.5, 2.8], rowH: 0.36, border: { type: "solid", color: "D5DAE3", pt: 0.75 },
    color: HEX.dk1, fontFace: "Malgun Gothic", objectName: "td-hparams" });
}

// ================================================================ 8. 탐색
{
  const s = content("기댓값 탐색: 1step과 2step", "방법");
  const cols = [
    ["0step (탐색 없음)", C.accent5, ["지금 둘 수 있는 수의 afterstate를 V로 바로 비교", "가장 빠름: 약 0.01초/판"]],
    ["1step (budget=1)", C.accent4, ["이번 턴에 남은 윷 결과를 모든 순서로 조합", "윷·모 추가 던지기는 확률로 평균", "턴이 끝난 상태를 V로 평가 · 약 0.02초/판"]],
    ["2step (budget=2)", C.accent1, ["1step + 상대의 첫 던지기 6가지 결과별로", "상대가 V 기준 최선으로 응수했을 때의 값을 확률로 평균", "\"상대가 걸을 던지면 잡힌다\"를 직접 계산 · 약 0.15초/판"]],
  ];
  cols.forEach(([h, col, items], i) => {
    const x = 0.5 + i * 3.08;
    card(s, x, 1.2, 2.84, 3.1);
    chip(s, x + 0.22, 1.38, String(i), col);
    T(s, h, { x: x + 0.75, y: 1.38, w: 2.0, h: 0.42, fontSize: 14, bold: true, valign: "middle" });
    T(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })),
      { x: x + 0.22, y: 2.0, w: 2.45, h: 2.2, fontSize: 12, paraSpaceAfter: 6 });
  });
  T(s, "내 수 = 최댓값, 윷 던지기 = 확률 가중 기댓값(expectimax). 같은 가치망 V를 쓰고 탐색 깊이만 다르다. PPO 정책망·가치망 위에도 같은 탐색을 붙여 비교했다.",
    { x: 0.5, y: 4.45, w: 9.0, h: 0.6, fontSize: 12, color: "5A6475" });
}

// ================================================================ 9. 실험 셋업
pres.addSection({ title: "실험" });
{
  const s = content("실험 셋업", "실험");
  const blocks = [
    ["실험 환경", ["Python 3.13, numpy, PyTorch (TD 학습), sb3-contrib (PPO)", "4코어 CPU, GPU 없음", "규칙: 낙 확률 0, 빽도 있음, 지름길 선택"]],
    ["비교 상대", ["random: 합법 수 중 무작위", "greedy: 잡기 > 나기 > 업기 > 가장 많이 전진, 던질 수 있으면 먼저 던짐", "greedy는 random에게 92% 승리하는 강한 기준선"]],
    ["평가 지표", ["짝지은 평가: 같은 윷 결과 열로 선후공만 바꿔 2판씩 → 운 상쇄", "승률 95% 신뢰구간, Bradley-Terry Elo (random = 1000)", "학습 중 고른 체크포인트는 새 시드로 재평가 (선택 편향 제거)"]],
  ];
  blocks.forEach(([h, items], i) => {
    const y = 1.15 + i * 1.33;
    chip(s, 0.5, y + 0.02, String(i + 1), [C.accent4, C.accent2, C.accent1][i]);
    T(s, h, { x: 1.1, y, w: 2.0, h: 0.45, fontSize: 16, bold: true, valign: "middle" });
    T(s, items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < items.length - 1 } })),
      { x: 3.1, y, w: 6.4, h: 1.2, fontSize: 12, paraSpaceAfter: 3 });
  });
}

// ================================================================ 10. 결과: 승률 비교
{
  const s = content("결과 1: greedy 상대 승률 비교", "실험");
  const labels = ["random", "PPO sp1", "PPO sp2", "PPO sp2 + 2step", "TD 0step", "TD 1step", "TD 2step"];
  const vals = [7.8, 40.6, 51.0, 59.8, 63.6, 65.8, 70.9];
  s.addChart(pres.charts.BAR, [{ name: "vs greedy 승률", labels, values: vals }], {
    x: 0.4, y: 1.1, w: 5.9, h: 4.0, barDir: "bar", chartColors: [HEX.accent5, HEX.accent5, HEX.accent5, HEX.accent4, HEX.accent2, HEX.accent2, HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0\"%\"", dataLabelColor: "1B2433",
    valAxisMinVal: 0, valAxisMaxVal: 80, valAxisHidden: true, showLegend: false,
    showTitle: true, title: "짝지은 평가 2000판, 50% = greedy와 동등", titleFontSize: 11, titleColor: "1B2433", ...AX, objectName: "winrate-chart" });
  card(s, 6.55, 1.15, 2.95, 3.9);
  T(s, [
    { text: "95% 신뢰구간", options: { bold: true, color: HEX.accent1, breakLine: true } },
    { text: "TD 2step  69.1 ~ 72.6", options: { breakLine: true } },
    { text: "TD 1step  64.1 ~ 67.6", options: { breakLine: true } },
    { text: "TD 0step  61.8 ~ 65.5", options: { breakLine: true } },
    { text: "PPO+2step  57.9 ~ 61.7", options: { breakLine: true } },
    { text: "PPO sp2  49.2 ~ 52.8", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "탐색 없는 TD도 PPO+탐색보다 강하고, 탐색을 깊게 할수록 구간이 겹치지 않게 오른다.", options: { color: "5A6475" } },
  ], { x: 6.75, y: 1.35, w: 2.6, h: 3.6, fontSize: 11, paraSpaceAfter: 2 });
}

// ================================================================ 11. 학습 곡선
{
  const s = content("결과 2: 학습 곡선 (greedy 상대 승률, 탐색 없음)", "실험");
  s.addChart(pres.charts.LINE, [{ name: "TD(λ=0.7)", labels: ["10", "20", "30", "40", "50", "60", "70", "80", "90", "100"],
    values: [61.2, 63.2, 63.2, 63.4, 64.6, 65.9, 64.6, 66.6, 66.4, 65.9] }], {
    x: 0.4, y: 1.1, w: 4.5, h: 3.4, chartColors: [HEX.accent1], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6,
    valAxisMinVal: 20, valAxisMaxVal: 70, showLegend: false, showTitle: true, title: "afterstate TD (x: 만 판)",
    titleFontSize: 11, titleColor: "1B2433", ...AX, objectName: "td-curve" });
  s.addChart(pres.charts.LINE, [
    { name: "PPO sp1", labels: ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0", "4.5"], values: [26.8, 32.8, 36.0, 37.2, 38.3, 38.5, 38.3, 40.3, 39.6] },
    { name: "PPO sp2", labels: ["0.5", "1.0", "1.5", "2.0", "2.5", "3.0", "3.5", "4.0", "4.5"], values: [50.1, 49.2, 51.6, 50.0, 50.9, 50.5, 51.0, 50.1, 50.1] },
  ], { x: 5.1, y: 1.1, w: 4.5, h: 3.4, chartColors: [HEX.accent5, HEX.accent4], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 6,
    valAxisMinVal: 20, valAxisMaxVal: 70, showLegend: true, legendPos: "b", legendFontSize: 10, showTitle: true,
    title: "PPO 셀프플레이 (x: 백만 스텝)", titleFontSize: 11, titleColor: "1B2433", ...AX, objectName: "ppo-curve" });
  T(s, "TD는 2만 판(약 1분) 만에 PPO가 수백만 스텝 걸려 도달한 수준(약 50%)을 넘었다. PPO는 무작위 초기화(sp1) 40%, 사전학습(sp2) 51% 근처에서 정체했다. 학습 중 평가는 2000~4000판이라 ±1.5%p 정도 흔들린다.",
    { x: 0.5, y: 4.6, w: 9.0, h: 0.6, fontSize: 11, color: "5A6475" });
}

// ================================================================ 12. 시드·λ
{
  const s = content("결과 3: 시드 반복(20만 판)과 λ 비교(10만 판)", "실험");
  if (EXP) {
    const seeds = EXP.seeds, lams = EXP.lams;
    s.addChart(pres.charts.BAR, [{ name: "시드별", labels: seeds.map((r) => "seed " + r.seed), values: seeds.map((r) => r.p) }], {
      x: 0.4, y: 1.1, w: 4.5, h: 3.1, barDir: "col", chartColors: [HEX.accent2], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0\"%\"", dataLabelColor: "1B2433", valAxisMinVal: 50, valAxisMaxVal: 70, showLegend: false,
      showTitle: true, title: `λ=0.7, 시드 ${seeds.length}개: 평균 ${EXP.seed_mean.toFixed(1)}% (95% CI ${EXP.seed_lo.toFixed(1)}~${EXP.seed_hi.toFixed(1)})`,
      titleFontSize: 11, titleColor: "1B2433", ...AX, objectName: "seed-chart" });
    s.addChart(pres.charts.BAR, [{ name: "λ별", labels: lams.map((r) => "λ=" + r.lam), values: lams.map((r) => r.p) }], {
      x: 5.1, y: 1.1, w: 4.5, h: 3.1, barDir: "col", chartColors: [HEX.accent4], showValue: true, dataLabelPosition: "outEnd",
      dataLabelFormatCode: "0.0\"%\"", dataLabelColor: "1B2433", valAxisMinVal: 50, valAxisMaxVal: 70, showLegend: false,
      showTitle: true, title: "λ 비교 (seed 0, 10만 판 학습)", titleFontSize: 11, titleColor: "1B2433", ...AX, objectName: "lambda-chart" });
    T(s, EXP.note, { x: 0.5, y: 4.35, w: 9.0, h: 0.8, fontSize: 12 });
  } else {
    card(s, 0.5, 1.2, 9.0, 3.6);
    T(s, "추가 실험 진행 중: 시드 1·2·3 (λ=0.7) 과 λ=0.0 / 0.9 를 각 20만 판 학습한 뒤, 같은 평가로 승률과 시드 간 95% 신뢰구간을 이 슬라이드에 넣을 예정",
      { x: 0.8, y: 2.3, w: 8.4, h: 1.2, fontSize: 16, color: "5A6475", align: "center", valign: "middle" });
  }
}

// ================================================================ 13. 리그 승률표
{
  const s = content("결과 4: 리그 총당전 승률표", "실험");
  const names = ["TD 2step", "TD 1step", "TD 0step", "PPO+탐색", "greedy", "PPO sp2", "random"];
  const M = [[null, 53, 56, 67, 71, 70, 97], [47, null, 51, 64, 66, 68, 96], [44, 49, null, 62, 64, 68, 95],
    [33, 36, 38, null, 60, 58, 94], [29, 34, 36, 40, null, 49, 92], [30, 32, 32, 42, 51, null, 91], [3, 4, 5, 6, 8, 9, null]];
  const elo = [1575, 1550, 1537, 1465, 1420, 1415, 1000];
  const shade = (v) => v == null ? "F4F5F7" : v >= 65 ? "F2C9C4" : v >= 55 ? "F8E3E0" : v > 45 ? "FFFFFF" : v > 35 ? "DCE6F2" : "C3D4EA";
  const hd = { bold: true, fill: { color: HEX.lt2 }, fontSize: 10, align: "center", valign: "middle" };
  const rows = [[{ text: "행이 열을 이긴 비율", options: { ...hd, align: "left" } }, ...names.map((n) => ({ text: n, options: hd })), { text: "Elo", options: hd }]];
  M.forEach((r, i) => rows.push([{ text: names[i], options: { bold: true, fontSize: 10, fill: { color: HEX.lt2 } } },
    ...r.map((v) => ({ text: v == null ? "-" : v + "%", options: { fontSize: 10, align: "center", fill: { color: shade(v) } } })),
    { text: String(elo[i]), options: { fontSize: 10, align: "center", bold: true } }]));
  s.addTable(rows, { x: 0.5, y: 1.15, w: 9.0, colW: [1.6, 0.93, 0.93, 0.93, 0.93, 0.93, 0.93, 0.93, 0.89], rowH: 0.36,
    border: { type: "solid", color: "D5DAE3", pt: 0.75 }, color: HEX.dk1, fontFace: "Malgun Gothic", valign: "middle", objectName: "league-table" });
  T(s, "쌍마다 짝지은 평가 2000판. 순위가 모든 상대에게 일관되게 유지돼 가위바위보식 순환이 없다. Elo 100점 차이 ≈ 승률 64%.",
    { x: 0.5, y: 4.3, w: 9.0, h: 0.6, fontSize: 12, color: "5A6475" });
}

// ================================================================ 14. 분석: 1step vs 2step
pres.addSection({ title: "분석" });
{
  const s = content("분석 1: 2step은 무엇을 다르게 두는가", "분석");
  const st = [["19.4%", "1step과 수가 갈린 결정\n(65,162개 중)"], ["81%", "갈린 수 중 남은 윷이 하나뿐\n(1step은 사실상 V만 봄)"], ["22 : 7", "대표 국면 롤아웃에서\n2step 우세 : 1step 우세"], ["53%", "2step 대 1step\n맞대결 승률"]];
  st.forEach(([b, l], i) => {
    const x = 0.5 + i * 2.3;
    card(s, x, 1.15, 2.1, 1.6);
    T(s, b, { x: x + 0.15, y: 1.25, w: 1.8, h: 0.7, fontSize: 30, bold: true, color: i === 2 ? C.accent1 : C.text2, fontFace: "+mj-lt" });
    T(s, l, { x: x + 0.15, y: 1.95, w: 1.85, h: 0.75, fontSize: 10, color: "5A6475" });
  });
  T(s, [
    { text: "상대의 한 방을 피한다: ", options: { bold: true } },
    { text: "1step은 내 턴 직후 국면만 보고, 2step은 상대가 걸·개를 던졌을 때 잡히는지까지 평균 낸다. 예) 1step은 업힌 세 말을 참먹이 앞에 모았지만, 남은 말이 상대 걸 거리에 남아 잡히면 승률이 47%로 떨어짐 → 2step은 그 말을 먼저 냄 (롤아웃 83.0% vs 65.7%).", options: { breakLine: true } },
    { text: "무조건 조심하지 않는다: ", options: { bold: true } },
    { text: "잡힐 확률은 2step 18.0%, 1step 17.5%로 비슷. 잃으면 큰 말은 지키고, 막 나온 새 말은 내놓는다.", options: { breakLine: true } },
    { text: "2step이 틀린 경우: ", options: { bold: true } },
    { text: "가치망이 같은 국면을 내 시점과 상대 시점에서 일관되지 않게 평가할 때. 탐색보다 가치망 개선이 먼저.", options: {} },
  ], { x: 0.5, y: 2.95, w: 9.0, h: 2.2, fontSize: 12, paraSpaceAfter: 6 });
}

// ================================================================ 15. 분석: PPO vs TD
{
  const s = content("분석 2: PPO는 왜 정체했고 TD는 왜 빨랐나", "분석");
  card(s, 0.5, 1.2, 4.35, 3.85);
  T(s, "PPO 셀프플레이", { x: 0.75, y: 1.35, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  T(s, [
    { text: "sp1은 손해가 없는데도 먼저 던지기를 절반만 선택하고, 잡을 수 있는 상황의 62%에서만 잡았다", options: { bullet: true, breakLine: true } },
    { text: "판당 결정 약 28개, 승패 ±1 하나 → 윷의 운이 신호를 덮음", options: { bullet: true, breakLine: true } },
    { text: "greedy 흉내 사전학습(sp2)으로 기본기는 얻었지만 51% 근처에서 정체", options: { bullet: true, breakLine: true } },
    { text: "PPO 가치망에 2step 탐색을 붙이면 59.8%까지 상승 → 가치 추정 자체는 쓸모 있음", options: { bullet: true } },
  ], { x: 0.75, y: 1.85, w: 3.9, h: 3.1, fontSize: 12, paraSpaceAfter: 6 });
  card(s, 5.15, 1.2, 4.35, 3.85);
  T(s, "afterstate TD", { x: 5.4, y: 1.35, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
  T(s, [
    { text: "운(던지기)과 결정(옮기기)을 분리: 비교할 대상이 운 없는 afterstate라 분산이 작음", options: { bullet: true, breakLine: true } },
    { text: "λ-return 부트스트랩으로 수마다 학습 신호가 생김 (판 끝까지 기다리지 않음)", options: { bullet: true, breakLine: true } },
    { text: "정책망이 없어 행동 공간 49개의 탐색 문제가 사라지고, 합법 수만 비교", options: { bullet: true, breakLine: true } },
    { text: "같은 V 위에 기댓값 탐색을 자연스럽게 얹을 수 있음", options: { bullet: true } },
  ], { x: 5.4, y: 1.85, w: 3.9, h: 3.1, fontSize: 12, paraSpaceAfter: 6 });
}

// ================================================================ 16. 결론
pres.addSection({ title: "결론" });
{
  const s = content("토의 및 결론", "결론");
  T(s, "결론", { x: 0.5, y: 1.15, w: 4.3, h: 0.4, fontSize: 16, bold: true, color: C.accent1 });
  T(s, [
    { text: "윷놀이 환경을 직접 구현하고 테스트로 규칙을 검증했다", options: { bullet: true, breakLine: true } },
    { text: "afterstate TD(λ) 셀프플레이가 PPO보다 훨씬 적은 계산으로 강해졌다 (탐색 없이 63.6% vs 51.0%)", options: { bullet: true, breakLine: true } },
    { text: "2step 기댓값 탐색을 붙여 greedy 상대 70.9%, 리그 Elo 1위", options: { bullet: true, breakLine: true } },
    { text: "시드 3개에서 표준편차 0.6%p로 결과가 재현됐다", options: { bullet: true, breakLine: true } },
    { text: "운이 큰 게임에서는 운과 결정을 분리하는 가치 학습이 핵심이었다", options: { bullet: true } },
  ], { x: 0.5, y: 1.6, w: 4.3, h: 3.4, fontSize: 13, paraSpaceAfter: 8 });
  card(s, 5.15, 1.15, 4.35, 3.9);
  T(s, "보완 및 개선사항", { x: 5.4, y: 1.3, w: 3.9, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  T(s, [
    { text: "상대 시점 afterstate를 함께 학습해 가치망의 시점 일관성 개선", options: { bullet: true, breakLine: true } },
    { text: "2step 탐색 결과를 가치망에 증류해 탐색 없이도 강하게 (현재 2step은 1step보다 약 7배 느림)", options: { bullet: true, breakLine: true } },
    { text: "낙 확률이 있는 규칙, 다인(3~4인)·팀전으로 확장", options: { bullet: true, breakLine: true } },
    { text: "사람과의 대국으로 실제 체감 강도 평가", options: { bullet: true } },
  ], { x: 5.4, y: 1.8, w: 3.9, h: 3.1, fontSize: 12, paraSpaceAfter: 8 });
}

// ================================================================ 17. 역할
{
  const s = content("팀원 역할 및 기여도", "결론");
  const hd = { bold: true, fill: { color: HEX.dk2 }, color: HEX.lt1, fontSize: 12, valign: "middle" };
  const c = (t) => ({ text: t, options: { fontSize: 12, color: "8A94A6", valign: "middle" } });
  const rows = [[{ text: "이름", options: hd }, { text: "역할", options: hd }, { text: "주요 기여 내용", options: hd }, { text: "기여도", options: { ...hd, align: "center" } }]];
  for (let i = 0; i < 3; i++) rows.push([c("(이름)"), c("(예: 환경 구현)"), c("(예: 규칙 엔진, Gym 환경, 테스트)"), { text: "(%)", options: { fontSize: 12, color: "8A94A6", align: "center", valign: "middle" } }]);
  s.addTable(rows, { x: 0.5, y: 1.2, w: 9.0, colW: [1.6, 2.0, 4.2, 1.2], rowH: 0.55, border: { type: "solid", color: "D5DAE3", pt: 0.75 },
    fontFace: "Malgun Gothic", objectName: "roles-table" });
  T(s, "참고: 작업 단위 예시 - 규칙 엔진·Gym 환경·테스트 / PPO 셀프플레이·사전학습 / afterstate TD 학습·기댓값 탐색 / 평가(짝지은 평가, Elo)·분석 / 보고서·README",
    { x: 0.5, y: 3.65, w: 9.0, h: 0.6, fontSize: 11, color: "5A6475" });
  s.addNotes("2인 이상 팀이면 필수 슬라이드입니다. 1인 팀이면 이 슬라이드는 지워도 됩니다.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
