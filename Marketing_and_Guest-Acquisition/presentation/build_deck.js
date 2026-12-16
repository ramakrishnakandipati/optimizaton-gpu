// Builds the end-to-end presentation from the measured result files.
// Usage (from the project root):
//   NODE_PATH=<node_modules with pptxgenjs> node presentation/build_deck.js [pptx skill dir, to apply the theme]
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const ROOT = path.dirname(HERE);
const load = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const E2E = load("outputs/deliverables/e2e_flow.json");
const S = load("presentation/model_study.json");
const OUT = path.join(HERE, "Hospitality_Marketing_End_to_End.pptx");

const THEME = {
  name: "HMO", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1E2430", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EFF4F5", accent1: "009484", accent2: "C2571A",
    accent3: "4A5BB5", accent4: "5F6B7A", accent5: "9F1239", accent6: "2E7D32", hlink: "00796B", folHlink: "4A5BB5" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Hospitality Marketing and Guest Acquisition: end-to-end flow";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- formatting
const f = (x, d = 0) => Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const usd = (x, d = 0) => `${x < 0 ? "−" : ""}$${f(Math.abs(x), d)}`;
const money = (x) => (Math.abs(x) >= 1e6 ? `${x < 0 ? "−" : ""}$${f(Math.abs(x) / 1e6, 2)}M`
  : `${x < 0 ? "−" : ""}$${f(Math.abs(x) / 1e3)}k`);
const pct = (x, d = 0) => `${f(100 * x, d)}%`;
const exp = (x) => Number(x).toExponential(1);

const flow = (key) => E2E.flows.find((x) => x.key === key);
const stage = (fk, sk) => flow(fk).stages.find((x) => x.key === sk);
const metric = (fk, sk, label) => stage(fk, sk).metrics.find((m) => m.label.startsWith(label)).value;
const mm = (name) => S.media_models.find((r) => r.model.startsWith(name));
const um = (name) => S.uplift_models.find((r) => r.model.startsWith(name));
const lp = (name) => S.loop_policies.find((r) => r.policy.startsWith(name));
const M_USED = mm("Adstock + Hill (used)"), M_HIST = mm("Historical"), M_TRUE = mm("True"), M_EVEN = mm("Even");
const U_X = um("X-learner"), U_S = um("S-learner"), U_T = um("T-learner"), U_TRUE = um("True"), U_NAIVE = um("Propensity");

// ---------------------------------------------------------------- layouts
const titlePh = (color, o) => ({ placeholder: { options: { name: "title", type: "title", x: 0.55, y: 0.25, w: 10.0,
  h: 0.75, fontSize: 28, bold: true, color, align: "left", valign: "middle", margin: 0, ...o }, text: "" } });
const bodyPh = (o) => ({ placeholder: { options: { name: "body", type: "body", align: "left", valign: "top",
  margin: 0, ...o }, text: "" } });
pres.defineSlideMaster({ title: "COVER", background: { color: HEX.dk2 }, objects: [
  titlePh(C.background1, { x: 0.9, y: 1.4, w: 11.5, h: 2.2, fontSize: 44, valign: "bottom" }),
  bodyPh({ x: 0.9, y: 3.95, w: 11.5, h: 1.7, fontSize: 20, color: C.background2 })] });
pres.defineSlideMaster({ title: "DIVIDER", background: { color: HEX.dk2 }, objects: [
  titlePh(C.background1, { x: 0.9, y: 2.2, w: 11.5, h: 1.5, fontSize: 40, valign: "bottom" }),
  bodyPh({ x: 0.9, y: 3.95, w: 11.5, h: 1.5, fontSize: 18, color: C.background2 })] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" }, objects: [titlePh(C.text2, {}),
  { text: { text: "Hospitality Marketing & Guest Acquisition  ·  synthetic data", options: { x: 0.55, y: 7.08,
    w: 6, h: 0.28, fontSize: 10, color: C.accent4, margin: 0 } } }],
  slideNumber: { x: 12.2, y: 7.08, w: 0.6, h: 0.28, fontSize: 10, color: C.accent4, align: "right" } });

// ---------------------------------------------------------------- drawing helpers
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 14,
  color: C.text1, valign: "top", ...o });
const box = (s, x, y, w, h, fill = C.background2) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" } });
const bullets = (s, items, x, y, w, h, o = {}) => text(s, items.map((t, i) => ({ text: t,
  options: { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 10 } })), x, y, w, h, o);
const circle = (s, label, x, y, d = 0.5, fill = C.accent1, size = 15) => s.addText(String(label), {
  shape: pres.shapes.OVAL, x, y, w: d, h: d, fill: { color: fill }, color: C.background1, fontSize: size,
  bold: true, align: "center", valign: "middle", margin: 0 });
const takeaway = (s, t, y = 6.4) => { box(s, 0.55, y, 12.25, 0.55);
  text(s, t, 0.75, y, 11.9, 0.55, { fontSize: 14, color: C.text2, valign: "middle", bold: true }); };

const NUMERIC = /^[−+\-]?\$?[\d.,]+\s*(k|M|%|×|s|e-?\d+|e\+?\d+)?$/;
function table(s, rows, x, y, w, o = {}) {
  const { colW, fontSize = 12, rowH = 0.3, firstBold = false, highlight = [] } = o;
  const data = rows.map((r, i) => r.map((cell, j) => ({ text: String(cell), options: {
    bold: i === 0 || (firstBold && j === 0), color: i === 0 ? C.background1 : C.text1,
    fill: { color: i === 0 ? C.text2 : highlight.includes(i) ? "FBE9DC" : i % 2 ? "FFFFFF" : HEX.lt2 },
    align: j > 0 && NUMERIC.test(String(cell)) ? "right" : "left" } })));
  s.addTable(data, { x, y, w, colW, fontSize, rowH, valign: "middle", margin: [0.02, 0.07, 0.02, 0.07],
    border: { type: "solid", pt: 0.5, color: "D5DDE1" } });
}
function stat(s, value, label, x, y, w, color = C.accent1, size = 36) {
  box(s, x, y, w, 1.45);
  text(s, value, x + 0.18, y + 0.1, w - 0.36, 0.75, { fontSize: size, bold: true, color, valign: "middle" });
  text(s, label, x + 0.18, y + 0.9, w - 0.36, 0.48, { fontSize: 12, color: C.accent4 });
}
const chartBase = (o) => ({ chartColors: [HEX.accent1, HEX.accent2, HEX.accent3], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent4, catAxisLabelFontSize: 11, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "E5E7EB", size: 1 },
  catGridLine: { style: "none" }, showLegend: false, showTitle: true, titleFontSize: 14, titleColor: HEX.dk1,
  titleFontFace: "+mn-lt", legendFontSize: 12, legendFontFace: "+mn-lt", ...o });

function picture(s, file, x, y, w, h, alt, valign = "top") {
  const p = path.join(HERE, "screenshots", file);
  const head = fs.readFileSync(p).subarray(16, 24);
  const ratio = head.readUInt32BE(0) / head.readUInt32BE(4);
  const pw = Math.min(w, h * ratio), ph = pw / ratio;
  x += (w - pw) / 2;
  if (valign === "middle") y += (h - ph) / 2;
  s.addShape(pres.shapes.RECTANGLE, { x: x - 0.03, y: y - 0.03, w: pw + 0.06, h: ph + 0.06,
    fill: { color: "FFFFFF" }, line: { color: "D5DDE1", width: 1 } });
  s.addImage({ path: p, x, y, w: pw, h: ph, altText: alt });
  return { x, y, w: pw, h: ph };
}

// ---------------------------------------------------------------- slide registry
const slides = [];
const add = (section, name, build, o = {}) => slides.push({ section, name, build, master: "CONTENT", ...o });
const divider = (section, sub) => add(section, section, (s) => s.addText(sub, { placeholder: "body" }),
  { master: "DIVIDER", divider: true });

// ================================================================ opening
add("Opening", "Hospitality Marketing & Guest Acquisition", (s) => {
  s.addText("The end-to-end flow: media spend → guest offers → closed loop → results\nModels compared, metrics by stage, " +
    "flow and overall, and scenarios told through the app", { placeholder: "body" });
  text(s, `GPU implementation on ${S.hardware.gpu_name}  ·  all figures from synthetic data  ·  measured ${S.generated}`,
    0.9, 6.35, 11.5, 0.4, { fontSize: 13, color: C.background2 });
}, { master: "COVER" });

add("Opening", "Table of contents", (s) => {
  const groups = [];
  slides.forEach((sl, i) => {
    if (i < 2) return;
    let g = groups.find((x) => x.name === sl.section);
    if (!g) groups.push((g = { name: sl.section, items: [] }));
    if (!sl.divider) g.items.push({ n: i + 1, name: sl.name });
  });
  const cols = [[], [], [], []];
  const weight = (g) => g.items.length + 1.6;
  const per = groups.reduce((a, g) => a + weight(g), 0) / 4;
  let col = 0, used = 0;
  groups.forEach((g) => {
    if (col < 3 && used + weight(g) / 2 > per * (col + 1)) col += 1;
    cols[col].push(g);
    used += weight(g);
  });
  cols.forEach((list, c) => {
    const runs = [];
    list.forEach((g) => {
      runs.push({ text: g.name, options: { bold: true, fontSize: 13, color: C.accent1, breakLine: true,
        paraSpaceBefore: 8, paraSpaceAfter: 2 } });
      g.items.forEach((it) => runs.push({ text: `${it.n}  ${it.name}`, options: { fontSize: 11, breakLine: true,
        hyperlink: { slide: it.n }, color: C.text1 } }));
    });
    delete runs[runs.length - 1].options.breakLine;
    text(s, runs, 0.55 + c * 3.1, 1.2, 2.95, 5.75);
  });
});

add("Opening", "Executive summary", (s) => {
  stat(s, money(M_USED.true_revenue - M_HIST.true_revenue), `More room revenue than the historical mix, same ${money(M_USED.spend)} budget`, 0.55, 1.2, 2.95);
  stat(s, `${f(M_USED.true_roas, 2)}×`, `Return on ad spend, against ${f(M_HIST.true_roas, 2)}× for the historical mix`, 3.65, 1.2, 2.95);
  stat(s, money(lp("Closed").offer_true_margin), `Offer margin, against ${money(S.audit.naive_propensity.true_incremental_margin)} for targeting likely bookers`, 6.75, 1.2, 2.95, C.accent2);
  stat(s, f(S.audit.optimised.sure_things_targeted), `Sure Things given an offer, down from ${f(S.audit.naive_propensity.sure_things_targeted)}`, 9.85, 1.2, 2.95, C.accent3);
  const rows = [
    ["The media model is close to the best possible", `Its plan earns ${pct(M_USED.true_revenue / M_TRUE.true_revenue, 2)} of what a planner with the true curves would earn.`],
    ["The uplift model is not the best one tested", `An S-learner baseline earns ${money(U_S.true_incremental_margin)} against ${money(U_X.true_incremental_margin)} for the X-learner in use. Switching is the first recommendation.`],
    ["The closed loop keeps upgrade promises feasible", `Solving the two problems separately promises ${f(lp("Separate").excess_upgrades)} upgrade room-nights that ad-driven bookings have already taken.`],
    ["The GPU helps at scale, not everywhere", "Far faster for the offer LP; slower than the CPU for the media optimiser at the default size."],
  ];
  rows.forEach((r, i) => {
    const y = 3.0 + i * 0.98;
    circle(s, i + 1, 0.55, y + 0.1);
    text(s, r[0], 1.25, y, 11.5, 0.35, { fontSize: 17, bold: true, color: C.text2 });
    text(s, r[1], 1.25, y + 0.4, 11.5, 0.4);
  });
});

// ================================================================ overview
divider("Overview", "The business problem, the end-to-end flow, the architecture and the data");

add("Overview", "The business problem", (s) => {
  const cards = [
    ["Rooms perish", "An unsold room-night cannot be sold later, and capacity is fixed."],
    ["Ad money saturates", "Each extra dollar on a channel buys fewer bookings than the last, and some nights are already full."],
    ["Discounts can leak", "A guest who would have booked anyway takes the offer as a free gift. That is cannibalisation."],
    ["The two decisions collide", "Ads fill rooms that offers wanted to use for upgrades, so planning them apart over-promises."],
  ];
  cards.forEach((c, i) => {
    const x = 0.55 + (i % 2) * 6.2, y = 1.3 + Math.floor(i / 2) * 2.15;
    box(s, x, y, 6.05, 1.95);
    circle(s, i + 1, x + 0.25, y + 0.25);
    text(s, c[0], x + 0.95, y + 0.32, 4.9, 0.4, { fontSize: 18, bold: true, color: C.text2 });
    text(s, c[1], x + 0.95, y + 0.85, 4.85, 1.0, { fontSize: 15 });
  });
  takeaway(s, "Question answered: how much to spend on which channel for which night, and which guest gets which offer.", 5.85);
});

add("Overview", "The end-to-end flow on one page", (s) => {
  const lane = (label, steps, y, color) => {
    text(s, label, 0.55, y, 1.5, 1.35, { fontSize: 15, bold: true, color, valign: "middle" });
    steps.forEach((st, i) => {
      const x = 2.1 + i * 2.72;
      box(s, x, y, 2.4, 1.35);
      text(s, st[0], x + 0.12, y + 0.1, 2.16, 0.35, { fontSize: 14, bold: true, color });
      text(s, st[1], x + 0.12, y + 0.48, 2.16, 0.8, { fontSize: 12 });
      if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.44, y: y + 0.53, w: 0.24, h: 0.28,
        fill: { color }, line: { type: "none" } });
    });
  };
  lane("Media flow\n(macro)", [["1 · Data", "365 days of spend and bookings per channel and property"],
    ["2 · Curves", "Adstock + Hill fit: spend to room-nights"], ["3 · Optimise", "Convex NLP: spend per channel, property, night"],
    ["4 · Bid sheet", "Bid multiplier, max CPC, commission bid"]], 1.3, C.accent1);
  lane("Offer flow\n(micro)", [["1 · Data", "50,000 reservations and an 80,000-row randomized campaign"],
    ["2 · Uplift", "X-learner: change in acceptance per offer"], ["3 · Allocate", "Large LP, rounded: one offer or none per guest"],
    ["4 · CRM payload", "Offer, expected cost and margin per guest"]], 4.45, C.accent2);
  [["Ad-driven bookings remove upgrade rooms  ▼", 2.82], ["▲  Upgrade shadow prices lower the value of a new booking", 3.72]]
    .forEach(([t, y]) => { box(s, 4.0, y, 6.9, 0.5, "E6F3F1"); text(s, t, 4.0, y, 6.9, 0.5,
      { align: "center", valign: "middle", fontSize: 14, bold: true, color: C.text2 }); });
  text(s, `Closed loop: repeats until the spend plan moves less than 1% (${S.rounds.length} rounds)`, 2.1, 6.2, 10.6, 0.4,
    { align: "center", fontSize: 14, italic: true, color: C.accent4 });
});

add("Overview", "Architecture and technology", (s) => {
  table(s, [["Layer", "What it does", "Technology"],
    ["Data", "Synthetic PMS, media, CRM and campaign records with hidden ground truth", "NumPy, pandas, Parquet"],
    ["Models", "Media response curves and guest uplift", "PyTorch CUDA, XGBoost CUDA"],
    ["Optimisers", "Convex NLP, large-scale LP, integer rounding, closed loop", "PyTorch CUDA, cuOpt, SciPy HiGHS"],
    ["Service", "Six REST endpoints with Swagger documentation and input validation", "Flask, Flasgger, Pydantic"],
    ["Application", "Six tabs: overview, media, offers, diagnostics, API, end-to-end flow", "Streamlit, Plotly"],
    ["Verification", "30 tests and a browser run over every screen", "pytest, Playwright"]],
  0.55, 1.3, 12.25, { colW: [2.0, 6.9, 3.35], fontSize: 14, rowH: 0.55, firstBold: true });
  takeaway(s, "Every GPU path has a CPU fallback; HMO_FORCE_CPU=1 forces it.", 5.7);
});

add("Overview", "The data: a synthetic hospitality world", (s) => {
  table(s, [["Item", "Size"], ["Properties", f(S.scale.properties)], ["Future stay nights", f(S.scale.stay_nights)],
    ["Paid channels", f(S.scale.channels)], ["Upcoming guests", f(S.scale.guests)], ["Media history", "365 days"],
    ["Campaign rows (randomized)", "80,000"], ["Offers, plus No Offer", "3"]],
  0.55, 1.3, 5.4, { colW: [3.6, 1.8], fontSize: 14, rowH: 0.45, firstBold: true });
  table(s, [["Guest segment (hidden from models)", "Behaviour", "Right action"],
    ["Sure Thing", "Books without an offer", "No offer"], ["Persuadable", "Books because of an offer", "Best offer"],
    ["Lost Cause", "Rarely books either way", "Usually none"]],
  6.3, 1.3, 6.5, { colW: [2.8, 2.3, 1.4], fontSize: 13, rowH: 0.45, firstBold: true });
  table(s, [["Offer", "Face cost", "Uses a room"], ["$35 Room Upgrade", "$35", "Yes"],
    ["20% Spa & Dining Credit", "20% of spend", "No"], ["2,500 Bonus Loyalty Points", "$20", "No"]],
  6.3, 3.6, 6.5, { colW: [3.3, 1.8, 1.4], fontSize: 13, rowH: 0.45, firstBold: true });
  takeaway(s, "The hidden truth lets every model and decision be scored on what it would really earn in this world.", 5.7);
});

// ================================================================ stage slides
function stageSlide(section, flowKey, stageKey, name, message) {
  add(section, name, (s) => {
    const st = stage(flowKey, stageKey);
    const stages = flow(flowKey).stages;
    stages.forEach((x, i) => circle(s, i + 1, 12.8 - (stages.length - i) * 0.46, 0.42, 0.38,
      x.key === stageKey ? C.accent2 : "B9C6CB", 11));
    text(s, st.what, 0.55, 1.05, 12.25, 0.4, { fontSize: 13, italic: true, color: C.accent4 });
    text(s, "Stage metrics", 0.55, 1.55, 4.2, 0.3, { fontSize: 15, bold: true, color: C.accent1 });
    table(s, [["Metric", "Value"], ...st.metrics.map((m) => [m.label, m.value.replace(/-\$/g, "−$")])],
      0.55, 1.95, 4.3, { colW: [2.75, 1.55], fontSize: 11, rowH: 0.34 });
    text(s, "Worked examples", 5.15, 1.55, 6, 0.3, { fontSize: 15, bold: true, color: C.accent2 });
    const names = st.examples.map((e) => e.name), fields = Object.keys(st.examples[0].values);
    const first = 3.0, rest = (7.65 - first) / names.length;
    table(s, [["", ...names], ...fields.map((k) => [k, ...st.examples.map((e) => e.values[k])])],
      5.15, 1.95, 7.65, { colW: [first, ...names.map(() => rest)], fontSize: 11, rowH: 0.34, firstBold: true });
    takeaway(s, message);
  });
}

divider("Media flow", "From spend history to a bid sheet. Examples: A, a sold-out night, and B, a quiet night");
stageSlide("Media flow", "media", "media_data", "Media stage 1: data",
  "Night A is full; night B has empty rooms to sell. The plan should treat them very differently.");
stageSlide("Media flow", "media", "media_curves", "Media stage 2: saturation curves",
  "Curves fit well, except Trivago's half-saturation point, which is overestimated.");
stageSlide("Media flow", "media", "media_optimise", "Media stage 3: spend optimisation",
  "Spend on the sold-out night falls to the pacing floor; the money goes where rooms are still empty.");
stageSlide("Media flow", "media", "media_bids", "Media stage 4: bid sheet",
  "The plan leaves the model as platform settings: bid multiplier and maximum cost per click.");

divider("Offer flow", "From a reservation to a CRM offer. Examples: C, D and E, three different guests");
stageSlide("Offer flow", "offers", "offer_data", "Offer stage 1: data",
  "Three guests: two who can be persuaded and one who would book anyway.");
stageSlide("Offer flow", "offers", "offer_uplift", "Offer stage 2: uplift model",
  "Predicted uplift tracks the truth closely, though single guests can be off by several points.");
stageSlide("Offer flow", "offers", "offer_value", "Offer stage 3: offer value",
  "Shadow prices charge each offer for the scarce budget and rooms it would use.");
stageSlide("Offer flow", "offers", "offer_allocate", "Offer stage 4: allocation",
  "About 39% of guests get an offer; the Sure Thing example gets none.");
stageSlide("Offer flow", "offers", "offer_truth", "Offer stage 5: scored on ground truth",
  "Targeting likely bookers loses money in this world; targeting uplift earns it.");

// ================================================================ closed loop
divider("Closed loop", "How the two optimisers share rooms and prices");
stageSlide("Closed loop", "overall", "loop", "Closed loop: the feedback",
  "Booked ads shrink upgrade inventory, and scarce upgrade rooms make a new booking slightly less valuable.");

add("Closed loop", "Closed loop: does the feedback pay?", (s) => {
  table(s, [["Policy", "Media net", "Offer margin", "Total", "Upgrade rooms over-promised"],
    ...S.loop_policies.map((r) => [r.policy, money(r.true_net), money(r.offer_true_margin), money(r.total_true_value), f(r.excess_upgrades)])],
  0.55, 1.3, 12.25, { colW: [4.05, 1.8, 1.8, 1.8, 2.8], fontSize: 14, rowH: 0.45, firstBold: true, highlight: [3] });
  table(s, [["Round", "Media revenue", "Spend", "Offer margin", "Spend change"],
    ...S.rounds.map((r) => [r.round, money(r.media_revenue), money(r.spend), money(r.offer_margin),
      r.spend_change === null ? "first round" : pct(r.spend_change, 2)])],
  0.55, 3.45, 12.25, { colW: [1.45, 2.7, 2.7, 2.7, 2.7], fontSize: 13, rowH: 0.38 });
  text(s, `Separate solves look ${money(lp("Separate").total_true_value - lp("Closed").total_true_value)} better only because they give away rooms that ` +
    "ad-driven bookings will occupy. That value cannot be collected.", 0.55, 5.35, 12.25, 0.7, { fontSize: 15 });
  takeaway(s, "One pass of feedback already removes the over-promise; further rounds only settle the spend plan.");
});

// ================================================================ models
divider("Models and comparisons", "Every model and solver in the flow, compared with alternatives on the same data");

add("Models and comparisons", "All models and solvers in the flow", (s) => {
  table(s, [["Where", "In use", "Compared against", "Measured by"],
    ["Media response", "Adstock + Hill (PyTorch)", "No carry-over; γ = 1; true curves; no-model plans", "R², error, true revenue"],
    ["Guest uplift", "X-learner (XGBoost)", "T-learner; S-learner; propensity; true uplift", "PEHE, Qini, true margin"],
    ["Spend optimiser", "Augmented Lagrangian + L-BFGS", "Same code on CPU; SciPy trust-constr", "Objective, seconds"],
    ["Offer LP", "PDHG (PyTorch CUDA)", "cuOpt; SciPy HiGHS", "Objective, seconds"],
    ["Integer rounding", "Parallel priority auction", "LP upper bound", "Gap, violations"],
    ["Coordination", "Closed loop", "Separate solves; one pass", "True total value, feasibility"]],
  0.55, 1.3, 12.25, { colW: [2.2, 2.9, 4.6, 2.55], fontSize: 13, rowH: 0.5, firstBold: true });
  takeaway(s, "Alternatives exist only for comparison, in presentation/model_study.py; the application runs the models in the second column.", 5.4);
});

add("Models and comparisons", "Media response models compared", (s) => {
  table(s, [["Response model", "Fit R²", "Curve error", "True revenue", "True ROAS", "Of best"],
    ...S.media_models.map((r) => [r.model, r.history_r2 === undefined ? "–" : f(r.history_r2, 3),
      r.response_error === undefined ? "–" : pct(r.response_error, 2), money(r.true_revenue), `${f(r.true_roas, 2)}×`,
      pct(r.true_revenue / M_TRUE.true_revenue, 1)])],
  0.55, 1.25, 12.25, { colW: [4.65, 1.4, 1.55, 1.75, 1.45, 1.45], fontSize: 13, rowH: 0.36, firstBold: true, highlight: [1] });
  s.addChart(pres.charts.BAR, [{ name: "True revenue ($M)",
    labels: ["Adstock + Hill", "No carry-over", "γ = 1", "True curves", "Historical mix", "Even split"],
    values: [M_USED, mm("Hill, no"), mm("Adstock + simple"), M_TRUE, M_HIST, M_EVEN].map((r) => r.true_revenue / 1e6) }],
  chartBase({ x: 0.55, y: 3.95, w: 12.25, h: 2.35, barDir: "col", chartColors: [HEX.accent1], valAxisMinVal: 0,
    dataLabelFormatCode: "0.00", title: `True incremental room revenue at ${money(M_USED.spend)}, $M` }));
  takeaway(s, "Using a fitted curve matters far more than which saturation shape is chosen.", 6.45);
});

add("Models and comparisons", "Uplift models compared", (s) => {
  table(s, [["Uplift model", "PEHE", "Correlation", "Qini", "Offers", "Sure Things", "True margin"],
    ...S.uplift_models.map((r) => [r.model, r.pehe === undefined ? "–" : f(r.pehe, 3),
      r.correlation === undefined ? "–" : f(r.correlation, 2), r.qini === undefined ? "–" : f(r.qini, 4), f(r.offers),
      f(r.sure_things_targeted), money(r.true_incremental_margin)])],
  0.55, 1.25, 12.25, { colW: [4.0, 1.15, 1.45, 1.15, 1.3, 1.5, 1.7], fontSize: 13, rowH: 0.36, firstBold: true, highlight: [1, 3] });
  s.addChart(pres.charts.BAR, [{ name: "True margin ($M)",
    labels: ["X-learner (used)", "T-learner", "S-learner", "True uplift", "Propensity"],
    values: [U_X, U_T, U_S, U_TRUE, U_NAIVE].map((r) => r.true_incremental_margin / 1e6) }],
  chartBase({ x: 0.55, y: 3.6, w: 12.25, h: 2.7, barDir: "col", chartColors: [HEX.accent1], invertedColors: [HEX.accent5],
    dataLabelFormatCode: "0.00", catAxisLabelPos: "low", title: "True incremental offer margin, $M (same budget and rooms)" }));
  takeaway(s, `The S-learner beats the X-learner in use on every measure, by ${money(U_S.true_incremental_margin - U_X.true_incremental_margin)} of true margin.`, 6.45);
});

add("Models and comparisons", "Whole flow: every model combination", (s) => {
  const media = [...new Set(S.combinations.map((r) => r.media_model))];
  const ups = ["X-learner (used)", "T-learner", "S-learner"];
  const get = (m, u) => S.combinations.find((r) => r.media_model === m && r.uplift_model === u);
  text(s, "True total value of the closed loop: media net contribution plus offer margin", 0.55, 1.1, 12, 0.35,
    { fontSize: 15, bold: true, color: C.text2 });
  table(s, [["Media model  ↓   ·   Uplift model  →", ...ups], ...media.map((m) => [m, ...ups.map((u) => money(get(m, u).total_true_value))])],
    0.55, 1.55, 12.25, { colW: [4.9, 2.45, 2.45, 2.45], fontSize: 15, rowH: 0.5, firstBold: true });
  table(s, [["Combination", "Media revenue", "Media net", "Offer margin", "Loop rounds"],
    ...S.combinations.map((r) => [`${r.media_model.replace(" (used)", "").replace("Adstock + simple saturation", "Adstock, simple")}  +  ${r.uplift_model.replace(" (used)", "")}`,
      money(r.true_revenue), money(r.true_net), money(r.offer_true_margin), r.rounds])],
  0.55, 3.65, 12.25, { colW: [5.45, 1.8, 1.8, 1.8, 1.4], fontSize: 11, rowH: 0.262 });
  takeaway(s, "The uplift learner moves total value more than the media model does.", 6.45);
});

add("Models and comparisons", "Spend optimiser: solvers compared", (s) => {
  const rows = S.benchmark.filter((r) => r.problem === "Marketing NLP");
  const sizes = [...new Set(rows.map((r) => r.size))];
  const get = (n, b) => rows.find((r) => r.size === n && r.backend.startsWith(b));
  const sec = (r) => (r ? `${f(r.seconds, 2)}${r.status === "not_converged" ? " (failed)" : ""}` : "–");
  table(s, [["Variables", "PyTorch CUDA (s)", "PyTorch CPU (s)", "SciPy trust-constr (s)", "Objective, CUDA"],
    ...sizes.map((n) => [f(n), sec(get(n, "torch-cuda")), sec(get(n, "torch-cpu")), sec(get(n, "scipy")), money(get(n, "torch-cuda").objective)])],
  0.55, 1.3, 12.25, { colW: [2.0, 2.45, 2.45, 2.8, 2.55], fontSize: 14, rowH: 0.42, highlight: [3] });
  bullets(s, ["Highlighted row: the default problem. The CPU is faster there; the GPU wins at the two largest sizes.",
    "All converged solvers agree on the objective. SciPy trust-constr failed to converge at one size, so it is a cross-check only."],
  0.55, 4.5, 12.25, 1.4, { fontSize: 15 });
  takeaway(s, "Use the CPU path for a portfolio of this size; the GPU pays off for a much larger estate.");
});

add("Models and comparisons", "Offer LP: solvers compared", (s) => {
  const rows = S.benchmark.filter((r) => r.problem === "Offer LP");
  const sizes = [...new Set(rows.map((r) => r.size))];
  const get = (n, b) => rows.find((r) => r.size === n && r.backend.includes(b));
  table(s, [["Variables", "PDHG CUDA (s)", "cuOpt (s)", "HiGHS CPU (s)", "Margin, PDHG", "Margin, HiGHS"],
    ...sizes.map((n) => [f(n), f(get(n, "PDHG").seconds, 2), f(get(n, "cuopt").seconds, 2), f(get(n, "highs").seconds, 2),
      money(get(n, "PDHG").objective), money(get(n, "highs").objective)])],
  0.55, 1.3, 12.25, { colW: [2.0, 2.05, 2.05, 2.05, 2.05, 2.05], fontSize: 14, rowH: 0.42 });
  s.addChart(pres.charts.BAR, [["PDHG CUDA", "PDHG"], ["cuOpt", "cuopt"], ["HiGHS CPU", "highs"]].map(([name, key]) => ({
    name, labels: sizes.map((n) => `${f(n)} variables`), values: sizes.map((n) => get(n, key).seconds) })),
  chartBase({ x: 0.55, y: 3.05, w: 12.25, h: 3.25, barDir: "col", barGrouping: "clustered", valAxisLogScaleBase: 10,
    valAxisMinVal: 0.01, showLegend: true, legendPos: "b", dataLabelFormatCode: "0.00", title: "Solve time in seconds (log scale)" }));
  takeaway(s, "At the default size PDHG on the GPU is the fastest and matches HiGHS on margin.", 6.45);
});

add("Models and comparisons", "Budget frontier: what another dollar buys", (s) => {
  const labels = S.frontier.map((p) => money(p.budget));
  s.addChart(pres.charts.LINE, [{ name: "Incremental revenue ($M)", labels, values: S.frontier.map((p) => p.revenue / 1e6) }],
    chartBase({ x: 0.55, y: 1.2, w: 6.1, h: 3.4, chartColors: [HEX.accent1], lineSize: 2.5, lineDataSymbolSize: 7,
      dataLabelPosition: "t", dataLabelFormatCode: "0.0", title: "Incremental revenue, $M" }));
  s.addChart(pres.charts.LINE, [{ name: "Marginal revenue per $", labels, values: S.frontier.map((p) => p.lambda_budget) }],
    chartBase({ x: 6.75, y: 1.2, w: 6.05, h: 3.4, chartColors: [HEX.accent2], lineSize: 2.5, lineDataSymbolSize: 7,
      dataLabelPosition: "t", dataLabelFormatCode: "0.0", title: "Budget shadow price, $ per $" }));
  table(s, [["Budget", ...labels], ["ROAS", ...S.frontier.map((p) => `${f(p.roas, 2)}×`)],
    ["True revenue", ...S.frontier.map((p) => money(p.true_revenue))]],
  0.55, 4.8, 12.25, { colW: [1.75, ...labels.map(() => 1.5)], fontSize: 13, rowH: 0.36, firstBold: true });
  takeaway(s, "At the top budget the 3.5× ROAS floor, not the budget, limits spend: the shadow price is zero.");
});

// ================================================================ metrics
divider("Metrics", "Overall, flow level and stage level, plus the optimisation log");

add("Metrics", "Overall metrics", (s) => {
  const k = S.kpis;
  const tiles = [[money(k.media_spend), "Media spend"], [money(k.incremental_room_revenue), "Incremental room revenue (closed loop)"],
    [`${f(k.blended_roas, 2)}×`, "Blended ROAS"], [money(k.incremental_net_contribution), "Net contribution after marginal cost and spend"],
    [money(k.offer_margin_lift), "Offer margin lift (model estimate)"], [money(lp("Closed").offer_true_margin), "Offer margin (ground truth)"],
    [money(k.cannibalization_savings), "Subsidy not wasted on Sure Things"], [exp(Math.max(...Object.values(S.solve.nlp.violation), ...Object.values(S.solve.lp.violation))), "Largest constraint violation"]];
  tiles.forEach(([v, l], i) => stat(s, v, l, 0.55 + (i % 4) * 3.1, 1.25 + Math.floor(i / 4) * 1.65, 2.95, i < 4 ? C.accent1 : C.accent2, 32));
  table(s, [["Revenue figure", "Value", "What it is"],
    ["Closed-loop revenue", money(k.incremental_room_revenue), "Bookings valued at rate less the upgrade room they displace"],
    ["Media-only revenue", money(M_USED.predicted_revenue), "Model estimate with bookings valued at full rate"],
    ["True revenue", money(M_USED.true_revenue), "Same plan scored on the hidden true curves"]],
  0.55, 4.7, 12.25, { colW: [2.8, 1.45, 8.0], fontSize: 13, rowH: 0.36, firstBold: true });
  takeaway(s, "Three revenue numbers appear in this deck; they differ by definition, not by error.");
});

add("Metrics", "Flow-level metrics", (s) => {
  table(s, [["Media flow", "Historical mix", "Optimised", "Change"],
    ["Spend", money(M_HIST.spend), money(M_USED.spend), "same budget"],
    ["True room revenue", money(M_HIST.true_revenue), money(M_USED.true_revenue), `+${pct(M_USED.true_revenue / M_HIST.true_revenue - 1, 1)}`],
    ["True ROAS", `${f(M_HIST.true_roas, 2)}×`, `${f(M_USED.true_roas, 2)}×`, `+${f(M_USED.true_roas - M_HIST.true_roas, 2)}×`],
    ["True room-nights", f(M_HIST.true_room_nights), f(M_USED.true_room_nights), `+${f(M_USED.true_room_nights - M_HIST.true_room_nights)}`],
    ["True net contribution", money(M_HIST.true_net), money(M_USED.true_net), `+${money(M_USED.true_net - M_HIST.true_net)}`]],
  0.55, 1.3, 12.25, { colW: [4.45, 2.7, 2.7, 2.4], fontSize: 13, rowH: 0.36, firstBold: true });
  const a = S.audit.optimised, b = S.audit.naive_propensity;
  table(s, [["Offer flow", "Propensity targeting", "Optimised", "Change"],
    ["Offers sent", f(b.offers), f(a.offers), `${a.offers >= b.offers ? "+" : "−"}${f(Math.abs(a.offers - b.offers))}`],
    ["Sure Things targeted", f(b.sure_things_targeted), f(a.sure_things_targeted), `−${f(b.sure_things_targeted - a.sure_things_targeted)}`],
    ["Persuadables targeted", f(b.persuadables_targeted), f(a.persuadables_targeted), `+${f(a.persuadables_targeted - b.persuadables_targeted)}`],
    ["Subsidy", money(b.subsidy), money(a.subsidy), "within budget"],
    ["True incremental margin", money(b.true_incremental_margin), money(a.true_incremental_margin), `+${money(a.true_incremental_margin - b.true_incremental_margin)}`]],
  0.55, 3.85, 12.25, { colW: [4.45, 2.7, 2.7, 2.4], fontSize: 13, rowH: 0.36, firstBold: true });
  takeaway(s, "Both flows beat the simple alternative on the measure that matters, scored on the truth.");
});

add("Metrics", "Stage-level scorecard", (s) => {
  const t = S.training;
  table(s, [["Flow and stage", "Key metric", "Value", "Health check"],
    ["Media · data", "Sold-out property-nights", metric("media", "media_data", "Sold-out"), "Compression present"],
    ["Media · curves", "Mean fit R²", metric("media", "media_curves", "Mean fit"), "Watch Trivago"],
    ["Media · optimise", "KKT residual", metric("media", "media_optimise", "KKT"), "Below 1e-4"],
    ["Media · bids", "Cells at pacing floor", metric("media", "media_bids", "Cells"), "Mostly sold-out nights"],
    ["Offer · data", "Randomized campaign rows", metric("offers", "offer_data", "Randomized"), "Needed for causal fit"],
    ["Offer · uplift", "Mean PEHE", metric("offers", "offer_uplift", "Mean error"), "S-learner is lower"],
    ["Offer · value", "Variables with positive value", metric("offers", "offer_value", "With positive"), "Others removed"],
    ["Offer · allocation", "Gap to LP bound", metric("offers", "offer_allocate", "Gap"), "Under 1%"],
    ["Offer · truth", "Upgrade overbooking probability", metric("offers", "offer_truth", "Upgrade"), "Needs a buffer"],
    ["Closed loop", "Spend change, last round", metric("overall", "loop", "Spend change"), "Below 1%"],
    ["Model training", "Media fit / uplift fit seconds", `${f(t.mmm.seconds, 1)} / ${f(t.uplift.seconds, 1)}`, "GPU"]],
  0.55, 1.2, 12.25, { colW: [2.6, 3.9, 2.0, 3.75], fontSize: 13, rowH: 0.4, firstBold: true });
  takeaway(s, "Two checks need attention: the uplift learner and the upgrade buffer.");
});

add("Metrics", "Optimisation results log", (s) => {
  const n = S.solve.nlp, l = S.solve.lp;
  table(s, [["Spend optimiser (NLP)", "Value"], ["Status", n.status], ["Backend", n.backend], ["Variables", f(n.n_variables)],
    ["Iterations", f(n.iterations)], ["Solve time", `${f(n.solve_seconds, 2)} s`], ["KKT residual", exp(n.kkt_residual)],
    ...Object.entries(n.violation).map(([k, v]) => [`Violation: ${k.replaceAll("_", " ")}`, exp(v)])],
  0.55, 1.25, 6.0, { colW: [3.6, 2.4], fontSize: 13, rowH: 0.36, firstBold: true });
  table(s, [["Offer LP and rounding", "Value"], ["Status", l.status], ["Backend", l.backend],
    ["Variables / positive value", `${f(l.n_variables)} / ${f(l.n_positive_margin)}`], ["Iterations", f(l.iterations)],
    ["Solve / rounding time", `${f(l.solve_seconds, 2)} s / ${f(l.rounding_seconds, 3)} s`], ["LP bound", usd(l.lp_bound)],
    ["Integer margin", usd(l.margin_lift)], ["Integrality gap", pct(l.integrality_gap, 2)],
    ...Object.entries(l.violation).map(([k, v]) => [`Violation: ${k.replaceAll("_", " ")}`, exp(v)])],
  6.8, 1.25, 6.0, { colW: [3.0, 3.0], fontSize: 13, rowH: 0.36, firstBold: true });
  takeaway(s, "Recorded from presentation/model_study.json; the README tracks the same figures.");
});

// ================================================================ scenarios
divider("Scenarios", "A revenue manager's week, told through the application");

add("Scenarios", "The story: eight questions in one week", (s) => {
  table(s, [["Day", "Who asks", "Question", "App tab"],
    ["Monday", "Revenue manager", "What is the plan for the next 90 nights?", "1 Overview"],
    ["Monday", "Revenue manager", "Are we advertising full nights?", "2 Media"],
    ["Tuesday", "Finance", "What if the budget is cut to $300k?", "2 Media"],
    ["Tuesday", "Marketing", "What if we get $1.2M instead?", "2 Media"],
    ["Wednesday", "Finance", "Every campaign must return 6×. What can we spend?", "2 Media"],
    ["Thursday", "CRM manager", "How large should the offer budget be?", "3 Offers"],
    ["Friday", "Front office", "Suites are under renovation. What changes?", "3 Offers"],
    ["Friday", "Data team", "Can we trust the numbers?", "4 Diagnostics, 5 API"]],
  0.55, 1.3, 12.25, { colW: [1.7, 2.3, 5.95, 2.3], fontSize: 14, rowH: 0.48, firstBold: true });
  takeaway(s, "Screenshots are from the running application; inputs change, the optimisers re-solve.", 6.2);
});

function shot(name, message, parts, note) {
  add("Scenarios", name, (s) => { parts(s); takeaway(s, message); if (note) s.addNotes(note); });
}
const scene = (s, t) => text(s, t, 0.55, 1.05, 12.25, 0.45, { fontSize: 14, italic: true, color: C.accent4 });
const sc = S.scenarios;

shot("Monday: the plan", "The starting plan: the loop converges and every constraint holds.", (s) => {
  scene(s, "The manager runs the pipeline from the sidebar with the default budgets.");
  picture(s, "overview.png", 0.55, 1.6, 12.25, 3.2, "Executive overview cards and closed-loop diagram");
  table(s, [["Loop round", "Media revenue", "Spend", "Offer margin", "New room-nights"],
      ...S.rounds.map((r) => [r.round, money(r.media_revenue), money(r.spend), money(r.offer_margin), f(r.new_room_nights)])],
    0.55, 4.95, 12.25, { colW: [2.45, 2.45, 2.45, 2.45, 2.45], fontSize: 13, rowH: 0.33 });
});

shot("Monday: sold-out nights", "Spend is withdrawn from compression nights: red blocks sit under the dark occupancy blocks.", (s) => {
  scene(s, "Dark blue above is a full night; red below is money taken away against history.");
  picture(s, "sellout.png", 0.55, 1.55, 12.25, 4.75, "Heatmaps of occupancy and spend change");
});

function mediaScene(name, when, key, message, row) {
  shot(name, message, (s) => {
    scene(s, when);
    picture(s, `${key}_kpi.png`, 0.55, 1.55, 12.25, 1.05, `Result cards for ${name}`);
    picture(s, `${key}.png`, 0.55, 2.75, 8.4, 3.55, `Saturation curves for ${name}`);
    table(s, [["Compared with $650k", "This case", "Base"], ...row], 9.15, 2.75, 3.65,
      { colW: [1.65, 1.0, 1.0], fontSize: 12, rowH: 0.42, firstBold: true });
  });
}
const base = sc.budget[1];
const versus = (c) => [["Spend", money(c.spend), money(base.spend)], ["Revenue", money(c.revenue), money(base.revenue)],
  ["ROAS", `${f(c.roas, 2)}×`, `${f(base.roas, 2)}×`], ["Next $ earns", `$${f(c.lambda_budget, 2)}`, `$${f(base.lambda_budget, 2)}`]];
mediaScene("Tuesday: budget cut to $300k", "Finance halves the budget. Every channel moves down its curve.", "budget_300k",
  `Less than half the money keeps ${pct(sc.budget[0].revenue / base.revenue)} of the revenue.`, versus(sc.budget[0]));
mediaScene("Tuesday: budget raised to $1.2M", "Marketing asks for more. The operating points climb into the flatter part.", "budget_1200k",
  `${money(sc.budget[2].spend - base.spend)} more spend adds ${money(sc.budget[2].revenue - base.revenue)} of revenue.`, versus(sc.budget[2]));
mediaScene("Wednesday: a 6× return floor", "Budget stays at $1.2M, but the minimum ROAS is set to 6.", "roas_floor_6",
  `The floor, not the budget, decides: only ${money(sc.roas[1].spend)} of $1.2M is spent.`, versus(sc.roas[1]));

shot("Thursday: sizing the offer budget", "Each extra promo dollar buys less: its shadow price falls steeply.", (s) => {
  scene(s, "The CRM manager tries a $50k and a $400k promotional budget.");
  [["promo_50k", "$50k budget", 1.45], ["promo_400k", "$400k budget", 2.95]].forEach(([key, label, y]) => {
    text(s, label, 0.55, y, 4, 0.3, { fontSize: 14, bold: true, color: C.accent2 });
    picture(s, `${key}_kpi.png`, 0.55, y + 0.34, 12.25, 1.05, `Result cards, ${label}`);
  });
  const names = ["$35 Room Upgrade", "20% Spa & Dining Credit", "2,500 Bonus Loyalty Points", "No Offer"];
  table(s, [["Promo budget", "Margin lift", "True margin", "Upgrades", "Spa credits", "Points", "No offer"],
    ...sc.promo.map((c) => [money(c.promo_budget), money(c.margin_lift), money(c.true_margin), ...names.map((n) => f(c.offers[n]))])],
  0.55, 4.55, 12.25, { colW: [1.9, 1.75, 1.75, 1.65, 1.75, 1.65, 1.8], fontSize: 13, rowH: 0.38, firstBold: true });
});

shot("Friday: suites unavailable or plentiful", "Suites matter less than they seem: other offers absorb most of the loss.", (s) => {
  scene(s, "The front office removes all suite upgrades, then triples them.");
  [["suite_0", "No suites (cap × 0)", sc.suite[0], 0.55], ["suite_3", "Plentiful suites (cap × 3)", sc.suite[2], 6.75]].forEach(([key, label, c, x]) => {
    text(s, label, x, 1.5, 6.05, 0.3, { fontSize: 15, bold: true, color: C.accent2 });
    picture(s, `${key}.png`, x, 1.9, 6.05, 3.6, `Shadow prices, ${label}`);
    table(s, [["Margin lift", "Upgrades sent", "True margin"], [money(c.margin_lift), f(c.offers["$35 Room Upgrade"]), money(c.true_margin)]],
      x, 5.55, 6.05, { colW: [2.0, 2.0, 2.05], fontSize: 13, rowH: 0.34 });
  });
});

shot("Friday: can we trust it?", "Residuals fall below tolerance and the API reports the GPU with no fallbacks.", (s) => {
  scene(s, "The data team reads the convergence charts and calls the health endpoint.");
  picture(s, "convergence.png", 0.55, 1.6, 8.2, 3.4, "Convergence charts for both solvers");
  picture(s, "api.png", 8.95, 1.6, 3.85, 4.7, "API inspector showing the health response");
  bullets(s, ["Left: residuals of the spend optimiser, its augmented Lagrangian and the offer LP.",
    "Right: the same response any other system would receive over HTTP."], 0.55, 5.2, 8.2, 1.1);
});

// ================================================================ wrap-up
divider("Conclusions", "Limits of this work and what to do next");

add("Conclusions", "Limitations and risks", (s) => {
  const items = [
    ["Synthetic data", "Every number shows that the method works in a constructed world, not that a real hotel would earn it."],
    ["Upgrade overbooking", `Rooms are capped on expected acceptances; actual upgrades exceed them on ${pct(S.audit.upgrade_overbooking_probability)} of room-type nights.`],
    ["Randomized campaign needed", "Uplift learners assume offers were assigned at random. Observational CRM data needs extra correction."],
    ["Curve uncertainty", "The media model is a point estimate; Trivago's half-saturation is well off."],
    ["Shadow prices", "Where almost no upgrade room exists, a price can jump between loop rounds."],
    ["Not built", "Interior-point method, Bayesian media model, TarNet and R-learner."],
  ];
  items.forEach((it, i) => {
    const y = 1.25 + i * 0.95;
    circle(s, i + 1, 0.55, y + 0.1, 0.48, C.accent2);
    text(s, it[0], 1.25, y + 0.05, 3.2, 0.6, { fontSize: 16, bold: true, color: C.text2, valign: "middle" });
    text(s, it[1], 4.6, y + 0.05, 8.2, 0.6, { fontSize: 14, valign: "middle" });
  });
});

add("Conclusions", "Recommendations and next steps", (s) => {
  table(s, [["Priority", "Action", "Why"],
    ["1", "Replace the X-learner with the S-learner after repeating the comparison on several random seeds", `+${money(U_S.true_incremental_margin - U_X.true_incremental_margin)} true margin in one run`],
    ["2", "Hold back an upgrade buffer, or cap on a high quantile of acceptances", `${pct(S.audit.upgrade_overbooking_probability)} overbooking probability today`],
    ["3", "Run a small randomized offer test on real guests", "Uplift cannot be learned from targeted history"],
    ["4", "Add uncertainty to media curves and test spend changes on a holdout", "Point estimates can mislead on weak channels"],
    ["5", "Run the media optimiser on CPU until the estate is far larger", "Faster at the current size"]],
  0.55, 1.3, 12.25, { colW: [1.0, 7.2, 4.05], fontSize: 14, rowH: 0.65 });
  takeaway(s, "A real pilot should start with data collection: a randomized campaign and media tests.", 5.9);
});

// ================================================================ appendix
divider("Appendix", "Formulations, scoring method, glossary, abbreviations and how to reproduce");

const formula = (s, lines, x, y, w, h) => { box(s, x, y, w, h);
  text(s, lines.join("\n"), x + 0.25, y + 0.2, w - 0.5, h - 0.4, { fontSize: 14, fontFace: "Courier New" }); };

add("Appendix", "A1 · Spend optimiser formulation", (s) => {
  formula(s, ["adstock    a_t = x_t + λ · a_(t−1)", "response   R = α · a^γ / (a^γ + κ^γ)        (γ ≤ 1, so concave)",
    "", "maximise   Σ M · y  −  ε Σ x", "subject to y ≤ Σ_channels R(x)               served ≤ demand",
    "           0 ≤ y ≤ empty rooms                 capacity", "           Σ x ≤ B                             budget",
    "           Σ M · y ≥ ROAS_min · Σ x            return floor", "           L ≤ x ≤ U                           pacing"], 0.55, 1.25, 12.25, 3.4);
  bullets(s, ["x: spend per channel, property and night. y: room-nights served. M: value of a booking.",
    "Served bookings y keep the problem convex even with a capacity limit.",
    "Solver: augmented Lagrangian outer loop, projected L-BFGS inner loop, exact gradients."], 0.55, 4.9, 12.25, 1.8);
});

add("Appendix", "A2 · Offer LP and uplift formulations", (s) => {
  formula(s, ["maximise   Σ (τ_ij · m_i − cost_ij) · z_ij      cost = p_ij · face cost",
    "subject to Σ_j z_ij ≤ 1                          one offer per guest",
    "           Σ p_ij · z_ij ≤ rooms_rt             per room tier and night",
    "           Σ cost_ij · z_ij ≤ promo budget", "           z ∈ {0, 1}                             relaxed, then rounded"], 0.55, 1.25, 12.25, 2.0);
  table(s, [["Learner", "How uplift is estimated"],
    ["S-learner", "One model with the offer as an input; uplift = prediction with offer − prediction without"],
    ["T-learner", "A separate model per offer and for control; uplift = difference of the two"],
    ["X-learner", "Imputes each guest's effect from the opposite arm's model, then regresses and blends those effects"]],
  0.55, 3.55, 12.25, { colW: [2.0, 10.25], fontSize: 14, rowH: 0.55, firstBold: true });
});

add("Appendix", "A3 · Closed loop and scoring method", (s) => {
  bullets(s, [
    "Booking value fed to the media optimiser: M = net rate − premium share × upgrade shadow price.",
    "Upgrade rooms fed to the offer optimiser: rooms available − premium share × ad-driven room-nights.",
    "Premium share of ad-driven bookings: 20% Deluxe, 8% Suite. Damping 0.5; stop below 1% spend change.",
    "True revenue: the spend plan is pushed through the hidden true curves and capped at empty rooms.",
    "True offer margin: hidden true uplift × margin at stake − true expected subsidy.",
    "Curve error: absolute gap between fitted and true room-nights at historical spend, relative to the true total.",
    "PEHE: root mean square error of predicted uplift. Qini: gain over random targeting on held-out campaign rows.",
    "All comparisons use one data seed; differences of a few percent should be confirmed on more seeds."], 0.55, 1.3, 12.25, 5.4, { fontSize: 15 });
});

const glossary = (title, rows) => add("Appendix", title, (s) => {
  table(s, [["Term", "Meaning", "Why it matters here"], ...rows], 0.55, 1.2, 12.25,
    { colW: [2.3, 5.4, 4.55], fontSize: 12, rowH: 0.56, firstBold: true });
});
glossary("A4 · Glossary: hotel terms", [
  ["Room-night", "One room sold for one night", "The unit of demand and capacity"],
  ["Stay night", "The calendar night a guest sleeps in the hotel", "Spend and inventory are planned per night"],
  ["Occupancy", "Share of rooms sold", "Limits how much advertising is useful"],
  ["ADR", "Average daily rate: room revenue divided by rooms sold", "Values each extra booking"],
  ["RevPAR", "Revenue per available room: ADR × occupancy", "Common headline measure of a hotel"],
  ["Compression night", "A night with demand near or above capacity", "Advertising it wastes money"],
  ["Length of stay", "Number of nights in one booking", "An upgrade uses a room on each night"],
  ["Upgrade inventory", "Better rooms held back for upgrades", "Shared, scarce resource of the offer flow"],
  ["Displacement", "Value lost because a room given to one guest cannot serve another", "Priced by the shadow price"]]);
glossary("A5 · Glossary: marketing and CRM terms", [
  ["Meta-search", "Sites comparing hotel prices, such as Google Hotel Ads, TripAdvisor, Trivago", "Three of the four channels"],
  ["Pacing", "Limits on how far daily spend may move from usual", "Floor 0.1× and cap 3× of history"],
  ["Bid multiplier", "Factor applied to the usual bid", "How the plan reaches ad platforms"],
  ["Incremental", "What happens because of the action, above what would have happened anyway", "The only value the flow counts"],
  ["Ancillary", "Non-room revenue such as spa and dining", "Basis of the credit offer"],
  ["Cannibalisation", "Giving a discount to someone who would have paid full price", "Avoided by targeting uplift"],
  ["Sure Thing", "Books whether or not an offer is made", "Offers to them are waste"],
  ["Persuadable", "Books mainly because of the offer", "Where offers earn"],
  ["Lost Cause", "Unlikely to book either way", "Offers rarely help"]]);
glossary("A6 · Glossary: modelling terms", [
  ["Adstock", "Advertising effect that carries over to later days", "Today's spend also sells tomorrow"],
  ["Saturation (Hill curve)", "Response that rises with spend but ever more slowly", "Decides how to split the budget"],
  ["Half-saturation (κ)", "Spend at which a channel reaches half its maximum", "Weakly identified for Trivago"],
  ["Uplift / CATE", "Change in booking probability caused by an offer, for a given guest", "What offers should be chosen on"],
  ["Meta-learner", "A way to get causal effects from ordinary predictors (S, T, X)", "Three were compared"],
  ["PEHE", "Error of estimated individual effects", "Needs the truth: synthetic only"],
  ["Qini", "How much better than random the ranking by uplift is", "Usable on real randomized data"],
  ["R²", "Share of variation the model explains, 1 is perfect", "Fit quality of media curves"],
  ["Randomized campaign", "Offers assigned by chance", "Makes causal estimation valid"]]);
glossary("A7 · Glossary: optimisation terms", [
  ["Convex problem", "Any local best is the global best", "Gives a reliable spend plan"],
  ["NLP", "Optimisation with curved (nonlinear) relationships", "The spend problem"],
  ["LP / MILP", "Linear optimisation / with whole-number decisions", "The offer problem"],
  ["Shadow price", "Value of one more unit of a limited resource", "Prices budget and rooms"],
  ["KKT residual", "Distance from satisfying the optimality conditions", "Stopping test of the NLP"],
  ["Augmented Lagrangian", "Handles constraints by pricing and penalising violations", "Outer loop of the NLP"],
  ["L-BFGS", "Fast gradient method using recent history of steps", "Inner loop of the NLP"],
  ["PDHG", "First-order LP method built from matrix-vector products", "Runs well on a GPU"],
  ["Integrality gap", "Distance of the whole-number answer from the LP bound", "Quality of rounding"]]);

add("Appendix", "A8 · Abbreviations", (s) => {
  const left = [["ADR", "Average Daily Rate"], ["API", "Application Programming Interface"], ["CATE", "Conditional Average Treatment Effect"],
    ["CPC", "Cost Per Click"], ["CRM", "Customer Relationship Management"], ["CSV", "Comma-Separated Values"],
    ["CUDA", "Compute Unified Device Architecture"], ["GPU / CPU", "Graphics / Central Processing Unit"], ["KKT", "Karush–Kuhn–Tucker"],
    ["KPI", "Key Performance Indicator"], ["L-BFGS", "Limited-memory Broyden–Fletcher–Goldfarb–Shanno"], ["LP", "Linear Programming"]];
  const right = [["MILP", "Mixed-Integer Linear Programming"], ["MMM", "Media Mix Modelling"], ["NLP", "Nonlinear Programming"],
    ["OTA", "Online Travel Agency"], ["PDHG", "Primal-Dual Hybrid Gradient"], ["PEHE", "Precision in Estimation of Heterogeneous Effect"],
    ["PMS", "Property Management System"], ["RevPAR", "Revenue Per Available Room"], ["ROAS", "Return On Ad Spend"],
    ["SLSQP", "Sequential Least Squares Programming"], ["VRAM", "GPU memory"], ["X / T / S", "Meta-learner families for uplift"]];
  [[left, 0.55], [right, 6.75]].forEach(([rows, x]) => table(s, [["Short", "Stands for"], ...rows], x, 1.25, 6.05,
    { colW: [1.45, 4.6], fontSize: 12, rowH: 0.4, firstBold: true }));
});

add("Appendix", "A9 · Reproducing these results", (s) => {
  formula(s, ["cd Marketing_and_Guest-Acquisition", "python -m pytest tests -q            # 30 tests",
    "python scripts/run_e2e_pipeline.py   # outputs/", "python scripts/verify_playwright.py  # screens of the app",
    "python presentation/model_study.py   # comparisons in this deck", "python presentation/capture_scenarios.py",
    "node presentation/build_deck.js      # this file", "python scripts/update_readme.py      # README tables"], 0.55, 1.25, 12.25, 3.1);
  table(s, [["Environment", ""], ["GPU", `${S.hardware.gpu_name}, CUDA ${S.hardware.cuda_version}`],
    ["Libraries", Object.entries(S.hardware.libraries).map(([k, v]) => `${k} ${v}`).join(", ")], ["Run date", S.generated]],
  0.55, 4.6, 12.25, { colW: [2.2, 10.05], fontSize: 13, rowH: 0.4, firstBold: true });
});

// ---------------------------------------------------------------- build
(async () => {
  const sections = [...new Set(slides.map((s) => s.section))];
  sections.forEach((title) => pres.addSection({ title }));
  slides.forEach((sl) => {
    const s = pres.addSlide({ masterName: sl.master, sectionTitle: sl.section });
    s.addText(sl.name, { placeholder: "title" });
    sl.build(s);
  });
  await pres.writeFile({ fileName: OUT });
  if (process.argv[2]) await require(path.join(process.argv[2], "scripts", "apply_theme.js")).applyTheme(OUT, THEME);
  console.log(`${slides.length} slides -> ${OUT}`);
})();
