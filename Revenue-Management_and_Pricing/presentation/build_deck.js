// Builds the RMS presentation from the measured result files.
// Usage (from the project root): NODE_PATH=<node_modules with pptxgenjs> node presentation/build_deck.js [skill dir]
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const ROOT = path.dirname(HERE);
const load = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
const kpi = load("outputs/deliverables/executive_kpi_summary.json");
const flow = load("outputs/deliverables/e2e_flow.json");
const bench = load("outputs/deliverables/benchmark_results.json");
const study = load("presentation/model_study.json");
const OUT = path.join(HERE, "Hospitality_RMS_End_to_End.pptx");

const THEME = {
  name: "RMS", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1F2430", lt1: "FFFFFF", dk2: "14213D", lt2: "F1F4F7", accent1: "0F766E", accent2: "B45309",
    accent3: "4338CA", accent4: "64748B", accent5: "9F1239", accent6: "15803D", hlink: "0F766E", folHlink: "4338CA" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Hospitality Revenue Management System: end-to-end flow";
const C = pres.SchemeColor;

const f = (x, d = 1) => Number(x).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const sign = (x, d = 1) => (x >= 0 ? "+" : "−") + f(Math.abs(x), d);
const stage = (k) => flow.stages.find((s) => s.key === k);
const TRUE = kpi.kpis.true_demand;
const MODEL = kpi.kpis.model_demand;
const NAMES = { pytorch_monotonic_nn: "Neural net", causal_dml: "Causal DML", xgboost_monotonic: "XGBoost" };

// ---------------------------------------------------------------- layouts
const title = (color, o) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.3, w: 9.0, h: 0.8,
  fontSize: 30, bold: true, color, align: "left", valign: "middle", margin: 0, ...o }, text: "" } });
const footer = [
  { text: { text: "Hospitality RMS  ·  synthetic data", options: { x: 0.6, y: 7.05, w: 5, h: 0.3, fontSize: 10,
    color: C.accent4, margin: 0 } } },
];
pres.defineSlideMaster({ title: "COVER", background: { color: HEX.dk2 }, objects: [
  title(C.background1, { x: 0.9, y: 1.7, w: 11.5, h: 2.0, fontSize: 46, valign: "bottom" }),
  { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.95, w: 11.5, h: 1.2, fontSize: 20,
    color: C.background2, align: "left", valign: "top", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "DIVIDER", background: { color: HEX.accent1 }, objects: [
  title(C.background1, { x: 0.9, y: 2.3, w: 11.5, h: 1.5, fontSize: 42, valign: "bottom" }),
  { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.05, w: 11.5, h: 1.2, fontSize: 18,
    color: C.background1, align: "left", valign: "top", margin: 0 }, text: "" } },
] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: "FFFFFF" }, objects: [title(C.text2, {}), ...footer],
  slideNumber: { x: 12.2, y: 7.05, w: 0.6, h: 0.3, fontSize: 10, color: C.accent4, align: "right" } });

// ---------------------------------------------------------------- helpers
const text = (s, t, x, y, w, h, o = {}) => s.addText(t, { x, y, w, h, isTextBox: true, margin: 0, fontSize: 14,
  color: C.text1, valign: "top", ...o });
const box = (s, x, y, w, h, fill = C.background2) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { type: "none" } });
const bullets = (s, items, x, y, w, h, o = {}) => text(s, items.map((t, i) => ({ text: t,
  options: { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })), x, y, w, h, o);
const circle = (s, label, x, y, d = 0.55, fill = C.accent1, size = 16) => s.addText(String(label), { shape: pres.shapes.OVAL,
  x, y, w: d, h: d, fill: { color: fill }, color: C.background1, fontSize: size, bold: true, align: "center",
  valign: "middle", margin: 0 });

function table(s, rows, x, y, w, o = {}) {
  const { colW, fontSize = 13, rowH = 0.36, firstBold = false, highlight = [] } = o;
  const data = rows.map((r, i) => r.map((cell, j) => ({ text: String(cell), options: {
    bold: i === 0 || (firstBold && j === 0), color: i === 0 ? C.background1 : C.text1,
    fill: { color: i === 0 ? C.text2 : highlight.includes(i) ? "FDF0DC" : i % 2 ? "FFFFFF" : HEX.lt2 },
    align: j > 0 && /^[\s+−-]*[\d.,]+\s*[%×s]?(\s*(\/|vs|→|\+)\s*[\s+−-]*[\d.,]+%?)*$/.test(String(cell)) ? "right" : "left" } })));
  s.addTable(data, { x, y, w, colW, fontSize, rowH, valign: "middle", margin: [0.03, 0.08, 0.03, 0.08],
    border: { type: "solid", pt: 0.5, color: "D5DBE3" } });
}

function stat(s, value, label, x, y, w, color = C.accent1, size = 40) {
  box(s, x, y, w, 1.45);
  text(s, value, x + 0.2, y + 0.12, w - 0.4, 0.8, { fontSize: size, bold: true, color, valign: "middle" });
  text(s, label, x + 0.2, y + 0.95, w - 0.4, 0.42, { fontSize: 13, color: C.accent4 });
}

const chartBase = (o) => ({ chartColors: [HEX.accent1, "D97706", HEX.accent3, "94A3B8"], showValue: true,
  dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent4, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", valGridLine: { color: "E5E7EB", size: 1 },
  catGridLine: { style: "none" }, showLegend: false, showTitle: true, titleFontSize: 13, titleColor: HEX.dk1,
  titleFontFace: "+mn-lt", legendFontSize: 11, legendFontFace: "+mn-lt", barDir: "col", ...o });

function picture(s, file, x, y, w, h, alt) {
  const p = path.join(HERE, "screenshots", file);
  const head = fs.readFileSync(p).subarray(16, 24);
  const ratio = head.readUInt32BE(0) / head.readUInt32BE(4);
  const pw = Math.min(w, h * ratio), ph = pw / ratio;
  x += (w - pw) / 2;
  s.addShape(pres.shapes.RECTANGLE, { x: x - 0.04, y: y - 0.04, w: pw + 0.08, h: ph + 0.08,
    fill: { color: "FFFFFF" }, line: { color: "D5DBE3", width: 1 } });
  s.addImage({ path: p, x, y, w: pw, h: ph, altText: alt });
  return { w: pw, h: ph };
}

const STAGES = ["Data", "Forecast", "Network", "Pricing", "Booking", "Results"];
function tracker(s, current) {
  STAGES.forEach((_, i) => circle(s, i + 1, 9.95 + i * 0.48, 0.5, 0.38, i === current ? C.accent2 : "C3CBD6", 11));
}

// ---------------------------------------------------------------- slide registry
const slides = [];
const add = (section, name, build, o = {}) => slides.push({ section, name, build, master: "CONTENT", ...o });
const divider = (section, name, sub) => add(section, name, (s) => s.addText(sub, { placeholder: "body" }),
  { master: "DIVIDER", divider: true });

add("Opening", "Hospitality Revenue Management", (s) => {
  s.addText("The end-to-end flow\nData → demand forecast → network RM → dynamic pricing → booking decision → results\n" +
    "Models compared, stage and flow metrics, scenarios told through the app", { placeholder: "body" });
  text(s, `GPU-native implementation on ${bench.gpu}  ·  all figures from synthetic data  ·  December 2026`,
    0.9, 6.3, 11.5, 0.4, { fontSize: 13, color: C.background2 });
}, { master: "COVER" });

add("Opening", "Table of contents", (s) => {
  const groups = [];
  slides.forEach((sl, i) => {
    if (i < 2) return;
    let g = groups.find((x) => x.name === sl.section);
    if (!g) groups.push((g = { name: sl.section, items: [] }));
    if (!sl.divider) g.items.push({ n: i + 1, name: sl.name });
  });
  const cols = [[], [], []];
  const weight = (g) => g.items.length + 1.6;
  const total = groups.reduce((a, g) => a + weight(g), 0);
  let used = 0, col = 0;
  groups.forEach((g) => {
    if (col < 2 && used + weight(g) / 2 > (total / 3) * (col + 1)) col += 1;
    cols[col].push(g);
    used += weight(g);
  });
  cols.forEach((list, c) => {
    const runs = [];
    list.forEach((g) => {
      runs.push({ text: g.name, options: { bold: true, fontSize: 14, color: C.accent1, breakLine: true,
        paraSpaceBefore: 8, paraSpaceAfter: 2 } });
      g.items.forEach((it) => runs.push({ text: `${it.n}   ${it.name}`, options: { fontSize: 12, breakLine: true,
        hyperlink: { slide: it.n }, color: C.text1, paraSpaceAfter: 1 } }));
    });
    delete runs[runs.length - 1].options.breakLine;
    text(s, runs, 0.6 + c * 4.15, 1.3, 3.95, 5.6);
  });
});

add("Opening", "Executive summary", (s) => {
  stat(s, `${sign(TRUE.lift.revpar_lift_pct)}%`, `RevPAR: ${f(TRUE.baseline.revpar, 2)} → ${f(TRUE.optimized.revpar, 2)}`, 0.6, 1.35, 2.85);
  stat(s, `${sign(TRUE.lift.occupancy_change_pts)} pts`, `Occupancy: ${f(TRUE.baseline.occupancy * 100)}% → ${f(TRUE.optimized.occupancy * 100)}%`, 3.65, 1.35, 2.85);
  stat(s, `${sign(TRUE.lift.adr_lift_pct)}%`, `ADR: ${f(TRUE.baseline.adr, 2)} → ${f(TRUE.optimized.adr, 2)}`, 6.7, 1.35, 2.85, C.accent2);
  stat(s, `${sign(TRUE.lift.revenue_lift_pct)}%`, `90-day room revenue: ${f(TRUE.optimized.revenue / 1e6, 2)} M`, 9.75, 1.35, 2.95);
  const lifts = study.flow_models.map((m) => m.revpar_lift_true);
  const sm = study.scenarios.smoothing;
  const rows = [
    ["Gain comes from filling rooms", "Optimised rates are slightly lower on average and sell more room-nights."],
    ["Causal and neural models recover price response", "Elasticity error 0.05 to 0.08, against 2.04 for a naive regression."],
    ["Model choice matters, but less than business rules", `12 model combinations give ${f(Math.min(...lifts))}% to ${f(Math.max(...lifts))}% lift; the day-over-day price rule alone moves it from ${f(sm[0].revpar_lift)}% to ${f(sm[2].revpar_lift)}%.`],
    ["GPU helps in two places only", "Faster for Monte Carlo and randomised LP; slower than CPU for pricing and XGBoost at 90 days."],
  ];
  rows.forEach((r, i) => {
    const y = 3.2 + i * 0.92;
    circle(s, i + 1, 0.6, y + 0.08);
    text(s, r[0], 1.35, y, 11.3, 0.35, { fontSize: 17, bold: true, color: C.text2 });
    text(s, r[1], 1.35, y + 0.38, 11.3, 0.4);
  });
}, {});

// ---- overview
divider("Overview", "System overview", "What the system does, how the flow fits together and what it is built from");

add("Overview", "The business problem", (s) => {
  const cards = [
    ["Rooms perish", "A room not sold tonight can never be sold again, and capacity is fixed: 246 rooms in four types."],
    ["Demand moves with price", "Each guest segment reacts differently. Price too high loses guests, too low gives money away."],
    ["Stays overlap", "A three-night booking uses three nights. Selling it cheaply can block a richer guest on the busiest one."],
    ["Rules must hold", "Higher room types cost more, online travel agents never undercut direct, rates should not jump day to day."],
  ];
  cards.forEach((c, i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 2.05;
    box(s, x, y, 5.95, 1.85);
    circle(s, i + 1, x + 0.25, y + 0.25);
    text(s, c[0], x + 1.0, y + 0.33, 4.7, 0.4, { fontSize: 18, bold: true, color: C.text2 });
    text(s, c[1], x + 1.0, y + 0.82, 4.7, 0.9);
  });
  text(s, "Revenue management answers: what should each room cost on each night, and which requests should be accepted?",
    0.6, 5.75, 12.1, 0.8, { fontSize: 18, italic: true, color: C.accent1 });
});

add("Overview", "The end-to-end flow on one page", (s) => {
  const steps = [
    ["Data", "PMS, OTA and competitor records", "26,280 history rows\n48,910 reservations"],
    ["Demand forecast", "How many rooms sell at each price", "3 models\nWAPE 0.399 best"],
    ["Network RM", "What each room-night is worth", "Bid prices\nStay-length controls"],
    ["Dynamic pricing", "Best rate within the rules", "QP and NLP\n90 days × 12 products"],
    ["Booking decision", "Accept, upsell or decline", "Hurdle and\ninventory check"],
    ["Results", "Compare with a static rate card", `RevPAR ${sign(TRUE.lift.revpar_lift_pct)}%\nOccupancy ${sign(TRUE.lift.occupancy_change_pts)} pts`],
  ];
  steps.forEach((st, i) => {
    const x = 0.6 + i * 2.05;
    box(s, x, 1.55, 1.85, 4.0);
    circle(s, i + 1, x + 0.65, 1.8);
    text(s, st[0], x + 0.12, 2.55, 1.61, 0.75, { fontSize: 16, bold: true, color: C.text2, align: "center" });
    text(s, st[1], x + 0.12, 3.4, 1.61, 1.0, { fontSize: 14, align: "center" });
    text(s, st[2], x + 0.08, 4.55, 1.69, 0.8, { fontSize: 12, color: C.accent1, align: "center", bold: true });
    if (i < 5) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.86, y: 3.35, w: 0.18, h: 0.3, fill: { color: C.accent2 }, line: { type: "none" } });
  });
  text(s, "Each stage hands a table to the next: history → demand curves (d₀, elasticity) → bid prices → nightly rates → decisions → KPIs.",
    0.6, 5.95, 12.1, 0.6, { fontSize: 15, color: C.accent4 });
});

add("Overview", "Architecture and technology", (s) => {
  const layers = [
    ["Screen", "Streamlit command center, 6 tabs, charts in Plotly", "ui/"],
    ["Service", "Flask REST API with Swagger at /apidocs; one GPU job at a time", "api/"],
    ["Orchestration", "RMSPipeline runs the stages and writes every deliverable", "src/pipeline.py, src/flow.py"],
    ["Optimisation", "cuOpt, cuPDLPx, HiGHS (reference), PyTorch solver for pricing", "src/optimization/"],
    ["Models", "XGBoost, PyTorch neural net, causal DML", "src/models/"],
    ["Data", "Synthetic generator using CuPy and cuDF", "src/data/"],
  ];
  layers.forEach((l, i) => {
    const y = 1.35 + i * 0.93;
    box(s, 0.6, y, 2.4, 0.8, C.text2);
    text(s, l[0], 0.6, y, 2.4, 0.8, { fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    box(s, 3.15, y, 9.55, 0.8);
    text(s, l[1], 3.4, y, 6.2, 0.8, { valign: "middle" });
    text(s, l[2], 9.6, y, 2.9, 0.8, { fontSize: 12, color: C.accent4, valign: "middle", align: "right" });
  });
});

// ---- flow stage by stage
divider("Flow, stage by stage", "The flow, stage by stage",
  "Stage metrics, plus two example nights followed all the way through: A, a quiet night, and B, a compression night");

function stageSlide(key, idx, heading, how, note) {
  const st = stage(key);
  add("Flow, stage by stage", heading, (s) => {
    tracker(s, idx);
    text(s, st.what, 0.6, 1.2, 12.1, 0.55, { fontSize: 14, color: C.accent4 });
    st.metrics.forEach((m, i) => {
      const y = 1.95 + i * 1.18;
      box(s, 0.6, y, 3.5, 1.05);
      text(s, m.value, 0.8, y + 0.06, 3.1, 0.55, { fontSize: m.value.length > 14 ? 20 : 26, bold: true, color: C.accent1, valign: "middle" });
      text(s, m.label.replace("pytorch monotonic nn", "neural net"), 0.8, y + 0.65, 3.1, 0.34, { fontSize: 12, color: C.accent4 });
    });
    const keys = Object.keys(st.examples[0].values);
    const rows = [["Example", ...st.examples.map((e) => e.name.replace(/: (takes our quote|offers below the hurdle)/, ""))],
      ...keys.map((k) => [k.replace("->", "→"), ...st.examples.map((e) => e.values[k])])];
    table(s, rows, 4.45, 1.95, 8.25, { fontSize: 12, rowH: 0.34, firstBold: true,
      colW: [2.85, ...st.examples.map(() => 5.4 / st.examples.length)] });
    box(s, 4.45, 5.6, 8.25, 1.3, "FDF0DC");
    text(s, [{ text: "How it works  ", options: { bold: true } }, { text: how }], 4.7, 5.72, 7.8, 1.1, { fontSize: 14 });
    s.addNotes(note);
  });
}
stageSlide("data", 0, "Stage 1: Data",
  "A generator creates a year of history with a known true price response, so model accuracy can be checked against truth. Prices are deliberately raised on busy days, as real hotels do.",
  "Unconstrained demand above 100% of capacity is what makes capacity control matter.");
stageSlide("forecast", 1, "Stage 2: Demand forecast",
  "Models learn demand from room, segment, lead time, weekday, season, events and competitor rate. The output per night, room and segment is a base demand d₀ and an elasticity.",
  "Elasticity 1.95 means a 1% price rise removes about 2% of demand. Above 1, raising price lowers revenue.");
stageSlide("network", 2, "Stage 3: Network revenue management",
  "A linear program allocates the 246 rooms across all arrival dates and stay lengths at once. The shadow price of each room-night is its bid price. 500 random demand scenarios are averaged.",
  "A bid price is the revenue you give up by using that room-night now instead of keeping it.");
stageSlide("pricing", 3, "Stage 4: Dynamic pricing",
  "Rates maximise (rate − bid price) × demand for all nights, rooms and segments together. Hard rules always hold; capacity, competitor band and smoothing are penalised and may be breached.",
  "Night B's corporate margin starts negative: the reference rate was below the bid price.");

add("Flow, stage by stage", "Stage 5: Booking decision", (s) => {
  const st = stage("booking");
  tracker(s, 4);
  text(s, st.what, 0.6, 1.2, 12.1, 0.55, { fontSize: 14, color: C.accent4 });
  const nodes = [["Request", "dates, room, segment, rate"], ["Hurdle test", "stay value ≥ sum of bid prices?"],
    ["Inventory test", "rooms free every night?"]];
  nodes.forEach((n, i) => {
    const x = 0.6 + i * 3.0;
    box(s, x, 1.85, 2.6, 0.95);
    text(s, n[0], x, 1.93, 2.6, 0.35, { fontSize: 15, bold: true, align: "center", color: C.text2 });
    text(s, n[1], x + 0.1, 2.33, 2.4, 0.4, { fontSize: 12, align: "center" });
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.67, y: 2.18, w: 0.26, h: 0.3, fill: { color: C.accent2 }, line: { type: "none" } });
  });
  box(s, 9.6, 1.85, 3.1, 0.95, "FDF0DC");
  text(s, "Both pass: ACCEPT\nElse higher room passes: UPSELL\nElse: FENCE", 9.75, 1.9, 2.9, 0.85, { fontSize: 13, valign: "middle" });
  const short = ["A: takes our quote", "B: low offer", "B: low offer, top room"];
  const rows = [["Example", ...short], ...Object.keys(st.examples[0].values).map((k) => [k, ...st.examples.map((e) => e.values[k])])];
  table(s, rows, 0.6, 3.1, 12.1, { colW: [2.8, 3.1, 3.1, 3.1], fontSize: 13, rowH: 0.38, firstBold: true });
  s.addNotes("The third request has no higher room type to move to, so it is declined.");
});

add("Flow, stage by stage", "Overall results", (s) => {
  tracker(s, 5);
  const series = [
    { name: "Static rate card", labels: ["True demand", "Forecast demand"], values: [TRUE.baseline.revpar, MODEL.baseline.revpar] },
    { name: "Optimised", labels: ["True demand", "Forecast demand"], values: [TRUE.optimized.revpar, MODEL.optimized.revpar] },
  ];
  s.addChart(pres.charts.BAR, series, chartBase({ x: 0.6, y: 1.3, w: 5.4, h: 5.5, title: "RevPAR", showLegend: true,
    legendPos: "b", chartColors: ["94A3B8", HEX.accent1], dataLabelFormatCode: "0.0", valAxisMinVal: 0 }));
  const row = (label, k, d, pct) => [label, f(TRUE.baseline[k] * (pct ? 100 : 1), d) + (pct ? "%" : ""),
    f(TRUE.optimized[k] * (pct ? 100 : 1), d) + (pct ? "%" : "")];
  table(s, [["True demand, 90 days", "Static", "Optimised"], row("Room revenue", "revenue", 0), row("Room-nights", "room_nights", 0),
    row("ADR", "adr", 2), row("Occupancy", "occupancy", 1, true), row("RevPAR", "revpar", 2)],
  6.35, 1.4, 6.35, { colW: [2.75, 1.8, 1.8], fontSize: 14, rowH: 0.45, firstBold: true });
  box(s, 6.35, 4.5, 6.35, 2.3);
  bullets(s, [
    `Lift is ${sign(TRUE.lift.revpar_lift_pct)}% against true demand and ${sign(MODEL.lift.revpar_lift_pct)}% against the forecast: the model is slightly optimistic`,
    "The baseline is a static rate card with no booking controls",
    "Synthetic data: the figures show the method works, not what a real hotel would earn",
  ], 6.55, 4.65, 5.95, 2.1);
});

add("Flow, stage by stage", "Flow-level metrics: two nights, start to finish", (s) => {
  const v = (k, i, name) => stage(k).examples[i].values[name];
  const line = (label, k, name) => [label, v(k, 0, name), v(k, 1, name)];
  table(s, [["Stage and metric", "A: quiet night", "B: compression night"],
    line("1 Data · stay date", "data", "Stay date"), line("1 Data · event intensity", "data", "Event intensity (0-1)"),
    line("2 Forecast · elasticity", "forecast", "Elasticity"), line("2 Forecast · demand at reference rate", "forecast", "Forecast room-nights at that rate"),
    line("3 Network · bid price", "network", "Bid price (displacement cost)"),
    line("4 Pricing · reference rate", "pricing", "Reference rate"), line("4 Pricing · optimised rate (NLP)", "pricing", "Optimised rate (NLP)"),
    line("4 Pricing · room-nights", "pricing", "Room-nights: reference → optimised"),
    ["5 Booking · decision", "ACCEPT", "UPSELL, or FENCE in top room"],
    line("6 Results · hotel revenue change", "overall", "Change")],
  0.6, 1.3, 12.1, { colW: [4.9, 3.6, 3.6], fontSize: 14, rowH: 0.42, firstBold: true });
  text(s, "Quiet night: lower the rate and sell more. Compression night: protect the rooms and raise the rate.",
    0.6, 6.25, 12.1, 0.45, { fontSize: 17, italic: true, color: C.accent1 });
});

add("Flow, stage by stage", "Stage-level scorecard", (s) => {
  const sec = kpi.stage_seconds;
  const n = kpi.network, p = kpi.pricing.nlp;
  table(s, [["Stage", "Quality measure", "Result", "Run time"],
    ["Data", "history rows / reservations", "26,280 / 48,910", `${f(sec.data)} s`],
    ["Forecast", "best hold-out WAPE (60 days)", "0.399", `${f(sec.forecast)} s`],
    ["Forecast", "elasticity error, neural net / DML", "0.052 / 0.081", "with above"],
    ["Network RM", "expected revenue, 500 scenarios", f(n.rlp_objective, 0), `${f(sec.network)} s`],
    ["Pricing", "converged, hard-rule violation", "yes, 0.00", `${f(sec.pricing)} s`],
    ["Pricing", "soft breaches: capacity / smoothing cells", `${p.diagnostics.soft_violations.capacity_cells} / ${p.diagnostics.soft_violations.smoothing_cells}`, "with above"],
    ["Booking", "example decisions: accept / upsell / fence", "1 / 1 / 1", "interactive"],
    ["Results", "RevPAR lift, true demand", `${sign(TRUE.lift.revpar_lift_pct)}%`, stage("overall").metrics[4].value],
  ], 0.6, 1.3, 12.1, { colW: [2.0, 5.3, 2.8, 2.0], fontSize: 14, rowH: 0.45, firstBold: true });
  text(s, "Run times are from one pipeline run; the total also covers KPI and export work. Soft breaches are business rules the optimiser was allowed to break at a price.",
    0.6, 5.7, 12.1, 0.8, { fontSize: 13, color: C.accent4 });
});

// ---- models
divider("Models and comparisons", "Models and comparisons", "Every model and solver in the flow, measured side by side");

add("Models and comparisons", "Model inventory", (s) => {
  table(s, [["Stage", "Model or method", "Kind", "What it produces", "Role"],
    ["Data", "Synthetic generator", "simulation", "history, reservations, competitor rates", "input"],
    ["Forecast", "Monotone XGBoost", "gradient boosted trees", "demand, never rising with price", "compared"],
    ["Forecast", "PyTorch price-response net", "neural network", "d₀ and elasticity per cell", "default"],
    ["Forecast", "Causal DML", "double machine learning", "elasticity free of price bias", "compared"],
    ["Forecast", "Naive log-log regression", "regression", "biased elasticity", "benchmark"],
    ["Network", "DLP", "linear program", "allocation and duals on mean demand", "compared"],
    ["Network", "RLP", "Monte Carlo + LPs", "bid prices averaged over 500 scenarios", "default"],
    ["Network", "MILP", "integer program", "whole-room allocation", "check"],
    ["Pricing", "QP", "quadratic program", "rates, linearised demand", "compared"],
    ["Pricing", "NLP", "non-linear program", "rates, constant-elasticity demand", "default"],
    ["Booking", "Hurdle rule", "decision rule", "accept, upsell or fence", "default"],
  ], 0.6, 1.3, 12.1, { colW: [1.3, 2.9, 2.4, 4.1, 1.4], fontSize: 13, rowH: 0.42 });
});

add("Models and comparisons", "Demand models: forecast accuracy", (s) => {
  const lb = study.leaderboard;
  const labels = lb.map((r) => NAMES[r.model]);
  [["wape", "WAPE (lower is better)", "0.000"], ["rmse", "RMSE, room-nights", "0.00"], ["poisson_deviance", "Poisson deviance", "0.00"]]
    .forEach(([k, name, fmt], i) => s.addChart(pres.charts.BAR, [{ name, labels, values: lb.map((r) => r[k]) }],
      chartBase({ x: 0.6 + i * 4.1, y: 1.25, w: 3.9, h: 3.3, title: name, dataLabelFormatCode: fmt, valAxisMinVal: 0, chartColors: [HEX.accent1] })));
  table(s, [["Model", "WAPE", "RMSE", "Deviance", "Train (s)", "Strength", "Weakness"],
    ...kpi.models.map((r) => [NAMES[r.model], f(r.wape, 3), f(r.rmse, 2), f(r.poisson_deviance, 2), f(r.train_seconds, 2),
      { xgboost_monotonic: "fast, robust", pytorch_monotonic_nn: "most accurate, smooth curve", causal_dml: "unbiased price effect" }[r.model],
      { xgboost_monotonic: "stepped price curve", pytorch_monotonic_nn: "needs more tuning", causal_dml: "slowest to train" }[r.model]])],
  0.6, 4.85, 12.1, { colW: [2.1, 1.0, 1.0, 1.2, 1.1, 3.1, 2.6], fontSize: 13, rowH: 0.4, firstBold: true });
  text(s, "Errors look large because daily demand per cell is a small random count; the three models are within 2.5% of each other.",
    0.6, 6.55, 12.1, 0.4, { fontSize: 13, color: C.accent4 });
});

add("Models and comparisons", "Demand models: price elasticity accuracy", (s) => {
  const e = kpi.elasticity.filter((r) => r.room_type === "STD" || r.room_type === "EXEC");
  const seg = { Transient_BAR: "Direct", OTA_Retail: "OTA", Corporate_Negotiated: "Corp" };
  const labels = e.map((r) => `${r.room_type} ${seg[r.segment]}`);
  s.addChart(pres.charts.BAR, [["True", "true_elasticity"], ["Neural net", "nn_elasticity"], ["Causal DML", "dml_elasticity"], ["Naive", "naive_elasticity"]]
    .map(([name, k]) => ({ name, labels, values: e.map((r) => r[k]) })),
  chartBase({ x: 0.6, y: 1.25, w: 9.0, h: 5.5, title: "Price elasticity, standard and executive rooms", showValue: false,
    showLegend: true, legendPos: "b", chartColors: ["1F2430", HEX.accent1, HEX.accent3, "D97706"], catAxisLabelPos: "low" }));
  stat(s, "2.04", "naive regression error", 9.9, 1.4, 2.8, C.accent2);
  stat(s, "0.08", "causal DML error", 9.9, 3.0, 2.8);
  stat(s, "0.05", "neural net error", 9.9, 4.6, 2.8);
  text(s, "Mean absolute error over all 12 cells", 9.9, 6.2, 2.8, 0.5, { fontSize: 12, color: C.accent4 });
  s.addNotes("Naive regression is biased because hotels raise prices when demand is high, so price and demand rise together.");
});

add("Models and comparisons", "Network models: DLP, RLP and MILP", (s) => {
  const n = study.solvers.network;
  table(s, [["Model", "Expected revenue", "Mean bid price", "Room-nights with a price", "Solve (s)"],
    ...n.map((r) => [r.model, f(r.objective, 0), r.mean_bid === null ? "none" : f(r.mean_bid, 2),
      r.nights_priced === null ? "none" : `${f(r.nights_priced * 100, 0)}%`, f(r.seconds, 2)])],
  0.6, 1.3, 12.1, { colW: [3.5, 2.4, 2.0, 2.7, 1.5], fontSize: 14, rowH: 0.45, firstBold: true, highlight: [2] });
  const cards = [["DLP", "Fast, but assumes demand is certain. Most nights get a bid price of zero, so the hurdle does little."],
    ["RLP (used)", "Averages 500 uncertain futures. Every room-night gets a value, and expected revenue is more realistic (lower)."],
    ["MILP", "Allocates whole rooms. It has no shadow prices, so it checks the allocation rather than driving controls."]];
  cards.forEach((c, i) => {
    const x = 0.6 + i * 4.1;
    box(s, x, 3.6, 3.9, 2.4);
    text(s, c[0], x + 0.25, 3.8, 3.4, 0.4, { fontSize: 18, bold: true, color: C.accent1 });
    text(s, c[1], x + 0.25, 4.3, 3.4, 1.6);
  });
  text(s, "In the pricing comparison that follows, DLP bid prices give a slightly higher lift than RLP on this data.",
    0.6, 6.25, 12.1, 0.45, { fontSize: 14, color: C.accent4 });
});

add("Models and comparisons", "Solver comparison", (s) => {
  const names = { cuopt: "cuOpt (GPU)", cupdlpx: "cuPDLPx (GPU)", highs: "HiGHS (CPU)" };
  text(s, "Linear program (DLP)", 0.6, 1.25, 5.8, 0.4, { fontSize: 18, bold: true, color: C.text2 });
  table(s, [["Solver", "Objective", "Solve (s)"], ...study.solvers.dlp.map((r) => [names[r.solver], f(r.objective, 0), f(r.seconds, 2)])],
    0.6, 1.75, 5.9, { colW: [2.5, 2.0, 1.4], fontSize: 14, rowH: 0.45, firstBold: true });
  text(s, "Quadratic pricing program", 6.8, 1.25, 5.8, 0.4, { fontSize: 18, bold: true, color: C.text2 });
  table(s, [["Solver", "Objective", "Solve (s)"], ...study.solvers.qp.map((r) => [r.solver, f(r.objective, 0), f(r.seconds, 2)])],
    6.8, 1.75, 5.9, { colW: [2.7, 1.9, 1.3], fontSize: 14, rowH: 0.45, firstBold: true });
  box(s, 0.6, 4.1, 12.1, 2.3);
  bullets(s, [
    "All three LP solvers agree on the objective to within 0.001%, so the GPU results are verified",
    "The PyTorch pricing solver is within 0.04% of OSQP and cuOpt on the same quadratic problem",
    "At this problem size the CPU solver is fastest for the single LP, and OSQP and cuOpt beat our pricing solver; ours also handles the non-linear model",
  ], 0.85, 4.35, 11.6, 1.9, { fontSize: 15 });
});

add("Models and comparisons", "Pricing models: QP against NLP", (s) => {
  const { qp, nlp } = kpi.pricing;
  const soft = (m, k) => m.diagnostics.soft_violations[k];
  table(s, [["Measure", "QP", "NLP (used)"],
    ["Demand curve", "straight line", "constant elasticity"],
    ["Optimum", "global", "local, best of 4 starts"],
    ["Profit over bid price (own demand curve)", f(qp.profit, 0), f(nlp.profit, 0)],
    ["Solve time (s)", f(qp.seconds, 1), f(nlp.seconds, 1)],
    ["Iterations", f(qp.iterations, 0), f(nlp.iterations, 0)],
    ["Capacity cells exceeded", soft(qp, "capacity_cells"), soft(nlp, "capacity_cells")],
    ["Competitor band cells exceeded", soft(qp, "competitor_cells"), soft(nlp, "competitor_cells")],
    ["Smoothing cells exceeded", soft(qp, "smoothing_cells"), soft(nlp, "smoothing_cells")],
    ["Largest day-over-day excess", f(soft(qp, "smoothing_max"), 0), f(soft(nlp, "smoothing_max"), 0)],
    ["Hard-rule violations", "0", "0"],
  ], 0.6, 1.3, 8.3, { colW: [3.9, 2.0, 2.4], fontSize: 14, rowH: 0.42, firstBold: true });
  box(s, 9.2, 1.3, 3.5, 4.62);
  text(s, "Why NLP is the default", 9.45, 1.55, 3.0, 0.5, { fontSize: 17, bold: true, color: C.accent1 });
  text(s, "The constant-elasticity curve matches how demand behaves at prices far from the reference, where a straight line can reach zero demand.\n\nThe two profit figures use different demand curves, so compare results on true demand (next slide).",
    9.45, 2.15, 3.0, 3.6);
});

add("Models and comparisons", "Every model combination across the flow", (s) => {
  const rows = study.flow_models.map((m) => [NAMES[m.demand_model], m.bid_prices, m.pricing, f(m.mean_bid, 1),
    `${sign(m.revpar_lift_model, 2)}%`, `${sign(m.revpar_lift_true, 2)}%`, `${sign(m.adr_lift_true, 2)}%`, sign(m.occ_change_true, 2)]);
  const used = study.flow_models.findIndex((m) => m.demand_model === "pytorch_monotonic_nn" && m.bid_prices === "RLP" && m.pricing === "NLP");
  table(s, [["Demand model", "Bid prices", "Pricing", "Mean bid", "RevPAR, forecast", "RevPAR, true", "ADR, true", "Occ. pts, true"], ...rows],
    0.6, 1.2, 12.1, { colW: [2.2, 1.3, 1.1, 1.2, 1.7, 1.6, 1.5, 1.5], fontSize: 12, rowH: 0.36, highlight: [used + 1] });
  text(s, "3 demand models × 2 bid-price methods × 2 pricing models. Highlighted row is the pipeline default. Every run converged.",
    0.6, 6.25, 12.1, 0.4, { fontSize: 13, color: C.accent4 });
});

add("Models and comparisons", "What the combinations show", (s) => {
  const avg = (key, val) => { const r = study.flow_models.filter((m) => m[key] === val);
    return r.reduce((a, m) => a + m.revpar_lift_true, 0) / r.length; };
  const chart = (x, name, key, values, labels) => s.addChart(pres.charts.BAR,
    [{ name, labels, values: values.map((v) => avg(key, v)) }],
    chartBase({ x, y: 1.25, w: 3.9, h: 3.6, title: name, dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 5, chartColors: [HEX.accent1] }));
  chart(0.6, "By demand model", "demand_model", Object.keys(NAMES), Object.values(NAMES));
  chart(4.7, "By bid-price method", "bid_prices", ["RLP", "DLP"], ["RLP", "DLP"]);
  chart(8.8, "By pricing model", "pricing", ["NLP", "QP"], ["NLP", "QP"]);
  text(s, "Average RevPAR lift on true demand, %", 0.6, 4.95, 12.1, 0.35, { fontSize: 12, color: C.accent4 });
  bullets(s, [
    "The demand model matters most of the three: the neural net leads, XGBoost trails and overstates its own gain the most",
    "DLP averages slightly above RLP here, so RLP is chosen for realistic bid prices rather than a higher measured lift",
    "QP and NLP earn similar revenue; QP trades a lower ADR for more occupancy",
  ], 0.6, 5.4, 12.1, 1.5, { fontSize: 15 });
});

add("Models and comparisons", "GPU against CPU", (s) => {
  const tasks = [["monte_carlo", "Monte Carlo"], ["randomized_lp", "Randomised LP"], ["pricing_nlp", "Pricing NLP"], ["xgboost_training", "XGBoost training"]];
  const get = (t, h) => bench.results.find((r) => r.task === t && r.horizon_days === h);
  const hs = [30, 90, 365];
  s.addChart(pres.charts.BAR, hs.map((h) => ({ name: `${h} days`, labels: tasks.map((t) => t[1]), values: tasks.map((t) => get(t[0], h).speedup) })),
    chartBase({ x: 0.6, y: 1.2, w: 12.1, h: 3.3, title: "GPU speedup over CPU (above 1 means GPU is faster)", showLegend: true,
      legendPos: "r", dataLabelFormatCode: '0.0"×"', chartColors: ["9CCFC8", HEX.accent1, "134E4A"] }));
  table(s, [["Seconds, CPU / GPU", ...hs.map((h) => `${h} days`)],
    ...tasks.map((t) => [t[1], ...hs.map((h) => `${f(get(t[0], h).cpu_seconds, 2)} / ${f(get(t[0], h).gpu_seconds, 2)}`)])],
  0.6, 4.7, 12.1, { colW: [3.4, 2.9, 2.9, 2.9], fontSize: 12, rowH: 0.33, firstBold: true });
  text(s, `CPU has ${bench.cpu_threads} threads. Randomised LP CPU time is extrapolated from 25 of 500 scenarios on a single process.`,
    0.6, 6.55, 12.1, 0.35, { fontSize: 12, color: C.accent4 });
});

// ---- scenarios
divider("Scenarios in the app", "Scenarios in the app", "A revenue manager's day, told with screenshots of the command center");

function scene(heading, file, alt, parts, layout = "side") {
  add("Scenarios in the app", heading, (s) => {
    const labels = ["Situation", "What the screen shows", "Decision"];
    if (layout === "side") {
      picture(s, file, 0.6, 1.3, 8.6, 5.55, alt);
      parts.forEach((p, i) => {
        const y = 1.3 + i * 1.88;
        box(s, 9.5, y, 3.25, 1.75, i === 2 ? "FDF0DC" : C.background2);
        text(s, labels[i], 9.68, y + 0.1, 2.9, 0.3, { fontSize: 14, bold: true, color: C.accent1 });
        text(s, p, 9.68, y + 0.43, 2.9, 1.28, { fontSize: 12 });
      });
    } else {
      const im = picture(s, file, 0.6, 1.3, 12.1, 3.95, alt);
      const top = Math.max(1.3 + im.h + 0.25, 5.3);
      parts.forEach((p, i) => {
        const x = 0.6 + i * 4.1;
        box(s, x, top, 3.9, 6.9 - top, i === 2 ? "FDF0DC" : C.background2);
        text(s, labels[i], x + 0.2, top + 0.12, 3.5, 0.3, { fontSize: 14, bold: true, color: C.accent1 });
        text(s, p, x + 0.2, top + 0.46, 3.5, 6.9 - top - 0.55, { fontSize: 13 });
      });
    }
  });
}
scene("Scene 1: The morning check", "app_executive.png", "Executive tab with RevPAR, ADR, occupancy and daily revenue",
  ["The manager runs the pipeline and wants one view of the next 90 days.",
    "RevPAR 161.31 (+4.0%), ADR 182.60 (−1.1%), occupancy 88.3%. Optimised revenue pulls ahead on peak dates.",
    "Gain comes from occupancy and from the peaks. Look at those dates next."]);
scene("Scene 2: Understanding the guests", "app_elasticity.png", "Elasticity lab with demand curves, model leaderboard and elasticity heatmap",
  ["Which guests can take a price rise?",
    "OTA guests react most (elasticity up to 2.7), corporate guests least (about 1). The leaderboard shows the neural net most accurate.",
    "Protect corporate and direct rates on busy nights; use price to attract OTA demand on quiet ones."]);
scene("Scene 3: Finding the scarce nights", "app_network.png", "Network RM tab with bid price heatmap and stay control matrix",
  ["Where is capacity tight?",
    "Dark columns are high bid prices around the peak dates. The stay matrix shows a few short corporate stays closed around 16 January.",
    "Close those stays on peak arrivals and keep the rooms for higher value."]);
scene("Scene 4: Setting the rates", "app_pricing.png", "Pricing tab with nightly rate by room type",
  ["Rates for every night and room type must respect the price ladder.",
    "Standard, deluxe, suite and executive rates stay in order on all 90 days and rise together on peaks.",
    "Publish the rates. Review the soft-rule breaches listed under diagnostics."], "below");
scene("Scene 5: A quiet-night request is accepted", "booking_accept.png", "Booking simulator showing an ACCEPT decision",
  ["A direct guest asks for 2 nights from 23 February 2027 and takes our rate.",
    "Stay value 246.68 against a hurdle of 22.43, with 125 rooms free.", "ACCEPT at 123.34 per night."], "below");
scene("Scene 6: A low offer on a busy night is upsold", "booking_upsell.png", "Booking simulator showing an UPSELL decision",
  ["A corporate guest offers 157.16 for a standard room on 16 January 2027.",
    "The hurdle is 196.45, so the standard room fails. A deluxe room at 306.26 clears its own hurdle of 259.03.",
    "UPSELL to deluxe. The guest may refuse; acceptance of an upsell is not modelled."], "below");
scene("Scene 7: No room type qualifies", "booking_fence.png", "Booking simulator showing a FENCE decision",
  ["An executive room request at 379.94 for the same night.",
    "The hurdle is 474.92 and there is no higher room type to offer.", "FENCE: decline and keep the 10 free rooms for higher value."], "below");

add("Scenarios in the app", "Scene 8: How much to overbook", (s) => {
  picture(s, "overbooking_0.png", 0.6, 1.3, 6.0, 1.7, "Overbooking simulator at 0 percent");
  picture(s, "overbooking_20.png", 6.75, 1.3, 6.0, 1.7, "Overbooking simulator at 20 percent");
  const o = study.scenarios.overbooking;
  table(s, [["Buffer limit", "Expected revenue", "Mean bid price"], ...o.map((r) => [`${f(r.pct * 100, 0)}%`, f(r.revenue, 0), f(r.mean_bid, 2)])],
    0.6, 3.35, 7.0, { colW: [2.2, 2.6, 2.2], fontSize: 14, rowH: 0.45, firstBold: true, highlight: [2] });
  box(s, 7.9, 3.35, 4.8, 3.3, "FDF0DC");
  text(s, "Reading it", 8.15, 3.55, 4.3, 0.35, { fontSize: 16, bold: true, color: C.accent1 });
  text(s, `Going from no overbooking to 10% adds ${f(o[1].revenue - o[0].revenue, 0)} of expected revenue. Going on to 20% adds only ${f(o[2].revenue - o[1].revenue, 0)}.\n\nThe cost of turning away a confirmed guest is not in this model, so 10% is the sensible default.`,
    8.15, 4.0, 4.3, 2.5);
});

add("Scenarios in the app", "Scene 9: Testing a business rule", (s) => {
  const im = picture(s, "guardrail_relaxed.png", 0.6, 1.3, 7.6, 5.0, "Guardrail sandbox with the day-over-day limit raised to 150");
  const sm = study.scenarios.smoothing;
  text(s, "What if nightly rates may change more?", 8.5, 1.3, 4.2, 0.4, { fontSize: 16, bold: true, color: C.text2 });
  table(s, [["Daily limit", "RevPAR lift", "Breaching cells"], ...sm.map((r) => [r.delta, `${sign(r.revpar_lift)}%`, r.smoothing_cells])],
    8.5, 1.85, 4.2, { colW: [1.4, 1.4, 1.4], fontSize: 13, rowH: 0.42, firstBold: true, highlight: [2] });
  box(s, 8.5, 3.85, 4.2, 2.45, "FDF0DC");
  text(s, "This rule is the largest single lever tested. A loose limit earns more but guests see sharper price jumps: a brand decision, not a mathematical one.\n\nThe sandbox never changes the published files.",
    8.7, 4.05, 3.8, 2.1, { fontSize: 13 });
});

// ---- wrap-up
add("Wrap-up", "Limitations and next steps", (s) => {
  table(s, [["Limitation today", "Next step"],
    ["All data is synthetic", "Load real PMS and OTA history, then back-test before any live use"],
    ["Soft rules can be broken (smoothing most often)", "Agree which rules are hard, or raise their penalties"],
    ["Guest reaction to an upsell is not modelled", "Add an acceptance probability to the booking decision"],
    ["Walk cost of overbooking is not in the objective", "Add it, then optimise the buffer"],
    ["API has no authentication (local machine only)", "Add authentication before exposing it on a network"],
    ["Dockerfile written but not built or tested", "Build and test the container"],
    ["GPU slower than CPU for small problems", "Choose CPU or GPU by problem size"],
  ], 0.6, 1.3, 12.1, { colW: [5.4, 6.7], fontSize: 15, rowH: 0.55 });
});

// ---- appendix
divider("Appendix", "Appendix", "Formulas, data assumptions, detailed results, API and how to run");

add("Appendix", "A1: Key formulas", (s) => {
  table(s, [["Quantity", "Formula"],
    ["Demand, constant elasticity", "D(p) = d₀ × (p / p₀) ^ (−ε)"],
    ["Demand, linearised (QP)", "D(p) = d₀ (1 + ε) − (d₀ ε / p₀) × p, never below zero"],
    ["Network LP", "maximise revenue × bookings, subject to room-nights ≤ capacity + overbooking and bookings ≤ demand"],
    ["Hurdle for a stay", "sum of bid prices over its nights"],
    ["Pricing objective", "maximise Σ (p − bid price) × D(p) − penalties on soft rules"],
    ["ADR", "room revenue ÷ rooms sold"],
    ["Occupancy", "rooms sold ÷ rooms available"],
    ["RevPAR", "room revenue ÷ rooms available = ADR × occupancy"],
    ["WAPE", "Σ |actual − forecast| ÷ Σ actual"],
    ["RMSE", "square root of the mean squared error"],
  ], 0.6, 1.3, 12.1, { colW: [3.3, 8.8], fontSize: 14, rowH: 0.45, firstBold: true });
});

add("Appendix", "A2: Data and business-rule assumptions", (s) => {
  table(s, [["Room type", "Rooms", "Base rate", "Min", "Max"], ["STD standard", 120, 150, 90, 340], ["DLX deluxe", 80, 195, 120, 420],
    ["STE suite", 30, 280, 190, 600], ["EXEC executive", 16, 350, 240, 760]],
  0.6, 1.3, 6.0, { colW: [2.4, 0.9, 1.1, 0.8, 0.8], fontSize: 13, rowH: 0.4, firstBold: true });
  table(s, [["Segment", "Share", "True elasticity", "Cancel rate"], ["Direct (BAR)", "45%", 1.8, "9%"], ["OTA retail", "35%", 2.4, "18%"],
    ["Corporate", "20%", 1.3, "5%"]], 6.8, 1.3, 5.9, { colW: [2.0, 1.1, 1.6, 1.2], fontSize: 13, rowH: 0.4, firstBold: true });
  table(s, [["Rule", "Setting", "Type"], ["Minimum gap between room types", "30 / 60 / 45", "hard"], ["OTA rate not below direct", "always", "hard"],
    ["Corporate rate at most 95% of direct", "always", "hard"], ["Rate within min and max", "per room type", "hard"],
    ["Capacity plus overbooking (up to 10%)", "penalty 5,000", "soft"], ["Within 85% to 125% of competitor", "penalty 150", "soft"],
    ["Day-over-day change up to 40", "penalty 120", "soft"]], 0.6, 3.6, 12.1, { colW: [5.6, 4.0, 2.5], fontSize: 13, rowH: 0.37 });
  text(s, "History 365 days from 15 December 2025; forecast horizon 90 days; random seed 42.", 0.6, 6.7, 12.1, 0.3, { fontSize: 12, color: C.accent4 });
});

add("Appendix", "A3: Elasticity by room type and segment", (s) => {
  table(s, [["Room", "Segment", "True", "Neural net", "DML", "DML std. error", "Naive"],
    ...kpi.elasticity.map((r) => [r.room_type, r.segment, f(r.true_elasticity, 2), f(r.nn_elasticity, 2), f(r.dml_elasticity, 2),
      f(r.dml_std_error, 2), f(r.naive_elasticity, 2)])], 0.6, 1.25, 12.1,
  { colW: [1.2, 3.3, 1.4, 1.6, 1.4, 1.8, 1.4], fontSize: 12, rowH: 0.36 });
  text(s, "A negative naive value means the regression concludes that higher prices bring more guests.", 0.6, 6.25, 12.1, 0.4, { fontSize: 13, color: C.accent4 });
});

add("Appendix", "A4: API endpoints", (s) => {
  picture(s, "app_swagger.png", 0.6, 1.3, 12.1, 5.55, "Swagger page listing the twelve API endpoints");
});

add("Appendix", "A5: How to run and what it writes", (s) => {
  table(s, [["Command (from the project folder, in opt_gpu_env)", "Purpose"],
    ["python scripts/run_e2e_pipeline.py", "run the whole flow and write outputs/"],
    ["python scripts/benchmark_gpu_vs_cpu.py", "30, 90 and 365 day timing"],
    ["python api/app.py", "API and Swagger at http://127.0.0.1:5000/apidocs/"],
    ["streamlit run ui/streamlit_app.py", "app at http://127.0.0.1:8501"],
    ["pytest -q", "tests"],
    ["python scripts/verify_playwright.py", "browser check and screenshots"],
    ["python presentation/model_study.py", "measurements used in this deck"],
  ], 0.6, 1.3, 12.1, { colW: [6.0, 6.1], fontSize: 14, rowH: 0.42 });
  table(s, [["Folder in outputs/", "Contents"], ["plots/", "8 static charts"], ["interactive_graphs/", "3 interactive HTML graphs"],
    ["deliverables/", "rates, bid prices, stay controls, KPI and flow JSON, models"], ["screenshots/", "app and API screenshots"]],
  0.6, 4.9, 12.1, { colW: [3.0, 9.1], fontSize: 13, rowH: 0.37 });
});

// ---- glossary
divider("Glossary", "Glossary", "Abbreviations, meanings and plain-language definitions of the key terms");

function glossary(heading, head, rows, colW, rowH = 0.38, fontSize = 13) {
  add("Glossary", heading, (s) => table(s, [head, ...rows], 0.6, 1.25, 12.1, { colW, rowH, fontSize, firstBold: true }));
}
const AB = ["Abbreviation", "Stands for", "Meaning here"], ABW = [2.0, 3.9, 6.2];
glossary("Abbreviations: hotel and revenue terms", AB, [
  ["RM / RMS", "Revenue Management (System)", "deciding price and availability to earn more from fixed capacity"],
  ["ADR", "Average Daily Rate", "average price of a sold room"], ["RevPAR", "Revenue Per Available Room", "revenue spread over all rooms, sold or not"],
  ["KPI", "Key Performance Indicator", "a headline measure"], ["LOS", "Length Of Stay", "number of nights in a booking"],
  ["BAR", "Best Available Rate", "the public direct rate"], ["OTA", "Online Travel Agency", "third-party booking site"],
  ["PMS", "Property Management System", "the hotel's reservation system"], ["STD / DLX", "Standard / Deluxe", "room types, lowest first"],
  ["STE / EXEC", "Suite / Executive", "room types, highest last"],
], ABW, 0.42, 14);
glossary("Abbreviations: models and optimisation", AB, [
  ["ML", "Machine Learning", "models learned from data"], ["NN", "Neural Network", "the PyTorch demand model"],
  ["DML", "Double Machine Learning", "estimates cause and effect of price"], ["LP", "Linear Program", "optimisation with linear rules"],
  ["DLP", "Deterministic Linear Program", "network LP using mean demand"], ["RLP", "Randomised Linear Program", "LP averaged over random scenarios"],
  ["MILP", "Mixed-Integer Linear Program", "LP with whole-number decisions"], ["QP", "Quadratic Program", "pricing with straight-line demand"],
  ["NLP", "Non-Linear Program", "pricing with curved demand"], ["PDHG", "Primal-Dual Hybrid Gradient", "GPU-friendly LP method"],
  ["WAPE / RMSE", "Weighted Absolute % Error / Root Mean Squared Error", "forecast error measures, lower is better"],
], ABW, 0.4, 13);
glossary("Abbreviations: technology", AB, [
  ["GPU / CPU", "Graphics / Central Processing Unit", "the two kinds of processor compared"], ["CUDA", "Compute Unified Device Architecture", "NVIDIA's GPU programming platform"],
  ["cuOpt", "NVIDIA cuOpt", "GPU optimisation solver"], ["cuPDLPx", "CUDA PDLP solver", "GPU first-order LP solver"],
  ["CuPy / cuDF", "GPU array / GPU DataFrame libraries", "data generation"], ["HiGHS / OSQP", "open-source solvers", "CPU reference answers"],
  ["XGBoost", "Extreme Gradient Boosting", "tree-based demand model"], ["API / REST", "Application Programming Interface", "how other programs call the system"],
  ["UI", "User Interface", "the Streamlit app"], ["JSON / CSV", "data file formats", "deliverables"],
], ABW, 0.42, 14);
const TM = ["Term", "Definition"], TMW = [2.9, 9.2];
glossary("Domain terms: demand and capacity", TM, [
  ["Perishable inventory", "Stock that loses all value if unsold by a date, such as a room for tonight."],
  ["Unconstrained demand", "How many rooms guests would book if the hotel never ran out."],
  ["Price elasticity", "Percentage fall in demand for a 1% price rise. Above 1 means guests are price-sensitive."],
  ["Segment", "A group of guests who behave alike: direct, online agency or corporate."],
  ["Lead time", "Days between booking and arrival."],
  ["Compression night", "A night when demand is far above normal, often because of an event."],
  ["Displacement", "Turning away a richer booking because a cheaper one took the room."],
  ["Occupancy", "Share of available rooms that are sold."],
  ["Competitor set / rate shopping", "Comparable hotels, and the collection of their published rates."],
], TMW, 0.5, 14);
glossary("Domain terms: controls and pricing", TM, [
  ["Bid price", "The value of one more room-night. A booking should earn at least the bid prices of its nights."],
  ["Hurdle rate", "Minimum total a stay must bring to be accepted: the sum of its bid prices."],
  ["Length-of-stay control", "Opening or closing a stay length on an arrival date."],
  ["Overbooking", "Selling more rooms than exist, expecting some cancellations."],
  ["Upsell", "Offering a higher room type when the requested one does not qualify."],
  ["Fence", "A rule that keeps a low rate from being used; here, declining the request."],
  ["Rate parity", "Online agencies should not sell below the hotel's own direct rate."],
  ["Price ladder", "Higher room types always cost more, by at least a set gap."],
  ["Hard / soft rule", "A hard rule is never broken. A soft rule may be broken at a penalty."],
], TMW, 0.5, 14);

// ---------------------------------------------------------------- write
async function main() {
  let current = null;
  for (const sl of slides) {
    if (sl.section !== current) pres.addSection({ title: (current = sl.section) });
    const s = pres.addSlide({ masterName: sl.master, sectionTitle: sl.section });
    s.addText(sl.name, { placeholder: "title" });
    sl.build(s);
  }
  await pres.writeFile({ fileName: OUT });
  if (process.argv[2]) {
    const { applyTheme } = require(path.join(process.argv[2], "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log(`${slides.length} slides -> ${OUT}`);
}
main();
