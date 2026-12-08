/* Real-Time Fraud Detection AI — front-end logic.
   Polls /api/transaction, renders the live feed, gauge and running stats. */

const CIRC = 2 * Math.PI * 80;      // gauge circle circumference
const INTERVAL = 1100;              // ms between transactions
const MAX_ROWS = 40;                // cap the feed length

const el = (id) => document.getElementById(id);
const feed = el("feed");

const state = {
  model: "mlp",
  running: true,
  timer: null,
  stats: { n: 0, flagged: 0, tp: 0, fp: 0, fn: 0, latSum: 0 },
};

/* ---------- init ---------- */
async function init() {
  let meta;
  try {
    meta = await (await fetch("/api/meta")).json();
  } catch (e) {
    el("modelInfo").textContent = "Could not reach the server. Is it running?";
    return;
  }
  state.model = meta.default_model;

  // model toggle pills
  const tog = el("modelToggle");
  tog.innerHTML = "";
  meta.models.forEach((m) => {
    const b = document.createElement("button");
    b.textContent = m.label.replace(" (MLP)", "").replace("Neural Network", "Neural Net");
    b.dataset.id = m.id;
    if (m.id === state.model) b.classList.add("active");
    b.onclick = () => {
      state.model = m.id;
      [...tog.children].forEach((c) => c.classList.toggle("active", c.dataset.id === m.id));
      updateModelInfo(meta);
    };
    tog.appendChild(b);
  });

  el("foot").innerHTML =
    `Dataset: <b>${meta.dataset}</b> &middot; ${meta.n_rows.toLocaleString()} real transactions ` +
    `(${meta.n_fraud} fraud, ${(meta.fraud_rate * 100).toFixed(2)}%) &middot; ${meta.n_features} features per transaction.<br>` +
    `Every probability is a live prediction from the trained model on a genuine, leakage-safe transaction.`;

  updateModelInfo(meta);

  el("playBtn").onclick = togglePlay;
  el("injectBtn").onclick = () => tick("fraud");

  start();
}

function updateModelInfo(meta) {
  const thr = meta.thresholds[state.model];
  const label = meta.models.find((m) => m.id === state.model)?.label || state.model;
  el("modelInfo").innerHTML =
    `<b>${label}</b> is live. A transaction is flagged when its fraud ` +
    `probability &ge; <b>${thr}</b> (the model's max-F1 operating point).`;
}

/* ---------- loop ---------- */
function start() { state.running = true; setLive(true); schedule(); }
function schedule() {
  clearTimeout(state.timer);
  if (state.running) state.timer = setTimeout(() => tick(), INTERVAL);
}
function togglePlay() {
  state.running = !state.running;
  const b = el("playBtn");
  setLive(state.running);
  if (state.running) { b.textContent = "❚❚ Pause"; b.classList.remove("paused"); schedule(); }
  else { b.textContent = "▶ Resume"; b.classList.add("paused"); clearTimeout(state.timer); }
}
function setLive(on) {
  const d = el("liveDot");
  d.classList.toggle("off", !on);
  d.lastChild.textContent = on ? " Live" : " Paused";
}

async function tick(force) {
  try {
    const url = `/api/transaction?model=${state.model}` + (force ? `&force=${force}` : "");
    const tx = await (await fetch(url)).json();
    render(tx);
    updateStats(tx);
    updateGauge(tx);
  } catch (e) { /* ignore a dropped poll */ }
  if (!force) schedule();
}

/* ---------- rendering ---------- */
function render(tx) {
  el("emptyMsg")?.remove();
  const isFraud = tx.decision === "fraud";
  const pct = (tx.probability * 100).toFixed(1);
  const chips = Object.entries(tx.features)
    .map(([k, v]) => `<span class="chip">${k}: ${v}</span>`).join("");
  const correct = tx.correct
    ? `<div class="r-correct ok">✓ matches ground truth</div>`
    : `<div class="r-correct no">✗ vs ground truth</div>`;

  const row = document.createElement("div");
  row.className = "row " + (isFraud ? "fraud" : "safe");
  row.innerHTML = `
    <div class="r-ico ${isFraud ? "fraud" : "safe"}">${isFraud ? "⚠" : "✓"}</div>
    <div class="r-main">
      <div class="r-id">Transaction #${tx.id}</div>
      <div class="r-amt">Amount: $${tx.amount.toLocaleString(undefined,{minimumFractionDigits:2})}</div>
      <div class="chips">${chips}</div>
    </div>
    <div class="r-verdict">
      <span class="badge ${isFraud ? "fraud" : "safe"}">${isFraud ? "Fraud" : "Safe"}</span>
      <div class="r-prob">${pct}%</div>
      <div class="r-meta">${tx.latency_ms} ms</div>
      ${correct}
    </div>`;
  feed.prepend(row);
  while (feed.children.length > MAX_ROWS) feed.lastChild.remove();
}

function updateStats(tx) {
  const s = state.stats;
  s.n++;
  s.latSum += tx.latency_ms;
  const pred = tx.decision === "fraud", act = tx.actual === 1;
  if (pred) s.flagged++;
  if (pred && act) s.tp++;
  if (pred && !act) s.fp++;
  if (!pred && act) s.fn++;

  animNum("sProcessed", s.n);
  animNum("sFlagged", s.flagged);
  animNum("sCaught", s.tp);
  el("sLatency").innerHTML = (s.latSum / s.n).toFixed(1) + '<span style="font-size:.9rem">ms</span>';
}

function updateGauge(tx) {
  const p = tx.probability;
  const bar = el("gaugeBar");
  bar.style.strokeDashoffset = CIRC * (1 - p);
  const color = p >= tx.threshold ? "#f43f5e" : (p > 0.4 ? "#f59e0b" : "#10b981");
  bar.setAttribute("stroke", color);
  el("gaugeVal").textContent = (p * 100).toFixed(0) + "%";

  const v = el("gaugeVerdict");
  if (tx.decision === "fraud") { v.className = "gauge-verdict fraud"; v.textContent = "⚠ Fraud detected"; }
  else { v.className = "gauge-verdict safe"; v.textContent = "✓ Transaction cleared"; }
}

/* ---------- tiny count-up ---------- */
function animNum(id, target) {
  const node = el(id);
  const from = parseInt(node.textContent.replace(/\D/g, "")) || 0;
  if (from === target) { node.textContent = target; return; }
  const step = Math.max(1, Math.ceil(Math.abs(target - from) / 8));
  let cur = from;
  const t = setInterval(() => {
    cur += (target > cur ? step : -step);
    if ((step > 0 && cur >= target)) { cur = target; clearInterval(t); }
    node.textContent = cur;
  }, 30);
}

init();
