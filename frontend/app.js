/* QuantAlgo Terminal — vanilla SPA. Charts are hand-drawn inline SVG (no deps,
   works offline). The signature view is the RAW-vs-META equity overlay whose
   divergence is shaded amber: the "is the meta layer earning its keep" picture. */
"use strict";

// ---- formatting -----------------------------------------------------------
const nil = "—";
const isNum = (x) => typeof x === "number" && isFinite(x);
const pct = (x, d = 1) => (isNum(x) ? (x >= 0 ? "+" : "") + (x * 100).toFixed(d) + "%" : nil);
const money = (x) => (isNum(x) ? (x < 0 ? "-$" : "$") + Math.abs(x).toLocaleString(undefined, { maximumFractionDigits: 0 }) : nil);
const num = (x, d = 2) => (isNum(x) ? x.toFixed(d) : nil);
const sign = (x) => (isNum(x) ? (x > 0 ? "pos" : x < 0 ? "neg" : "") : "");
const tsUTC = (ms) => (isNum(ms) ? new Date(ms).toISOString().replace("T", " ").slice(0, 16) : nil);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(path + " -> " + r.status);
  return r.json();
}

// ---- SVG chart primitives -------------------------------------------------
// Charts are drawn 1:1 into their container's real pixel width so the SVG
// coordinate system is never stretched — that keeps axis text crisp at any
// panel size (see mountCharts/fitCharts below). W defaults are only fallbacks.
const PAD = { l: 52, r: 16, t: 14, b: 24 };

// Deferred-chart registry: a view emits chart(build) placeholders, then
// mountCharts() measures each and renders at the true width. Re-fit on resize.
let _cid = 0;
const _builders = {};
function chart(build) {
  const id = "chart-" + ++_cid;
  _builders[id] = build;
  return `<div class="chart-box" id="${id}"></div>`;
}
function fitCharts(root) {
  (root || document).querySelectorAll(".chart-box").forEach((box) => {
    const b = _builders[box.id];
    if (!b) return;
    const w = Math.max(Math.round(box.clientWidth) || 820, 260);
    box.innerHTML = b(w);
  });
}

function alignSeries(a, b) {
  const dates = [...new Set([...a.map((p) => p[0]), ...b.map((p) => p[0])])].sort();
  const ff = (pts) => { const m = new Map(pts); let last = null; return dates.map((d) => { if (m.has(d)) last = m.get(d); return last; }); };
  return { dates, a: ff(a), b: ff(b) };
}

function equityOverlay(rawPts, metaPts, W = 820, H = 260) {
  if (!rawPts.length || !metaPts.length) return `<div class="loading">No equity data</div>`;
  const { dates, a: raw, b: meta } = alignSeries(rawPts, metaPts);
  const vals = [...raw, ...meta].filter(isNum);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
  const n = dates.length;
  const x = (i) => PAD.l + (i / Math.max(n - 1, 1)) * (W - PAD.l - PAD.r);
  const y = (v) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
  const line = (arr) => arr.map((v, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1)).join(" ");
  // Fill between meta (top) and raw: meta forward then raw backward.
  const poly = "M" + meta.map((v, i) => x(i).toFixed(1) + " " + y(v).toFixed(1)).join(" L ")
    + " L " + raw.map((v, i) => x(i).toFixed(1) + " " + y(v).toFixed(1)).reverse().join(" L ") + " Z";
  // gridlines + y labels
  let grid = "";
  for (let k = 0; k <= 4; k++) {
    const v = lo + (k / 4) * (hi - lo), yy = y(v);
    grid += `<line class="gridline" x1="${PAD.l}" y1="${yy}" x2="${W - PAD.r}" y2="${yy}"/>`;
    grid += `<text class="axis" x="${PAD.l - 8}" y="${yy + 3}" text-anchor="end">${money(v)}</text>`;
  }
  let xlab = "";
  for (let k = 0; k < n; k += Math.max(1, Math.floor(n / 6))) {
    xlab += `<text class="axis" x="${x(k)}" y="${H - 6}" text-anchor="middle">${dates[k].slice(2)}</text>`;
  }
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" class="chart">
    ${grid}${xlab}
    <path d="${poly}" fill="var(--amber-dim)" stroke="none"/>
    <path d="${line(raw)}" fill="none" stroke="var(--txt-faint)" stroke-width="1.5"/>
    <path d="${line(meta)}" fill="none" stroke="var(--amber)" stroke-width="2"/>
  </svg>`;
}

function equitySingle(pts, W = 820, H = 200) {
  // Single equity line (live paper account). pts: [[date, value], ...]
  if (!pts.length) return `<div class="loading">No paper trades yet</div>`;
  const dates = pts.map((p) => p[0]);
  const vals = pts.map((p) => p[1]).filter(isNum);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.08 || 1; lo -= pad; hi += pad;
  const n = dates.length;
  const x = (i) => PAD.l + (i / Math.max(n - 1, 1)) * (W - PAD.l - PAD.r);
  const y = (v) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
  const line = pts.map((p, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(p[1]).toFixed(1)).join(" ");
  let grid = "";
  for (let k = 0; k <= 3; k++) { const v = lo + (k / 3) * (hi - lo), yy = y(v);
    grid += `<line class="gridline" x1="${PAD.l}" y1="${yy}" x2="${W - PAD.r}" y2="${yy}"/><text class="axis" x="${PAD.l - 8}" y="${yy + 3}" text-anchor="end">${money(v)}</text>`; }
  let xlab = "";
  for (let k = 0; k < n; k += Math.max(1, Math.floor(n / 6))) xlab += `<text class="axis" x="${x(k)}" y="${H - 6}" text-anchor="middle">${dates[k].slice(2)}</text>`;
  const up = vals.length && vals[vals.length - 1] >= vals[0];
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" class="chart">${grid}${xlab}
    <path d="${line}" fill="none" stroke="${up ? "var(--pos)" : "var(--neg)"}" stroke-width="2"/></svg>`;
}

function livePaperPanel(lp) {
  if (!lp || !lp.has_data) {
    return `<div class="panel" style="margin-top:14px"><div class="panel-title">Live paper account</div>
      <div class="loading">No paper trades yet — start the scheduler and hit <b>Resume trading</b> in the System view.</div></div>`;
  }
  const posRows = (lp.open_positions || []).map((p) => `<tr>
      <td>${esc(p.strategy_id)}</td><td>${esc(p.symbol)}</td>
      <td><span class="tag ${p.side === 1 ? "long" : "short"}">${p.side === 1 ? "LONG" : "SHORT"}</span></td>
      <td class="mono">${money(p.size_usd)}</td>
      <td class="mono dim">${tsUTC(p.entry_ts)}</td>
      <td class="mono">${isNum(p.entry_price) ? p.entry_price : nil}</td>
      <td class="mono">${isNum(p.meta_proba) ? p.meta_proba.toFixed(3) : nil}</td></tr>`).join("");
  return `<div class="panel" style="margin-top:14px">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
      <span class="panel-title" style="margin:0">Live paper account · realized equity</span>
      <span class="dim" style="font-size:11px">actual scheduler-driven paper trades (not backtest)</span>
    </div>
    <div class="grid cols-4" style="margin-bottom:10px">
      ${tile("Equity", money(lp.current_equity), sign(lp.realized_pnl), "start " + money(lp.starting_equity))}
      ${tile("Realized P&L", money(lp.realized_pnl), sign(lp.realized_pnl), pct(lp.return_pct))}
      ${tile("Closed trades", (lp.n_closed ?? 0).toLocaleString(), "", "")}
      ${tile("Open positions", (lp.n_open ?? 0).toLocaleString(), "", "")}
    </div>
    ${chart((w) => equitySingle(lp.equity || [], w))}
    ${posRows ? `<table style="margin-top:12px"><thead><tr><th>Strategy</th><th>Symbol</th><th>Side</th><th>Size</th><th>Entry (UTC)</th><th>Entry px</th><th>Meta p</th></tr></thead><tbody>${posRows}</tbody></table>` : ""}
  </div>`;
}

function multiLine(labels, seriesList, W = 820, H = 260) {
  // seriesList: [{name,color,vals:[0..1 or null]}]
  const all = seriesList.flatMap((s) => s.vals).filter(isNum);
  if (!all.length) return `<div class="loading">No data</div>`;
  let lo = Math.min(...all, 0), hi = Math.max(...all, 1);
  const n = labels.length;
  const x = (i) => PAD.l + (i / Math.max(n - 1, 1)) * (W - PAD.l - PAD.r);
  const y = (v) => PAD.t + (1 - (v - lo) / (hi - lo)) * (H - PAD.t - PAD.b);
  let grid = "";
  for (let k = 0; k <= 4; k++) { const v = lo + (k / 4) * (hi - lo), yy = y(v);
    grid += `<line class="gridline" x1="${PAD.l}" y1="${yy}" x2="${W - PAD.r}" y2="${yy}"/><text class="axis" x="${PAD.l - 8}" y="${yy + 3}" text-anchor="end">${v.toFixed(2)}</text>`; }
  let xlab = "";
  for (let k = 0; k < n; k += Math.max(1, Math.floor(n / 8))) xlab += `<text class="axis" x="${x(k)}" y="${H - 6}" text-anchor="middle">${labels[k]}</text>`;
  const paths = seriesList.map((s) => {
    let d = "", started = false;
    s.vals.forEach((v, i) => { if (!isNum(v)) { started = false; return; } d += (started ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1) + " "; started = true; });
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="1.8"/>`;
  }).join("");
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" class="chart">${grid}${xlab}${paths}</svg>`;
}

function calibrationChart(points, W = 820, H = 260) {
  if (!points.length) return `<div class="loading">No predictions</div>`;
  const x = (v) => PAD.l + v * (W - PAD.l - PAD.r);
  const y = (v) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);
  const diag = `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="var(--txt-faint)" stroke-dasharray="4 4"/>`;
  let grid = "";
  for (let k = 0; k <= 4; k++) { const g = k / 4;
    grid += `<text class="axis" x="${PAD.l - 8}" y="${y(g) + 3}" text-anchor="end">${g.toFixed(2)}</text>`;
    grid += `<text class="axis" x="${x(g)}" y="${H - 6}" text-anchor="middle">${g.toFixed(2)}</text>`; }
  const maxN = Math.max(...points.map((p) => p.n));
  const dots = points.filter((p) => isNum(p.pred) && isNum(p.actual)).map((p) => {
    const r = 3 + 7 * Math.sqrt(p.n / maxN);
    return `<circle cx="${x(p.pred)}" cy="${y(p.actual)}" r="${r}" fill="var(--amber)" fill-opacity="0.55" stroke="var(--amber)"/>`;
  }).join("");
  const conn = "M" + points.filter((p) => isNum(p.pred)).map((p) => x(p.pred).toFixed(1) + " " + y(p.actual).toFixed(1)).join(" L ");
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" class="chart">${grid}${diag}<path d="${conn}" fill="none" stroke="var(--amber)" stroke-width="1" stroke-opacity="0.4"/>${dots}
    <text class="axis" x="${W / 2}" y="${H - 0}" text-anchor="middle">predicted probability</text></svg>`;
}

// ---- tiles / bits ---------------------------------------------------------
const tile = (k, v, vClass, d) => `<div class="tile"><div class="k">${k}</div><div class="v num ${vClass || ""}">${v}</div><div class="d">${d || ""}</div></div>`;

function edgeChip(dReturn, dSharpe) {
  return `<span class="edge"><span class="lbl">Meta edge</span>
    <span class="num ${sign(dReturn)}">${pct(dReturn)}</span>
    <span class="dim">return</span>
    <span class="num ${sign(dSharpe)}">${(dSharpe >= 0 ? "+" : "") + num(dSharpe)}</span>
    <span class="dim">Sharpe</span></span>`;
}

// ---- views ----------------------------------------------------------------
async function renderOverview() {
  const el = document.getElementById("view-overview");
  const d = await api("/api/overview");
  if (!d.has_data) { el.innerHTML = `<div class="panel"><div class="loading">No backtest data yet. Run train_meta_model.py then backtest_pipeline.py.</div></div>`; return; }
  // Hero = the deployable causal risk-parity portfolio (falls back to operating).
  const rm = d.raw.metrics;
  const hero = d.risk_parity || { metrics: d.meta.metrics, equity: d.meta.equity, weights: null };
  const hm = hero.metrics;
  const dRet = (hm.total_return ?? 0) - raw0(rm.total_return);
  const dSh = (hm.sharpe ?? 0) - (rm.sharpe ?? 0);
  const weights = hero.weights
    ? Object.entries(hero.weights).map(([k, v]) => `${esc(k)} <span class="amber">${pct(v).replace("+", "")}</span>`).join(" · ")
    : "";
  // topbar
  document.getElementById("tb-pnl").innerHTML = `<span class="${sign(hm.total_return)}">${pct(hm.total_return)}</span>`;
  document.getElementById("tb-sharpe").textContent = num(hm.sharpe);

  el.innerHTML = `
    <div class="view-head"><h1>Portfolio Overview</h1><span class="sub">out-of-sample · net of costs · start ${money(d.starting_equity)}${d.long_only ? " · long-only" : ""}</span></div>
    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">
        <div class="legend"><span class="panel-title" style="margin:0">Equity · deployable portfolio</span>
          <span class="item"><span class="swatch raw"></span>Take every signal</span>
          <span class="item"><span class="swatch meta"></span>Risk-parity portfolio</span></div>
        ${edgeChip(dRet, dSh)}
      </div>
      ${chart((w) => equityOverlay(d.raw.equity, hero.equity, w))}
      ${weights ? `<div class="dim" style="margin-top:10px;font-size:11px">current weights &nbsp; ${weights}</div>` : ""}
    </div>
    <div class="grid cols-4" style="margin-top:14px">
      ${tile("Total return", pct(hm.total_return), sign(hm.total_return), "vs take-all " + pct(rm.total_return))}
      ${tile("Sharpe", num(hm.sharpe), sign(hm.sharpe), "Sortino " + num(hm.sortino))}
      ${tile("Max drawdown", pct(hm.max_drawdown), "neg", "take-all " + pct(rm.max_drawdown))}
      ${tile("CAGR", pct(hm.cagr), sign(hm.cagr), (hm.n_trades ?? 0).toLocaleString() + " trades · " + d.open_positions.length + " open")}
    </div>
    ${livePaperPanel(d.live_paper)}
    <div class="panel" style="margin-top:14px">
      <div class="panel-title">System</div>
      <div style="display:flex;gap:24px;align-items:center">
        <span><span class="livedot ${d.health.status}"></span>${d.health.status.toUpperCase()}</span>
        <span class="dim">data ${isNum(d.health.max_bars_late) ? d.health.max_bars_late.toFixed(0) + " bars late" : "—"}</span>
        <span class="dim">${d.health.n_critical} critical · ${d.health.n_recent_alerts} recent alerts</span>
        <span class="dim">${d.health.n_models} model versions</span>
      </div>
    </div>`;
  fitCharts(el);
}
const raw0 = (x) => (isNum(x) ? x : 0);

async function renderStrategies() {
  const el = document.getElementById("view-strategies");
  const d = await api("/api/strategies");
  const rows = d.strategies.map((s) => {
    if (!s.has_model) return `<tr><td>${esc(s.id)}</td><td class="mono">${s.n_signals.toLocaleString()}</td><td colspan="7" class="dim">no model — run train_meta_model.py</td></tr>`;
    const rm = s.raw.metrics, mm = s.meta.metrics;
    const dRet = raw0(mm.total_return) - raw0(rm.total_return);
    return `<tr>
      <td>${esc(s.id)}</td>
      <td class="mono">${s.n_signals.toLocaleString()}</td>
      <td class="mono">${s.n_taken.toLocaleString()} <span class="dim">/ ${s.n_scored.toLocaleString()}</span></td>
      <td class="mono ${sign(rm.total_return)}">${pct(rm.total_return)}</td>
      <td class="mono ${sign(mm.total_return)}">${pct(mm.total_return)}</td>
      <td class="mono">${num(rm.sharpe)}</td>
      <td class="mono ${sign(mm.sharpe)}">${num(mm.sharpe)}</td>
      <td class="mono ${sign(mm.max_drawdown)}">${pct(mm.max_drawdown)}</td>
      <td class="mono ${sign(dRet)}">${pct(dRet)}</td>
    </tr>`;
  }).join("");
  el.innerHTML = `<div class="view-head"><h1>Strategies</h1><span class="sub">raw vs meta-labeled, per primary strategy</span></div>
    <div class="panel"><table>
      <thead><tr><th>Strategy</th><th>Signals</th><th>Taken / scored</th><th>RAW ret</th><th>META ret</th><th>RAW Sh</th><th>META Sh</th><th>META maxDD</th><th>Edge</th></tr></thead>
      <tbody>${rows}</tbody></table></div>`;
}

let metaSel = null;
async function renderMeta() {
  const el = document.getElementById("view-meta");
  const list = (await api("/api/strategies")).strategies.filter((s) => s.has_model);
  if (!list.length) { el.innerHTML = `<div class="panel"><div class="loading">No trained models.</div></div>`; return; }
  if (!metaSel || !list.find((s) => s.id === metaSel)) metaSel = list[0].id;
  const chips = list.map((s) => `<span class="chip ${s.id === metaSel ? "active" : ""}" data-sid="${esc(s.id)}">${esc(s.id)}</span>`).join("");
  const d = await api("/api/meta/" + encodeURIComponent(metaSel));
  const fi = (d.feature_importance || []);
  const maxGain = Math.max(...fi.map((f) => f.gain || 0), 1);
  const bars = fi.map((f) => `<div class="bar-row"><span class="dim" title="${esc(f.feature)}">${esc(f.feature)}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${(100 * (f.gain || 0) / maxGain).toFixed(1)}%"></span></span>
      <span class="mono dim" style="text-align:right">${(f.gain || 0).toFixed(0)}</span></div>`).join("");
  const pr = d.precision_recall || [];
  const prLabels = pr.map((p) => p.month.slice(2));
  const prSeries = [
    { name: "precision", color: "var(--amber)", vals: pr.map((p) => p.precision) },
    { name: "recall", color: "var(--cyan)", vals: pr.map((p) => p.recall) },
  ];
  const prSvg = chart((w) => multiLine(prLabels, prSeries, w));
  const hist = (d.history || []).map((h) => `<tr><td>${esc(h.version)}</td><td class="mono">${tsUTC(h.trained_at)}</td>
      <td class="mono">${isNum(h.metrics.oos_auc) ? h.metrics.oos_auc.toFixed(3) : nil}</td>
      <td class="mono">${isNum(h.metrics.base_win_rate) ? pct(h.metrics.base_win_rate).replace("+", "") : nil}</td>
      <td class="mono">${h.metrics.n_samples ?? nil}</td></tr>`).join("");
  const auc = d.model && isNum(d.model.metrics.oos_auc) ? d.model.metrics.oos_auc.toFixed(3) : nil;

  el.innerHTML = `<div class="view-head"><h1>Meta-Model Diagnostics</h1><span class="sub">why the model takes or skips — OOS · AUC ${auc}</span></div>
    <div class="chips" id="meta-chips">${chips}</div>
    <div class="grid cols-2">
      <div class="panel"><div class="panel-title">Calibration · predicted vs realized win-rate</div>
        <div class="legend" style="margin-bottom:6px"><span class="item"><span class="swatch meta"></span>decile (size = #signals)</span><span class="item dim">dashed = perfect</span></div>
        ${chart((w) => calibrationChart(d.calibration || [], w))}</div>
      <div class="panel"><div class="panel-title">Precision / Recall over time</div>
        <div class="legend" style="margin-bottom:6px"><span class="item"><span class="swatch" style="background:var(--amber)"></span>precision</span><span class="item"><span class="swatch" style="background:var(--cyan)"></span>recall</span></div>
        ${prSvg}</div>
    </div>
    <div class="grid cols-2" style="margin-top:14px">
      <div class="panel"><div class="panel-title">Feature importance · gain (top 15)</div>${bars || '<div class="loading">none</div>'}</div>
      <div class="panel"><div class="panel-title">Model version history</div>
        <table><thead><tr><th>Version</th><th>Trained (UTC)</th><th>AUC</th><th>Base WR</th><th>N</th></tr></thead><tbody>${hist}</tbody></table></div>
    </div>`;
  fitCharts(el);
  document.getElementById("meta-chips").querySelectorAll(".chip").forEach((c) =>
    c.addEventListener("click", () => { metaSel = c.dataset.sid; renderMeta(); }));
}

let tradeFilter = { strategy: "", outcome: "" };
async function renderTrades() {
  const el = document.getElementById("view-trades");
  const strat = tradeFilter.strategy ? "&strategy=" + encodeURIComponent(tradeFilter.strategy) : "";
  const outc = tradeFilter.outcome ? "&outcome=" + tradeFilter.outcome : "";
  const d = await api("/api/trades?limit=300" + strat + outc);
  const strategies = (await api("/api/strategies")).strategies.map((s) => s.id);
  const chip = (lbl, key, val) => `<span class="chip ${tradeFilter[key] === val ? "active" : ""}" data-key="${key}" data-val="${esc(val)}">${esc(lbl)}</span>`;
  const chips = [chip("All", "strategy", ""), ...strategies.map((s) => chip(s, "strategy", s)),
    `<span style="width:12px"></span>`, chip("Wins", "outcome", "win"), chip("Losses", "outcome", "loss"), chip("Any", "outcome", "")].join("");
  const rows = d.trades.map((t) => `<tr>
    <td class="mono dim">${tsUTC(t.entry_ts)}</td>
    <td>${esc(t.strategy_id)}</td>
    <td>${esc(t.symbol)}</td>
    <td><span class="tag ${t.side === 1 ? "long" : "short"}">${t.side === 1 ? "LONG" : "SHORT"}</span></td>
    <td class="mono">${money(t.size_usd)}</td>
    <td class="mono">${isNum(t.meta_proba) ? t.meta_proba.toFixed(3) : nil}</td>
    <td class="mono">${isNum(t.entry_price) ? t.entry_price : nil}</td>
    <td class="mono">${isNum(t.exit_price) ? t.exit_price : nil}</td>
    <td class="mono ${sign(t.realized_pnl)}">${isNum(t.realized_pnl) ? money(t.realized_pnl) : "<span class='tag'>open</span>"}</td>
  </tr>`).join("");
  el.innerHTML = `<div class="view-head"><h1>Trade Log</h1><span class="sub">${d.trades.length} paper trades · meta-model probability at entry</span></div>
    <div class="chips" id="trade-chips">${chips}</div>
    <div class="panel"><table>
      <thead><tr><th>Entry (UTC)</th><th>Strategy</th><th>Symbol</th><th>Side</th><th>Size</th><th>Meta p</th><th>Entry</th><th>Exit</th><th>P&amp;L</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="9" class="loading">No trades match.</td></tr>'}</tbody></table></div>`;
  document.getElementById("trade-chips").querySelectorAll(".chip").forEach((c) =>
    c.addEventListener("click", () => { tradeFilter[c.dataset.key] = c.dataset.val; renderTrades(); }));
}

async function setControl(state) {
  await fetch("/api/control/" + state, { method: "POST" });
  renderSystem();
  heartbeat();
}
window.setControl = setControl;

async function renderSystem() {
  const el = document.getElementById("view-system");
  const d = await api("/api/health");
  const s = d.summary;
  let ctl = "paused";
  try { ctl = (await api("/api/control")).state; } catch {}
  const controlPanel = `
    <div class="panel" style="margin-bottom:14px">
      <div class="panel-title">Paper-trading scheduler</div>
      <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap">
        <span>state <span class="state-pill state-${ctl}">${ctl}</span></span>
        <button class="btn primary" onclick="setControl('running')" ${ctl === "running" ? "disabled" : ""}>Resume trading</button>
        <button class="btn warn" onclick="setControl('paused')" ${ctl === "paused" ? "disabled" : ""}>Pause trading</button>
        <button class="btn danger" onclick="setControl('stopped')">Stop scheduler</button>
        <span class="dim" style="font-size:11px">Pause = stop trading, stay alive · Stop = shut the process down</span>
      </div>
    </div>`;
  const series = d.series.map((x) => `<tr><td>${esc(x.symbol)}</td><td class="mono dim">${tsUTC(x.last_ts)}</td>
     <td class="mono ${isNum(x.bars_late) && x.bars_late >= 3 ? "neg" : ""}">${isNum(x.bars_late) ? x.bars_late.toFixed(0) : nil}</td></tr>`).join("");
  const alerts = d.alerts.map((a) => `<tr><td class="mono dim">${tsUTC(a.ts)}</td>
     <td><span class="tag ${a.severity === "critical" ? "short" : a.severity === "warning" ? "take" : ""}">${a.severity}</span></td>
     <td>${esc(a.source)}</td><td class="dim">${esc(a.message)}</td>
     <td class="mono">${a.delivered ? "sent" : "—"}</td></tr>`).join("");
  el.innerHTML = `<div class="view-head"><h1>System &amp; Health</h1><span class="sub">data feed, engine, alerts</span></div>
    ${controlPanel}
    <div class="grid cols-4">
      ${tile("Status", `<span class="livedot ${s.status}"></span>${s.status.toUpperCase()}`, "")}
      ${tile("Max data lag", isNum(s.max_bars_late) ? s.max_bars_late.toFixed(0) + " bars" : nil, s.max_bars_late >= 3 ? "neg" : "")}
      ${tile("Critical alerts", s.n_critical, s.n_critical > 0 ? "neg" : "pos")}
      ${tile("Model versions", s.n_models, "")}
    </div>
    <div class="grid cols-2" style="margin-top:14px">
      <div class="panel"><div class="panel-title">Data feed</div>
        <table><thead><tr><th>Symbol</th><th>Last bar (UTC)</th><th>Bars late</th></tr></thead><tbody>${series}</tbody></table></div>
      <div class="panel"><div class="panel-title">Recent alerts</div>
        <table><thead><tr><th>Time</th><th>Sev</th><th>Source</th><th>Message</th><th>Sent</th></tr></thead>
        <tbody>${alerts || '<tr><td colspan="5" class="loading">No alerts.</td></tr>'}</tbody></table></div>
    </div>`;
}

// ---- nav / boot -----------------------------------------------------------
const VIEWS = { overview: renderOverview, strategies: renderStrategies, meta: renderMeta, trades: renderTrades, system: renderSystem };

function show(view) {
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + view));
  VIEWS[view]().catch((e) => { document.getElementById("view-" + view).innerHTML = `<div class="panel"><div class="loading">Error: ${esc(e.message)}</div></div>`; });
}

document.getElementById("nav").addEventListener("click", (e) => {
  const a = e.target.closest("a"); if (a) show(a.dataset.view);
});

// Re-fit charts (1:1 to their new container width) when the window resizes.
let _resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(_resizeTimer);
  _resizeTimer = setTimeout(() => fitCharts(document.querySelector(".view.active")), 150);
});

async function heartbeat() {
  try {
    const h = (await api("/api/health")).summary;
    document.getElementById("tb-dot").className = "livedot " + h.status;
    document.getElementById("tb-status").textContent = h.status;
    document.getElementById("tb-data").textContent = isNum(h.max_bars_late) ? h.max_bars_late.toFixed(0) + " bars late" : "ok";
    const ctl = (await api("/api/control")).state;
    const el = document.getElementById("tb-sched");
    el.textContent = ctl; el.className = "v state-" + ctl; el.style.display = "inline-block";
  } catch { document.getElementById("tb-status").textContent = "offline"; document.getElementById("tb-dot").className = "livedot critical"; }
}
setInterval(() => { document.getElementById("tb-clock").textContent = new Date().toISOString().slice(11, 19); }, 1000);
setInterval(heartbeat, 30000);

show("overview");
heartbeat();
