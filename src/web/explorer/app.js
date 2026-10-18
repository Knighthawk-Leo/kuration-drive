/* Curation Explorer: vanilla JS + Chart.js over the kdrive.webapp API (CLI runs). */
// Served standalone at / or mounted under /explorer/ by the platform: keep every URL relative.
const BASE = location.pathname.replace(/\/(index\.html)?$/, "");
// Colors come from the Ikshana tokens in styles.css, so charts follow the light/dark theme.
const tok = (name, a = 1) => `hsl(${getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim()} / ${a})`;
const C = {
  accent: tok("chart-1"), text: tok("foreground"), muted: tok("muted-foreground"), grid: tok("border"), bg: tok("card"),
  info: tok("chart-2"), warn: tok("chart-3"), danger: tok("chart-5"),
  arms: { random: tok("chart-muted"), filter_only: tok("chart-2"), balance_only: tok("chart-4"), curated: tok("chart-1"), "(whole pool)": tok("border") },
  faults: { none: tok("chart-3"), "shift_0.25s": tok("chart-2", .45), "shift_0.5s": tok("chart-2", .7), "shift_1.0s": tok("chart-2"), sign_flip: tok("chart-5"), stuck: tok("chart-4") },
};
Chart.defaults.color = C.muted;
Chart.defaults.borderColor = C.grid;
Chart.defaults.font.family = "Inter, system-ui, sans-serif";
Chart.defaults.font.size = 11.5;
Chart.defaults.plugins.legend.labels.boxWidth = 10;

const S = { runs: [], run: null, state: null, summary: null, segments: [], selected: null, fault: "none", th: null, tuned: null, charts: {} };
const $ = (sel) => document.querySelector(sel);
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (v, d = 0) => (v === null || v === undefined ? "—" : `${(100 * v).toFixed(d)}%`);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = "none"), 5000);
}
async function api(path) {
  const r = await fetch(path);
  if (!r.ok) { const body = await r.json().catch(() => ({})); throw new Error(body.detail || `${r.status} ${path}`); }
  return r.json();
}
function chart(id, cfg) {
  if (S.charts[id]) S.charts[id].destroy();
  S.charts[id] = new Chart(document.getElementById(id), cfg);
  return S.charts[id];
}
const q = (o) => new URLSearchParams(Object.fromEntries(Object.entries(o).filter(([, v]) => v !== null && v !== undefined))).toString();
// "b0c9…__2018-07-27--06-03-57__10" -> "07-27 06:03 /10"
const shortId = (id) => {
  const m = id.match(/__\d{4}-(\d\d-\d\d)--(\d\d)-(\d\d)-\d\d__(\d+)$/);
  return m ? `${m[1]} ${m[2]}:${m[3]} /${m[4]}` : id;
};
const verdictPill = (v) => `<span class="pill ${v === "CONSISTENT" ? "ok" : v === "INCONSISTENT" ? "bad" : "na"}">${v === "INCONCLUSIVE" ? "INCONCL." : v}</span>`;

/* ---------------- navigation ---------------- */
function showView(name) {
  if (!document.getElementById(`view-${name}`)) name = "overview";
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  Object.values(S.charts).forEach((c) => c.resize());
}
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => { history.replaceState(null, "", `#${b.dataset.view}`); showView(b.dataset.view); }));
showView(location.hash.slice(1));

/* ---------------- boot ---------------- */
async function init() {
  try { S.runs = await api(`${BASE}/api/runs`); } catch (e) { toast(e.message); return; }
  const sel = $("#run");
  if (!S.runs.length) { $("#run-card").innerHTML = `<div class="empty">No runs yet.<code>docker compose run --rm dev make demo</code></div>`; return; }
  sel.innerHTML = S.runs.map((r) => `<option value="${esc(r.run)}">${esc(r.run)} · ${r.segments} seg${r.video ? " · video" : ""}</option>`).join("");
  const wanted = new URLSearchParams(location.search).get("run");
  const best = S.runs.find((r) => r.run === wanted) || S.runs.find((r) => r.results.length) || S.runs[0];
  sel.value = best.run;
  sel.onchange = () => selectRun(sel.value);
  $("#state").onchange = () => { S.state = $("#state").value; loadAll(); };
  selectRun(best.run);
}
function selectRun(run) {
  S.run = run;
  const r = S.runs.find((x) => x.run === run);
  $("#state").innerHTML = r.states.map((s) => `<option>${s}</option>`).join("") || "<option>—</option>";
  S.state = r.states[0] || null;
  S.selected = null; S.fault = "none"; S.th = null;
  loadAll();
}
async function loadAll() {
  if (!S.state) { $("#run-card").innerHTML = `<div class="empty">This run has no scored windows yet.<code>python src/main.py features --run ${esc(S.run)}</code></div>`; return; }
  S.summary = await api(`${BASE}/api/${S.run}/summary?state=${S.state}`).catch(() => null);
  renderOverview();
  await Promise.all([loadSegments(), loadFaults(true), renderArms()]);
}

/* ---------------- overview ---------------- */
function renderOverview() {
  const s = S.summary;
  const r = S.runs.find((x) => x.run === S.run);
  if (!s) {
    $("#run-card").innerHTML = `<h3>${esc(S.run)}</h3><div class="empty">No summary yet.<code>python src/main.py evaluate --run ${esc(S.run)} --state ${S.state}</code></div>`;
    $("#tiles").innerHTML = ""; $("#overview-charts").innerHTML = ""; return;
  }
  const th = s.thresholds || {};
  const fc = s.flow_calibration;
  $("#run-card").innerHTML = `
    <div class="kv" style="margin:0"><span>run <b>${esc(s.run)}</b></span><span>segments <b>${s.segments}</b></span><span>routes <b>${s.routes}</b></span>
      <span>state signal <b>${s.state === "video" ? "optical flow" : "IMU gyro"}</b></span>
      <span title="tuned on clean training-pool segments only, target ${pct(th.target_far)} false alarms">τ<sub>corr</sub> <b>${fmt(th.tau_corr)}</b></span>
      <span>τ<sub>lag</sub> <b>${fmt(th.tau_lag)} s</b></span><span>baseline lag <b>${fmt(th.lag_center)} s</b></span><span>min measured <b>${th.min_measured ?? "—"}</b></span>
      ${fc ? `<span>flow band <b>${esc(fc.band_name)}</b></span><span>flow scale <b>${fmt(fc.px_per_rad, 0)} px/s per rad/s</b></span>` : ""}</div>`;
  const comp = Object.fromEntries((s.arm_composition || []).map((c) => [c.arm, c]));
  const ab = Object.fromEntries((s.steering_ab || []).map((c) => [c.arm, c]));
  const tiles = [
    ["Fault recall", pct(s.recall_all_faults), `all injected faults · ${pct(s.recall_conclusive)} of conclusive segments`],
    ["False alarms", pct(s.false_alarm_test), "held-out clean test segments"],
    fc ? ["Flow vs gyro", `r = ${fmt(fc.pooled_r_1s_means)}`, `optical-flow yaw vs IMU, ${fc.segments} segments`]
       : ["State signal", "IMU", "demo parquet has no video; flow is validated on the video runs"],
    comp.random && comp.curated ? ["Curve windows", `${fmt(comp.random.curve_pct, 1)}% → ${fmt(comp.curated.curve_pct, 1)}%`, `random → curated · faulty ${fmt(comp.random.faulty_pct, 1)}% → ${fmt(comp.curated.faulty_pct, 1)}%`] : ["Arms", "—", "run `arms`"],
  ];
  if (ab.random && ab.curated) {
    const d = 100 * (1 - ab.curated.mae_curve_deg_mean / ab.random.mae_curve_deg_mean);
    tiles.push(["Curve steering error", `${d >= 0 ? "−" : "+"}${Math.abs(d).toFixed(0)}%`, `curated vs random · ${fmt(ab.curated.mae_curve_deg_mean)}° vs ${fmt(ab.random.mae_curve_deg_mean)}° (${ab.curated.seeds} seeds)`]);
  }
  $("#tiles").innerHTML = tiles.map(([l, v, sub]) => `<div class="card stat"><div class="label">${l}</div><div class="value">${v}</div><div class="sub">${sub}</div></div>`).join("");
  const imgs = [...(s.charts || [])];
  if (fc) imgs.unshift("operator_validation.png");
  $("#overview-charts").innerHTML = imgs.map((c) => `<div class="card"><img class="chart" src="${BASE}/results/${S.run}/${c}" alt="${c}"></div>`).join("");
}

/* ---------------- segments ---------------- */
async function loadSegments() {
  const faultSel = $("#seg-fault");
  const ft = ["none", "shift_0.25s", "shift_0.5s", "shift_1.0s", "sign_flip", "stuck"];
  faultSel.innerHTML = ft.map((f) => `<option value="${f}">${f === "none" ? "clean" : f}</option>`).join("");
  faultSel.value = S.fault;
  faultSel.onchange = () => { S.fault = faultSel.value; loadSegments(); };
  const th = S.th || {};
  const data = await api(`${BASE}/api/${S.run}/segments?${q({ state: S.state, fault: S.fault, tau_corr: th.tau_corr, tau_lag: th.tau_lag, min_measured: th.min_measured })}`).catch((e) => { toast(e.message); return null; });
  if (!data) return;
  S.segments = data.segments;
  const tb = $("#seg-table tbody");
  tb.innerHTML = S.segments.map((g) => `
    <tr data-id="${esc(g.id)}" class="${g.id === S.selected ? "selected" : ""}">
      <td class="mono">${esc(shortId(g.id))}</td><td>${g.split}</td><td>${verdictPill(g.verdict)}</td>
      <td class="num">${fmt(g.median_corr)}</td><td class="num">${fmt(g.median_lag_s)}</td>
      <td class="num">${g.n_measured}/${g.n_windows}</td>
      <td>${g.poisoned_as ? `<span class="pill fault">${esc(g.poisoned_as)}</span>` : ""}</td></tr>`).join("");
  tb.querySelectorAll("tr").forEach((tr) => tr.addEventListener("click", () => selectSegment(tr.dataset.id)));
  if (!S.selected && S.segments.length) selectSegment(S.segments[0].id);
  else if (S.selected) selectSegment(S.selected);
}

async function selectSegment(id) {
  S.selected = id;
  document.querySelectorAll("#seg-table tbody tr").forEach((tr) => tr.classList.toggle("selected", tr.dataset.id === id));
  const g = S.segments.find((x) => x.id === id);
  const tr = await api(`${BASE}/api/${S.run}/segments/${encodeURIComponent(id)}/trace?${q({ state: S.state, fault: S.fault })}`).catch((e) => { toast(e.message); return null; });
  if (!tr || !g) return;
  const det = $("#seg-detail");
  det.innerHTML = `
    <div class="detail-head">
      <div><h3 style="margin:0">${esc(g.segment_id)}</h3><div class="muted" style="font-size:13px">${S.fault === "none" ? "clean logs" : `with injected <b class="accent">${esc(S.fault)}</b>`} · ${g.split} split</div></div>
      ${verdictPill(g.verdict)}
    </div>
    <div class="kv"><span>median r <b>${fmt(g.median_corr)}</b></span><span>median lag <b>${fmt(g.median_lag_s)} s</b></span><span>measured windows <b>${g.n_measured}/${g.n_windows}</b></span><span>mean speed <b>${fmt(g.mean_speed * 3.6, 0)} km/h</b></span></div>
    <div class="chart-box"><canvas id="trace-chart"></canvas></div>
    <div class="strip" id="win-strip"></div>
    <div class="legend-row"><span><i class="swatch" style="background:${C.accent}"></i>window r ≥ τ</span><span><i class="swatch" style="background:${C.danger}"></i>window r &lt; τ</span><span><i class="swatch" style="background:${C.grid}"></i>not measured (too straight)</span></div>
    <div class="frame-box" id="frame-box"></div>`;
  const ds = [
    { label: "action yaw (CAN steer × speed)", data: tr.action_yaw_deg_s, borderColor: C.accent, backgroundColor: C.accent, borderWidth: 1.6, pointRadius: 0 },
    { label: "IMU yaw (gyro)", data: tr.imu_yaw_deg_s, borderColor: C.info, backgroundColor: C.info, borderWidth: 1.2, pointRadius: 0 },
  ];
  if (tr.flow_yaw_deg_s) ds.push({ label: "optical-flow yaw (camera)", data: tr.flow_yaw_deg_s, borderColor: C.warn, backgroundColor: C.warn, borderWidth: 1.2, pointRadius: 0 });
  chart("trace-chart", {
    type: "line", data: { labels: tr.t, datasets: ds },
    options: {
      animation: false, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: { title: { display: true, text: "seconds" }, ticks: { maxTicksLimit: 12 } }, y: { title: { display: true, text: "yaw rate (°/s, + = left)" } } },
      plugins: { legend: { labels: { color: C.text, boxWidth: 12 } }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)}` } } },
    },
  });
  const tau = (S.th || S.tuned || {}).tau_corr ?? 0.5;
  $("#win-strip").innerHTML = tr.windows.sort((a, b) => a.start - b.start).map((w) =>
    `<div title="${(w.start / 20).toFixed(0)}–${(w.end / 20).toFixed(0)} s · r=${fmt(w.ego_corr)} · lag=${fmt(w.ego_lag_s)} s" style="background:${w.ego_measured < 0.5 ? C.grid : w.ego_corr >= tau ? C.accent : C.danger}"></div>`).join("");
  const fb = $("#frame-box");
  if (tr.has_frames) {
    fb.innerHTML = `<img id="frame-img" src="${BASE}/api/${S.run}/segments/${encodeURIComponent(id)}/frame/0.jpg" alt="frame"><div class="control"><div class="top"><span>frame (160×120 cache)</span><b id="frame-t">0.0 s</b></div><input type="range" id="frame-slider" min="0" max="${tr.n_frames - 1}" value="0"></div>`;
    $("#frame-slider").oninput = (e) => {
      const i = e.target.value; $("#frame-t").textContent = `${(i / 20).toFixed(1)} s`;
      $("#frame-img").src = `${BASE}/api/${S.run}/segments/${encodeURIComponent(id)}/frame/${i}.jpg`;
    };
  } else {
    fb.innerHTML = `<img src="${BASE}/api/${S.run}/segments/${encodeURIComponent(id)}/preview.png" alt="first frame" onerror="this.remove()" style="image-rendering:auto">`;
  }
}

/* ---------------- fault detection ---------------- */
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
async function loadFaults(reset) {
  const th = reset ? {} : S.th || {};
  const data = await api(`${BASE}/api/${S.run}/faults?${q({ state: S.state, ...th })}`).catch((e) => { toast(e.message); return null; });
  if (!data) return;
  S.tuned = data.tuned;
  if (reset || !S.th) S.th = { tau_corr: data.thresholds.tau_corr, tau_lag: data.thresholds.tau_lag, min_measured: data.thresholds.min_measured };
  $("#tau-corr").value = S.th.tau_corr; $("#tau-lag").value = S.th.tau_lag; $("#min-meas").value = S.th.min_measured;
  $("#v-tau-corr").textContent = fmt(S.th.tau_corr); $("#v-tau-lag").textContent = `${fmt(S.th.tau_lag)} s`; $("#v-min-meas").textContent = S.th.min_measured;
  const rows = data.table;
  $("#fault-table tbody").innerHTML = rows.map((r) => `<tr><td>${esc(r.group)}</td><td class="num">${r.segments}</td><td class="num">${r.flagged}</td><td class="num" style="${r.group.startsWith("clean") ? "" : "color:hsl(var(--success));font-weight:600"}">${pct(r.rate, 0)}</td><td class="num">${r.inconclusive}</td><td class="num">${r.segments - r.inconclusive ? pct(r.flagged / (r.segments - r.inconclusive), 0) : "—"}</td></tr>`).join("");
  chart("fault-chart", {
    type: "bar",
    data: { labels: rows.map((r) => r.group.split(" (")[0]), datasets: [{ data: rows.map((r) => 100 * r.rate), backgroundColor: rows.map((r) => (r.group.startsWith("clean") ? C.muted : tok("chart-3"))), borderRadius: 6 }] },
    options: { animation: false, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 100, title: { display: true, text: "% flagged (grey = false alarms)" } } } },
  });
  if (reset) await loadDistribution();
  else drawDistribution();
}
let DIST = null;
async function loadDistribution() { DIST = await api(`${BASE}/api/${S.run}/distribution?state=${S.state}`).catch(() => null); drawDistribution(); }
function drawDistribution() {
  if (!DIST) return;
  const edges = Array.from({ length: 31 }, (_, i) => -1 + i * (2 / 30));
  const labels = edges.slice(0, -1).map((e) => e.toFixed(2));
  const groups = Object.keys(DIST.groups).sort((a, b) => (a === "none" ? -1 : b === "none" ? 1 : a.localeCompare(b)));
  const datasets = groups.map((g) => {
    const counts = new Array(30).fill(0);
    DIST.groups[g].corr.forEach((v) => { counts[Math.min(29, Math.max(0, Math.floor((v + 1) / (2 / 30))))]++; });
    return { label: g === "none" ? "clean" : g, data: counts, backgroundColor: C.faults[g] || C.muted, stack: "s" };
  });
  const tau = S.th.tau_corr;
  chart("dist-chart", {
    type: "bar", data: { labels, datasets },
    options: {
      animation: false, maintainAspectRatio: false,
      scales: { x: { stacked: true, title: { display: true, text: "segment median r (action yaw vs observed yaw)" }, ticks: { maxTicksLimit: 9 } }, y: { stacked: true, title: { display: true, text: "segments" } } },
      plugins: { legend: { labels: { color: C.text, boxWidth: 10 } } },
    },
    plugins: [{ id: "tau", afterDraw(ch) {
      const x = ch.scales.x; const px = x.left + ((tau + 1) / 2) * (x.right - x.left);
      const ctx = ch.ctx; ctx.save(); ctx.strokeStyle = C.text; ctx.setLineDash([4, 4]); ctx.beginPath();
      ctx.moveTo(px, ch.chartArea.top); ctx.lineTo(px, ch.chartArea.bottom); ctx.stroke();
      ctx.fillStyle = C.text; ctx.font = "500 11.5px Inter, sans-serif"; ctx.fillText(`τ = ${tau.toFixed(2)}`, px + 4, ch.chartArea.top + 12); ctx.restore();
    } }],
  });
}
const onSlide = debounce(() => { loadFaults(false); loadSegments(); }, 120);
[["#tau-corr", "tau_corr", parseFloat], ["#tau-lag", "tau_lag", parseFloat], ["#min-meas", "min_measured", (v) => parseInt(v, 10)]].forEach(([id, key, parse]) => {
  $(id).addEventListener("input", (e) => {
    S.th[key] = parse(e.target.value);
    $("#v-tau-corr").textContent = fmt(S.th.tau_corr); $("#v-tau-lag").textContent = `${fmt(S.th.tau_lag)} s`; $("#v-min-meas").textContent = S.th.min_measured;
    onSlide();
  });
});
$("#reset-th").onclick = () => { loadFaults(true); setTimeout(loadSegments, 50); };

/* ---------------- arms ---------------- */
async function renderArms() {
  const s = S.summary;
  const comp = (s && s.arm_composition) || [];
  const keys = [["faulty_pct", "faulty"], ["curve_pct", "curve"], ["lane_pct", "lane change"], ["brake_pct", "hard brake"]];
  chart("comp-chart", {
    type: "bar",
    data: { labels: keys.map((k) => k[1]), datasets: comp.map((c) => ({ label: c.arm, data: keys.map((k) => c[k[0]]), backgroundColor: C.arms[c.arm] || C.muted, borderRadius: 4 })) },
    options: { animation: false, maintainAspectRatio: false, scales: { y: { title: { display: true, text: "% of selected windows" } } }, plugins: { legend: { labels: { color: C.text, boxWidth: 10 } } } },
  });
  $("#comp-table tbody").innerHTML = comp.map((c) => `<tr><td><i class="swatch" style="background:${C.arms[c.arm] || C.muted}"></i>${esc(c.arm)}</td><td class="num">${c.windows}</td><td class="num">${fmt(c.faulty_pct, 1)}</td><td class="num">${fmt(c.curve_pct, 1)}</td><td class="num">${fmt(c.lane_pct, 1)}</td><td class="num">${fmt(c.brake_pct, 1)}</td><td class="num">${fmt(c.mean_abs_yaw_deg_s, 2)}</td></tr>`).join("");
  const ab = (s && s.steering_ab) || [];
  const card = $("#ab-card");
  if (!ab.length) {
    card.innerHTML = s && !s.video
      ? `<h3>Steering A/B</h3><div class="empty">This run has no video (logs only), so there is nothing to train a camera model on. Training runs on a video run, on a GPU machine:<code>make server-train RUN=chunk1</code></div>`
      : `<h3>Steering A/B</h3><div class="empty">No training runs for <b>${esc(S.run)}</b> yet (needs a GPU).<code>make server-train RUN=${esc(S.run)}</code></div>`;
    return;
  }
  card.innerHTML = `<h3>Steering MAE on held-out routes <span class="muted" style="font-weight:400">(mean ± std over seeds)</span></h3><div class="chart-box small"><canvas id="ab-chart"></canvas></div>
    <table style="margin-top:10px"><thead><tr><th>arm</th><th class="num">seeds</th><th class="num">all °</th><th class="num">curves °</th><th class="num">straights °</th></tr></thead><tbody>
    ${ab.map((r) => `<tr><td>${esc(r.arm)}</td><td class="num">${r.seeds}</td><td class="num">${fmt(r.mae_deg_mean)} ± ${fmt(r.mae_deg_std)}</td><td class="num accent">${fmt(r.mae_curve_deg_mean)} ± ${fmt(r.mae_curve_deg_std)}</td><td class="num">${fmt(r.mae_straight_deg_mean)} ± ${fmt(r.mae_straight_deg_std)}</td></tr>`).join("")}</tbody></table>`;
  const errBars = { id: "err", afterDatasetsDraw(ch) {
    const ctx = ch.ctx; ctx.save(); ctx.strokeStyle = C.text; ctx.lineWidth = 1;
    ch.data.datasets.forEach((d, di) => ch.getDatasetMeta(di).data.forEach((bar, i) => {
      const sd = d.err[i]; if (!sd) return; const y = ch.scales.y;
      const top = y.getPixelForValue(d.data[i] + sd), bot = y.getPixelForValue(d.data[i] - sd);
      ctx.beginPath(); ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bot); ctx.moveTo(bar.x - 5, top); ctx.lineTo(bar.x + 5, top); ctx.moveTo(bar.x - 5, bot); ctx.lineTo(bar.x + 5, bot); ctx.stroke();
    }));
    ctx.restore();
  } };
  chart("ab-chart", {
    type: "bar",
    data: { labels: ["all windows", "curves", "straights"], datasets: ab.map((r) => ({ label: r.arm, backgroundColor: C.arms[r.arm], borderRadius: 4,
      data: [r.mae_deg_mean, r.mae_curve_deg_mean, r.mae_straight_deg_mean], err: [r.mae_deg_std, r.mae_curve_deg_std, r.mae_straight_deg_std] })) },
    options: { animation: false, maintainAspectRatio: false, scales: { y: { beginAtZero: true, title: { display: true, text: "steering MAE (°)" } } }, plugins: { legend: { labels: { color: C.text, boxWidth: 10 } } } },
    plugins: [errBars],
  });
}

init();
