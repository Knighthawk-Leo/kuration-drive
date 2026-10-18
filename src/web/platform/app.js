/* kuration-drive platform UI: vanilla JS + Chart.js, live over a WebSocket. */
/* Colors come from the Ikshana tokens in styles.css, so charts follow the light/dark theme. */
const tok = (name, a = 1) => `hsl(${getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim()} / ${a})`;
let C;
function palette() {
  C = {
    accent: tok("chart-1"), text: tok("foreground"), muted: tok("muted-foreground"), grid: tok("border"),
    info: tok("chart-2"), warn: tok("chart-4"), danger: tok("chart-5"), soft: tok("chart-muted"), good: tok("chart-3"),
    causes: { ok: tok("chart-3"), insufficient_motion: tok("chart-muted"), clock_desync: tok("chart-2"), reversed_sensor: tok("chart-5"),
      stuck_sensor: tok("chart-4"), weak_coupling: tok("chart-6"), pending: tok("border") },
  };
  Chart.defaults.color = C.muted;
  Chart.defaults.borderColor = C.grid;
  Chart.defaults.font.family = "Inter, system-ui, sans-serif";
  Chart.defaults.font.size = 11.5;
  Chart.defaults.plugins.legend.labels.boxWidth = 10;
  Chart.defaults.plugins.legend.labels.boxHeight = 10;
  Chart.defaults.plugins.tooltip.backgroundColor = tok("card");
  Chart.defaults.plugins.tooltip.titleColor = tok("foreground");
  Chart.defaults.plugins.tooltip.bodyColor = tok("foreground");
  Chart.defaults.plugins.tooltip.borderColor = tok("border");
  Chart.defaults.plugins.tooltip.borderWidth = 1;
}
palette();
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("kdrive-theme", t); } catch (e) { /* storage may be blocked */ }
  $("#theme-toggle use").setAttribute("href", t === "dark" ? "#i-sun" : "#i-moon");
  palette();
  if (S.me) showView(S.view);
}

const S = { me: null, view: "sources", sources: [], recipes: [], datasets: [], models: [], jobs: [],
  healthSource: null, healthSeg: null, variant: "clean", recipe: null, dataset: null, charts: {}, ws: null };
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const short = (ext) => { const m = String(ext).match(/\|\d{4}-(\d\d-\d\d)--(\d\d)-(\d\d)-\d\d\/(\d+)$/); return m ? `${m[1]} ${m[2]}:${m[3]} /${m[4]}` : ext; };
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

function toast(msg, ok = false) {
  const t = $("#toast"); t.textContent = msg; t.className = `toast${ok ? " ok" : ""}`; t.style.display = "block";
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.style.display = "none"), 4500);
}
async function api(path, opts = {}) {
  const init = { credentials: "same-origin", ...opts };
  if (opts.json !== undefined) { init.method = init.method || "POST"; init.headers = { "content-type": "application/json" }; init.body = JSON.stringify(opts.json); }
  const r = await fetch(path, init);
  if (r.status === 401 && !path.startsWith("/api/auth")) { showAuth(); throw new Error("please log in"); }
  const body = r.headers.get("content-type")?.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((body && body.detail) ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : `${r.status}`);
  return body;
}
function chart(id, cfg) { if (S.charts[id]) S.charts[id].destroy(); S.charts[id] = new Chart(document.getElementById(id), cfg); return S.charts[id]; }
const LABEL = { CONSISTENT: "Consistent", INCONSISTENT: "Inconsistent", INCONCLUSIVE: "Inconclusive" };
const pill = (status) => {
  const cls = { ready: "ok", done: "ok", CONSISTENT: "ok", published: "ok", failed: "bad", INCONSISTENT: "bad", cancelled: "na", INCONCLUSIVE: "na", waiting: "na", uploaded: "na", pending: "na" }[status] || "run";
  const text = LABEL[status] || String(status).charAt(0).toUpperCase() + String(status).slice(1);
  return `<span class="pill ${cls}">${esc(text)}</span>`;
};
const causeLabel = (c) => ({ ok: "OK", insufficient_motion: "Insufficient motion", clock_desync: "Clock desync", reversed_sensor: "Reversed sensor", stuck_sensor: "Stuck sensor", weak_coupling: "Weak coupling", pending: "Pending" }[c] || c);
const tile = (label, value, sub, cls = "") => `<div class="card stat ${cls}"><div class="label">${esc(label)}</div><div class="value">${value}</div><div class="sub">${esc(sub)}</div></div>`;

/* ---------------- auth ---------------- */
let signupMode = false;
function showAuth() { $("#app").style.display = "none"; $("#auth").style.display = "grid"; if (S.ws) S.ws.close(); }
function setAuthMode(signup) {
  signupMode = signup;
  $("#auth-title").textContent = signup ? "Create an account" : "Log in";
  $("#auth-submit").textContent = signup ? "Sign up" : "Log in";
  $("#auth-switch").innerHTML = signup ? 'Have an account? <a id="auth-toggle">Log in</a>' : 'No account? <a id="auth-toggle">Sign up</a>';
  $("#auth-toggle").onclick = () => setAuthMode(!signupMode);
  $("#auth-password").autocomplete = signup ? "new-password" : "current-password";
}
$("#auth-toggle").onclick = () => setAuthMode(!signupMode);
$("#auth-form").onsubmit = async (e) => {
  e.preventDefault(); $("#auth-error").textContent = "";
  try {
    await api(`/api/auth/${signupMode ? "signup" : "login"}`, { json: { email: $("#auth-email").value, password: $("#auth-password").value } });
    boot();
  } catch (err) { $("#auth-error").textContent = err.message; }
};
$("#logout").onclick = async () => { await api("/api/auth/logout", { method: "POST" }); showAuth(); };

/* ---------------- navigation ---------------- */
function showView(name) {
  if (!document.getElementById(`view-${name}`)) name = "sources";
  S.view = name;
  document.querySelectorAll(".ni").forEach((x) => x.classList.toggle("active", x.dataset.view === name));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  history.replaceState(null, "", `#${name}`);
  ({ sources: loadSources, health: loadHealth, recipes: loadRecipes, datasets: loadDatasets, models: loadModels, cluster: loadCluster }[name])();
}
document.querySelectorAll(".ni").forEach((b) => (b.onclick = () => showView(b.dataset.view)));
$("#theme-toggle").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
window.addEventListener("hashchange", () => { const v = location.hash.slice(1); if (v && v !== S.view && S.me) showView(v); });

/* ---------------- live events ---------------- */
function connectWs() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  S.ws = ws;
  ws.onopen = () => { $("#live-dot").classList.add("on"); $("#live-label").textContent = "Live"; };
  ws.onclose = () => { $("#live-dot").classList.remove("on"); $("#live-label").textContent = "Offline"; if ($("#app").style.display !== "none") setTimeout(connectWs, 2000); };
  ws.onmessage = (m) => onEvent(JSON.parse(m.data));
}
const refresh = {
  sources: debounce(() => S.view === "sources" && loadSources(), 400),
  health: debounce(() => S.view === "health" && loadHealth(), 800),
  datasets: debounce(() => S.view === "datasets" && loadDatasets(), 400),
  models: debounce(() => S.view === "models" && loadModels(), 400),
  cluster: debounce(() => S.view === "cluster" && loadCluster(), 300),
};
function onEvent(ev) {
  if (ev.type === "job") {
    const j = ev.job;
    if (j.status === "failed" && !String(j.message).startsWith("upstream")) toast(`job #${j.id} ${j.type} failed: ${j.message}`);
    if (j.status === "done" && ["health", "build_dataset", "export_bundle", "publish_model"].includes(j.type)) toast(`${j.type.replace("_", " ")} finished`, true);
    refresh.sources(); refresh.cluster(); refresh.datasets(); refresh.models();
  }
  if (ev.type === "source" || ev.type === "segments_scored") { refresh.sources(); refresh.health(); }
  if (ev.type === "dataset") refresh.datasets();
  if (ev.type === "model") refresh.models();
}

/* ---------------- sources ---------------- */
const KIND_URI = { "comma2k19-parquet": "data/comma2k19/data/demo-*.parquet", "comma2k19-zip": "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/raw_data/Chunk_1.zip" };
const KIND_NAME = { upload: "kuration-drive sample", "comma2k19-parquet": "comma2k19 demo", "comma2k19-zip": "comma2k19 chunk 1 sample" };
function syncSourceForm() {
  const kind = $("#src-kind").value;
  const show = (sel, on) => document.querySelectorAll(sel).forEach((el) => (el.style.display = on ? "" : "none"));
  show(".upload-only", kind === "upload");
  show(".path-only", kind !== "upload");
  show(".zip-only", kind === "comma2k19-zip");
  if (KIND_URI[kind]) $("#src-uri").value = KIND_URI[kind];
  $("#src-name").value = KIND_NAME[kind];
  $("#src-submit").textContent = kind === "upload" ? "Upload and ingest" : "Add and ingest";
}
$("#src-kind").onchange = syncSourceForm;

// XMLHttpRequest instead of fetch, for an upload progress bar.
function uploadSource(form) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const bar = document.querySelector(".upload-progress");
    bar.style.display = ""; bar.firstElementChild.style.width = "0%";
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) bar.firstElementChild.style.width = `${(100 * e.loaded) / e.total}%`; };
    xhr.onload = () => {
      bar.style.display = "none";
      let body = {}; try { body = JSON.parse(xhr.responseText); } catch (err) { /* not JSON */ }
      if (xhr.status === 401) { showAuth(); reject(new Error("please log in")); }
      else if (xhr.status >= 200 && xhr.status < 300) resolve(body);
      else reject(new Error(body.detail || `upload failed (${xhr.status})`));
    };
    xhr.onerror = () => { bar.style.display = "none"; reject(new Error("upload failed: network error")); };
    xhr.open("POST", "/api/sources/upload");
    xhr.send(form);
  });
}

$("#source-form").onsubmit = async (e) => {
  e.preventDefault(); $("#src-error").textContent = "";
  const kind = $("#src-kind").value;
  const btn = $("#src-submit"); btn.disabled = true;
  try {
    if (kind === "upload") {
      const file = $("#src-file").files[0];
      if (!file) throw new Error("choose a file to upload");
      const fd = new FormData();
      fd.append("name", $("#src-name").value); fd.append("bench", $("#src-bench").checked ? "true" : "false"); fd.append("file", file);
      const r = await uploadSource(fd);
      toast(`uploaded ${r.recordings} recordings: ingestion started`, true);
      $("#src-file").value = "";
    } else {
      const body = { name: $("#src-name").value, kind, uri: $("#src-uri").value, bench: $("#src-bench").checked };
      if (kind === "comma2k19-zip") Object.assign(body, { video: $("#src-video").checked, routes: +$("#src-routes").value || null, per_route: +$("#src-per-route").value || null });
      await api("/api/sources", { json: body });
      toast("source added: ingestion started", true);
    }
    loadSources();
  } catch (err) { $("#src-error").textContent = err.message; }
  finally { btn.disabled = false; }
};
async function loadSources() {
  S.sources = await api("/api/sources");
  const list = $("#source-list");
  $("#source-count").textContent = S.sources.length ? `${S.sources.length} total` : "";
  if (!S.sources.length) { list.innerHTML = `<div class="empty">No sources yet. Add the demo parquet to start.</div>`; return; }
  const details = await Promise.all(S.sources.map((s) => api(`/api/sources/${s.id}`).catch(() => null)));
  list.innerHTML = S.sources.map((s, i) => {
    const d = details[i] || {}; const c = d.job_counts || {};
    const total = Object.values(c).reduce((a, b) => a + b, 0); const done = c.done || 0;
    const v = (s.stats || {}).verdicts || {};
    return `<div class="item" data-id="${s.id}">
      <div class="top"><b>${esc(s.name)}</b><span>${pill(d.status || s.status)}${(d.status || s.status) === "failed" ? ` <button class="btn ghost small" data-reingest="${s.id}">re-ingest</button>` : ""}</span></div>
      <div class="sub">${esc(s.kind)} · <b>${s.n_segments}</b> segments${s.video ? " · video" : ""} · jobs <b>${done}/${total}</b>${c.running ? ` · ${c.running} running` : ""}${c.failed ? ` · <span style="color:hsl(var(--warning-ink))">${c.failed} failed</span>` : ""}</div>
      <div class="bar" style="margin-top:10px"><div style="width:${total ? (100 * done) / total : 0}%"></div></div>
      ${s.status === "ready" ? `<div class="sub" style="margin-top:8px"><b>${v.CONSISTENT || 0}</b> consistent · <b>${v.INCONSISTENT || 0}</b> inconsistent · <b>${v.INCONCLUSIVE || 0}</b> inconclusive</div>` : ""}
    </div>`;
  }).join("");
  list.querySelectorAll(".item").forEach((el) => (el.onclick = () => { S.healthSource = +el.dataset.id; showView("health"); }));
  list.querySelectorAll("[data-reingest]").forEach((b) => (b.onclick = async (e) => {
    e.stopPropagation();
    try { await api(`/api/sources/${b.dataset.reingest}/reingest`, { method: "POST" }); toast("re-ingest started", true); loadSources(); }
    catch (err) { toast(err.message); }
  }));
}

/* ---------------- health ---------------- */
function fillSourceSelect(sel, onlyReady = true) {
  const opts = S.sources.filter((s) => !onlyReady || s.status === "ready" || s.status === "scoring");
  sel.innerHTML = opts.map((s) => `<option value="${s.id}">${esc(s.name)} (#${s.id})</option>`).join("") || "<option value=''>no ready source</option>";
  return opts;
}
async function loadHealth() {
  if (!S.sources.length) S.sources = await api("/api/sources");
  const opts = fillSourceSelect($("#health-source"), false);
  if (!opts.length) { $("#health-tiles").innerHTML = `<div class="empty">Add a source first.</div>`; return; }
  if (!opts.find((s) => s.id === S.healthSource)) S.healthSource = opts[0].id;
  $("#health-source").value = S.healthSource;
  $("#health-source").onchange = () => { S.healthSource = +$("#health-source").value; S.healthSeg = null; loadHealth(); };
  const [h, segs] = await Promise.all([api(`/api/sources/${S.healthSource}/health`), api(`/api/sources/${S.healthSource}/segments`)]);
  S.segs = segs;
  const ready = h.source.status === "ready";
  const v = Object.fromEntries(["CONSISTENT", "INCONSISTENT", "INCONCLUSIVE"].map((k) => [k, (h.verdicts || {})[k] ?? (ready ? 0 : "—")]));
  const n = segs.length;
  const scored = segs.filter((s) => s.verdict).length;
  const bad = segs.filter((s) => s.verdict === "INCONSISTENT");
  $("#health-tiles").innerHTML = [
    tile("Recordings", n, `${scored} scored · ${h.source.status}`),
    tile("Consistent", v.CONSISTENT, "actions match the observed motion", "good"),
    tile("Inconsistent", v.INCONSISTENT, bad.length ? `most common cause: ${topCause(bad)}` : "nothing flagged", bad.length ? "bad" : ""),
    tile("Inconclusive", v.INCONCLUSIVE, "too little turning to judge"),
  ].join("");
  $("#health-count").textContent = `${n} total`;
  const causes = h.causes || {};
  const ck = Object.keys(causes);
  chart("cause-chart", { type: "bar", data: { labels: ck.map(causeLabel), datasets: [{ data: ck.map((k) => causes[k]), backgroundColor: ck.map((k) => C.causes[k] || C.muted), borderRadius: 3, barThickness: 18 }] },
    options: { animation: false, maintainAspectRatio: false, indexAxis: "y", scales: { x: { grid: { color: C.grid }, ticks: { precision: 0 } }, y: { grid: { display: false } } },
      plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: (c) => h.cause_help[ck[c.dataIndex]] || "" } } } } });
  const series = [C.accent, C.info, C.good, C.warn, C.danger];
  chart("lag-chart", { type: "scatter", data: { datasets: Object.entries(h.lag_trend || {}).map(([veh, pts], i) => ({ label: `vehicle ${veh.slice(0, 8)}`, backgroundColor: series[i % 5], pointRadius: 3.5, data: pts.filter((p) => p.t).map((p) => ({ x: Date.parse(p.t), y: p.lag, seg: p.segment })) })) },
    options: { animation: false, maintainAspectRatio: false, scales: { x: { type: "linear", ticks: { callback: (v) => new Date(v).toISOString().slice(5, 10) } }, y: { title: { display: true, text: "median action lag (s)" } } },
      plugins: { legend: { labels: { color: C.text } }, tooltip: { callbacks: { label: (c) => `${short(c.raw.seg)} · lag ${fmt(c.raw.y)} s` } } } } });
  renderBench(h);
  const tb = $("#health-table tbody");
  tb.innerHTML = segs.map((s) => `<tr data-id="${s.id}" class="${s.id === S.healthSeg ? "selected" : ""}"><td class="mono">${esc(short(s.external_id))}</td><td>${s.split}</td><td>${s.verdict ? pill(s.verdict) : pill(s.status)}</td><td title="${esc(s.cause_detail || "")}">${s.cause ? `<i class="swatch" style="background:${C.causes[s.cause]}"></i>${esc(causeLabel(s.cause))}` : ""}</td><td class="num">${fmt(s.median_corr)}</td><td class="num">${fmt(s.median_lag_s)}</td></tr>`).join("");
  tb.querySelectorAll("tr").forEach((tr) => (tr.onclick = () => showSegment(+tr.dataset.id)));
  if (S.healthSeg) showSegment(S.healthSeg);
}
function topCause(rows) { const c = {}; rows.forEach((r) => (c[r.cause] = (c[r.cause] || 0) + 1)); return Object.entries(c).sort((a, b) => b[1] - a[1])[0][0].replace("_", " "); }
function renderBench(h) {
  const card = $("#bench-card");
  if (!h.detection || !h.detection.length) { card.style.display = "none"; return; }
  card.style.display = "";
  const conf = h.cause_confusion || {};
  const causes = ["ok", "clock_desync", "reversed_sensor", "stuck_sensor", "weak_coupling", "insufficient_motion"];
  card.innerHTML = `<div class="panel-h"><h3>Fault bench</h3><span class="muted">labelled faults injected into copies of training-route recordings</span></div>
    <div class="grid cols-2" style="gap:0">
    <div style="border-right:1px solid hsl(var(--border))"><div class="table-wrap"><table><thead><tr><th>Group</th><th class="num">Recordings</th><th class="num">Flagged</th><th class="num">Rate</th><th class="num">Inconclusive</th></tr></thead><tbody>
    ${h.detection.map((d) => `<tr><td>${esc(d.group)}</td><td class="num">${d.segments}</td><td class="num">${d.flagged}</td><td class="num">${d.group.startsWith("clean") ? fmt(100 * d.rate, 0) + "%" : `<b style="color:hsl(var(--success))">${fmt(100 * d.rate, 0)}%</b>`}</td><td class="num">${d.inconclusive}</td></tr>`).join("")}</tbody></table></div></div>
    <div><div class="table-wrap"><table><thead><tr><th>Injected / named cause</th>${causes.map((c) => `<th class="num">${causeLabel(c)}</th>`).join("")}</tr></thead><tbody>
    ${Object.keys(conf).sort().map((v) => `<tr><td>${esc(v)}</td>${causes.map((c) => `<td class="num">${conf[v][c] || "·"}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div></div>`;
}
async function showSegment(id) {
  S.healthSeg = id;
  document.querySelectorAll("#health-table tbody tr").forEach((tr) => tr.classList.toggle("selected", +tr.dataset.id === id));
  const s = S.segs.find((x) => x.id === id); if (!s) return;
  const variants = ["clean", ...(s.split === "pool" ? ["shift_0.25s", "shift_0.5s", "shift_1.0s", "sign_flip", "stuck"] : [])];
  if (!variants.includes(S.variant)) S.variant = "clean";
  let tr;
  try { tr = await api(`/api/sources/${S.healthSource}/segments/${id}/trace?variant=${S.variant}`); }
  catch (e) { $("#health-detail").innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  $("#health-detail").innerHTML = `
    <div class="detail-head"><div><h3>${esc(s.external_id)}</h3><div class="muted small" style="margin-top:2px">${S.variant === "clean"
      ? esc((s.cause ? causeLabel(s.cause) + " · " : "") + (s.cause_detail || ""))
      : `Fault-bench copy with an injected <b>${esc(S.variant)}</b> fault. The verdict on the right is for the clean recording; the strip below shows how this copy scores.`}</div></div>
      <span style="display:flex;gap:6px">${S.variant !== "clean" ? `<span class="pill fault">Injected: ${esc(S.variant)}</span>` : ""}${s.verdict ? pill(s.verdict) : ""}</span></div>
    <div class="kv"><span>median r <b>${fmt(s.median_corr)}</b></span><span>median lag <b>${fmt(s.median_lag_s)} s</b></span><span>measured windows <b>${s.n_measured ?? "—"}/${s.n_windows ?? "—"}</b></span>
    <label class="inline" style="margin-left:auto">View as <select id="variant">${variants.map((v) => `<option ${v === S.variant ? "selected" : ""} value="${v}">${v === "clean" ? "clean logs" : v}</option>`).join("")}</select></label></div>
    <div class="chart-box"><canvas id="trace-chart"></canvas></div>
    <div class="strip">${tr.windows.sort((a, b) => a.start - b.start).map((w) => `<div title="r=${fmt(w.ego_corr)} lag=${fmt(w.ego_lag_s)}" style="background:${w.ego_measured < 0.5 ? C.grid : w.ego_corr >= 0.5 ? C.good : C.danger}"></div>`).join("")}</div>
    <div class="legend-row"><span><i class="swatch" style="background:${C.good}"></i>window agrees</span><span><i class="swatch" style="background:${C.danger}"></i>window disagrees</span><span><i class="swatch" style="background:${C.grid}"></i>not measured</span></div>
    <div class="frame-box">${tr.has_frames ? `<img id="frame-img" src="/api/sources/${S.healthSource}/segments/${id}/frame/0.jpg"><input type="range" id="frame-slider" min="0" max="${tr.n_frames - 1}" value="0">` : `<img src="/api/sources/${S.healthSource}/segments/${id}/preview.png" onerror="this.remove()" style="image-rendering:auto">`}</div>`;
  $("#variant").onchange = () => { S.variant = $("#variant").value; showSegment(id); };
  if (tr.has_frames) $("#frame-slider").oninput = (e) => ($("#frame-img").src = `/api/sources/${S.healthSource}/segments/${id}/frame/${e.target.value}.jpg`);
  const ds = [{ label: "Action yaw (CAN steering × speed)", data: tr.action_yaw_deg_s, borderColor: C.accent, backgroundColor: C.accent, borderWidth: 1.6, pointRadius: 0 },
    { label: "IMU yaw", data: tr.imu_yaw_deg_s, borderColor: C.info, backgroundColor: C.info, borderWidth: 1.2, pointRadius: 0 }];
  if (tr.flow_yaw_deg_s) ds.push({ label: "Camera optical-flow yaw", data: tr.flow_yaw_deg_s, borderColor: C.good, backgroundColor: C.good, borderWidth: 1.2, pointRadius: 0 });
  chart("trace-chart", { type: "line", data: { labels: tr.t, datasets: ds }, options: { animation: false, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
    scales: { x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "seconds" }, grid: { display: false } }, y: { title: { display: true, text: "yaw rate, °/s (+ left)" } } }, plugins: { legend: { labels: { color: C.text } } } } });
}

/* ---------------- recipes ---------------- */
async function loadRecipes() {
  [S.recipes, S.sources] = await Promise.all([api("/api/recipes"), api("/api/sources")]);
  const ready = fillSourceSelect($("#recipe-source"));
  $("#recipe-source").onchange = () => previewRecipe();
  if (!S.recipe && S.recipes.length) S.recipe = S.recipes[S.recipes.length - 1];
  renderRecipeList(); fillRecipeForm(S.recipe?.spec || null);
  if (ready.length) previewRecipe(); else $("#preview-note").textContent = "add a source and wait until it is ready";
}
function renderRecipeList() {
  $("#recipe-list").innerHTML = S.recipes.map((r) => `<div class="item ${S.recipe && r.id === S.recipe.id ? "selected" : ""}" data-id="${r.id}"><div class="top"><b>${esc(r.name)}</b><span class="muted" style="font-size:12px">v${r.version}</span></div>
    <div class="sub">${r.spec.quality.drop_inconsistent ? "drops inconsistent" : "keeps everything"} · ${r.spec.mix.mode} · ${"windows" in r.spec.size ? `${r.spec.size.windows} windows` : `${Math.round(100 * r.spec.size.fraction)}% of pool`}</div></div>`).join("");
  $("#recipe-list").querySelectorAll(".item").forEach((el) => (el.onclick = () => { S.recipe = S.recipes.find((r) => r.id === +el.dataset.id); renderRecipeList(); fillRecipeForm(S.recipe.spec); previewRecipe(); }));
}
function fillRecipeForm(spec) {
  spec = spec || { name: "my-recipe", size: { fraction: 0.35 }, split: "pool", quality: { drop_inconsistent: true, window_min_corr: 0 }, mix: { mode: "stratified", yaw_edges_deg_s: [0.5, 1, 2, 4], rare_strata: ["hard_brake", "lane_change"] }, output: { shards: true, seed: 7 } };
  $("#r-name").value = spec.name; $("#r-split").value = spec.split;
  const byWin = "windows" in spec.size; $("#r-size-mode").value = byWin ? "windows" : "fraction"; $("#r-size").value = byWin ? spec.size.windows : spec.size.fraction;
  $("#r-drop").checked = !!spec.quality.drop_inconsistent; $("#r-wcorr").value = spec.quality.window_min_corr ?? "";
  $("#r-mix").value = spec.mix.mode; $("#r-edges").value = (spec.mix.yaw_edges_deg_s || []).join(", ");
  $("#r-brake").checked = (spec.mix.rare_strata || []).includes("hard_brake"); $("#r-lane").checked = (spec.mix.rare_strata || []).includes("lane_change");
  $("#r-shards").checked = !!spec.output?.shards;
}
function formSpec() {
  const sizeMode = $("#r-size-mode").value; const size = +$("#r-size").value;
  const edges = $("#r-edges").value.split(",").map((x) => parseFloat(x)).filter((x) => !Number.isNaN(x));
  const rare = [...($("#r-brake").checked ? ["hard_brake"] : []), ...($("#r-lane").checked ? ["lane_change"] : [])];
  return { name: $("#r-name").value.trim() || "recipe", split: $("#r-split").value,
    size: sizeMode === "windows" ? { windows: Math.max(1, Math.round(size)) } : { fraction: Math.min(1, Math.max(0.01, size)) },
    quality: { drop_inconsistent: $("#r-drop").checked, window_min_corr: $("#r-wcorr").value === "" ? null : +$("#r-wcorr").value },
    mix: { mode: $("#r-mix").value, yaw_edges_deg_s: edges.length ? edges : [0.5, 1, 2, 4], rare_strata: rare },
    output: { shards: $("#r-shards").checked, seed: 7 } };
}
const previewRecipe = debounce(async () => {
  const sid = +$("#recipe-source").value; if (!sid) return;
  $("#recipe-error").textContent = "";
  let p;
  try { p = await api("/api/recipes/preview", { json: { source_id: sid, spec: formSpec() } }); }
  catch (e) { $("#recipe-error").textContent = e.message; return; }
  $("#preview-note").textContent = `${p.target} of ${p.pool.windows} windows${p.short_by ? ` (only ${p.target - p.short_by} pass the quality bar)` : ""}`;
  const keys = [["flagged_pct", "From inconsistent recordings"], ["curve_pct", "Curves"], ["lane_pct", "Lane changes"], ["brake_pct", "Hard braking"]];
  chart("preview-chart", { type: "bar", data: { labels: keys.map((k) => k[1]), datasets: [["pool", C.soft], ["random", C.info], ["recipe", C.accent]].map(([n, col]) => ({ label: n === "recipe" ? "This recipe" : n === "random" ? "Random, same size" : "Whole pool", data: keys.map((k) => p[n][k[0]]), backgroundColor: col, borderRadius: 3 })) },
    options: { animation: false, maintainAspectRatio: false, scales: { x: { grid: { display: false } }, y: { title: { display: true, text: "% of windows" } } }, plugins: { legend: { labels: { color: C.text } } } } });
}, 250);
$("#recipe-form").addEventListener("input", () => previewRecipe());
$("#recipe-form").onsubmit = async (e) => {
  e.preventDefault();
  const spec = formSpec();
  try {
    S.recipe = S.recipe && S.recipe.name === spec.name ? await api(`/api/recipes/${S.recipe.id}`, { method: "PUT", json: { name: spec.name, spec } }) : await api("/api/recipes", { json: { name: spec.name, spec } });
    toast("recipe saved", true); loadRecipes();
  } catch (err) { $("#recipe-error").textContent = err.message; }
};
$("#recipe-new").onclick = () => { S.recipe = null; renderRecipeList(); fillRecipeForm(null); previewRecipe(); };
$("#recipe-build").onclick = async () => {
  if (!S.recipe) { $("#recipe-error").textContent = "save the recipe first"; return; }
  const sid = +$("#recipe-source").value;
  try { await api("/api/datasets", { json: { recipe_id: S.recipe.id, source_id: sid } }); toast("dataset build started", true); showView("datasets"); }
  catch (err) { $("#recipe-error").textContent = err.message; }
};

/* ---------------- datasets ---------------- */
async function loadDatasets() {
  S.datasets = await api("/api/datasets");
  const list = $("#dataset-list");
  if (!S.datasets.length) { list.innerHTML = `<div class="empty">No datasets yet. Build one from a recipe.</div>`; return; }
  if (!S.dataset || !S.datasets.find((d) => d.id === S.dataset)) S.dataset = S.datasets[0].id;
  list.innerHTML = S.datasets.map((d) => `<div class="item ${d.id === S.dataset ? "selected" : ""}" data-id="${d.id}"><div class="top"><b>${esc(d.name)}</b>${pill(d.status)}</div>
    <div class="sub">#${d.id} · ${d.n_windows ?? "…"} windows${d.composition?.dataset ? ` · curves ${fmt(d.composition.dataset.curve_pct, 1)}% · flagged ${fmt(d.composition.dataset.flagged_pct, 1)}%` : ""}</div></div>`).join("");
  list.querySelectorAll(".item").forEach((el) => (el.onclick = () => { S.dataset = +el.dataset.id; loadDatasets(); }));
  const d = S.datasets.find((x) => x.id === S.dataset);
  const ds = d.datasheet || {}; const comp = d.composition || {};
  const src = S.sources.find((s) => s.id === d.source_id);
  $("#dataset-detail").innerHTML = `<div class="detail-head"><div><h3 style="font-family:var(--font-ui);font-size:14px;font-weight:600">${esc(d.name)}</h3><div class="muted small" style="margin-top:2px">${ds.state_signal ? `State signal: ${esc(ds.state_signal)} · ` : ""}${ds.segments_used ?? "…"} recordings · created ${esc((d.created_at || "").slice(0, 16).replace("T", " "))}</div></div>${pill(d.status)}</div>
    ${d.status === "ready" ? `
    <div style="border:1px solid hsl(var(--border));border-radius:6px;overflow:hidden;margin:6px 0 14px"><table><thead><tr><th></th><th class="num">Windows</th><th class="num">Flagged %</th><th class="num">Curves %</th><th class="num">Lane %</th><th class="num">Brake %</th><th class="num">Mean |yaw| °/s</th></tr></thead><tbody>
    ${["pool", "dataset"].map((k) => comp[k] ? `<tr><td>${k}</td><td class="num">${comp[k].windows}</td><td class="num">${fmt(comp[k].flagged_pct, 1)}</td><td class="num">${fmt(comp[k].curve_pct, 1)}</td><td class="num">${fmt(comp[k].lane_pct, 1)}</td><td class="num">${fmt(comp[k].brake_pct, 1)}</td><td class="num">${fmt(comp[k].mean_abs_yaw_deg_s, 2)}</td></tr>` : "").join("")}</tbody></table></div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px">
      <a class="btn ghost small" href="/api/datasets/${d.id}/files/manifest.parquet">manifest.parquet</a>
      <a class="btn ghost small" href="/api/datasets/${d.id}/files/datasheet.json">datasheet.json</a>
      ${src && src.video ? `<button class="btn small" id="bundle-btn">Export training bundle</button>${ds.bundle ? `<a class="btn ghost small" href="/api/datasets/${d.id}/bundle.tar">bundle.tar</a>` : ""}` : `<span class="muted small" style="align-self:center">Logs-only source: no camera model can be trained on it.</span>`}
    </div>
    ${ds.bundle ? `<p class="muted" style="font-size:13px">On a GPU machine: untar into <code>bundles/</code>, then <code>make train-bundle BUNDLE=dataset${d.id}</code> in the GPU container, and upload the resulting <code>dataset${d.id}-model.tgz</code> on the Models page.</p>` : ""}
    ${ds.shards ? `<p class="muted" style="font-size:13px">Kuration shards: ${ds.shards.shards} shard(s), ${ds.shards.selected} windows.</p>` : ""}
    <pre class="box">${esc(JSON.stringify({ recipe: ds.recipe, thresholds: ds.thresholds, verdicts_in_pool: ds.verdicts_in_pool }, null, 1))}</pre>` :
    d.status === "failed" ? `<pre class="box">${esc(ds.error || "failed")}</pre>` : `<div class="empty">Building. This updates live.</div>`}`;
  const b = $("#bundle-btn");
  if (b) b.onclick = async () => { try { await api(`/api/datasets/${d.id}/bundle`, { method: "POST" }); toast("bundle export started", true); } catch (e) { toast(e.message); } };
}

/* ---------------- models ---------------- */
async function loadModels() {
  const [models, datasets, me] = await Promise.all([api("/api/models"), api("/api/datasets"), api("/api/me")]);
  S.models = models; S.me = me;
  $("#m-dataset").innerHTML = `<option value="">(none)</option>` + datasets.map((d) => `<option value="${d.id}">#${d.id} ${esc(d.name)}</option>`).join("");
  $("#hf-state").innerHTML = me.has_hf_token ? '<span class="pill ok">Token saved</span>' : '<span class="pill na">No token</span>';
  const list = $("#model-list");
  if (!models.length) { list.innerHTML = `<div class="empty">No models yet. Upload one trained from a dataset bundle.</div>`; return; }
  list.innerHTML = models.map((m) => `<div class="item" style="cursor:default"><div class="top"><b>${esc(m.name)}</b>${pill(m.status)}</div>
    <div class="sub">#${m.id}${m.dataset_id ? ` · dataset #${m.dataset_id}` : ""} · MAE <b>${fmt(m.metrics.mae_deg)}°</b> · curves <b>${fmt(m.metrics.mae_curve_deg)}°</b> · straights <b>${fmt(m.metrics.mae_straight_deg)}°</b></div>
    ${m.hf_url ? `<div class="sub"><a href="${esc(m.hf_url)}" target="_blank" rel="noopener">${esc(m.hf_repo)}</a></div>` : `
    <form class="form publish" data-id="${m.id}" style="margin-top:12px;grid-template-columns:1fr auto auto;align-items:center;gap:10px"><input type="text" placeholder="your-hf-user/kuration-drive-steer" required aria-label="Hugging Face repository"><label class="check"><input type="checkbox"> Private</label><button class="btn" type="submit">Publish</button></form>`}</div>`).join("");
  list.querySelectorAll("form.publish").forEach((f) => (f.onsubmit = async (e) => {
    e.preventDefault();
    try { await api(`/api/models/${f.dataset.id}/publish`, { json: { repo: f.querySelector("input[type=text]").value.trim(), private: f.querySelector("input[type=checkbox]").checked } }); toast("publishing to Hugging Face…", true); }
    catch (err) { toast(err.message); }
  }));
}
$("#model-form").onsubmit = async (e) => {
  e.preventDefault(); $("#model-error").textContent = "";
  const fd = new FormData(); fd.append("name", $("#m-name").value); if ($("#m-dataset").value) fd.append("dataset_id", $("#m-dataset").value); fd.append("file", $("#m-file").files[0]);
  try { await api("/api/models/upload", { method: "POST", body: fd }); toast("model uploaded", true); loadModels(); }
  catch (err) { $("#model-error").textContent = err.message; }
};
$("#hf-form").onsubmit = async (e) => {
  e.preventDefault();
  try { await api("/api/me/hf-token", { method: "PUT", json: { token: $("#hf-token").value } }); $("#hf-token").value = ""; toast("token saved", true); loadModels(); }
  catch (err) { toast(err.message); }
};

/* ---------------- cluster ---------------- */
async function loadCluster() {
  const [c, jobs] = await Promise.all([api("/api/cluster"), api("/api/jobs?limit=150")]);
  const now = Date.now() / 1000;
  $("#nodes").innerHTML = [
    ...c.nodes.map((n) => tile(`Node ${n.node} · ${n.queues}`, `${n.running}<span class="unit"> / ${n.slots}</span>`, `workers busy · ${fmt(n.mem_free_gb, 1)} GB free · heartbeat ${Math.max(0, Math.round(now - n.ts))} s ago`)),
    tile("Queued jobs", `${c.queues.cpu}<span class="unit">cpu</span>&nbsp;&nbsp;${c.queues.gpu}<span class="unit">gpu</span>`, "waiting for a free worker slot"),
    tile("Running now", (c.running || []).length, `${(c.running || []).filter((r) => r.mine).length} of them yours`),
  ].join("") || `<div class="empty">No node agent is running.</div>`;
  const tb = $("#job-table tbody");
  tb.innerHTML = jobs.map((j) => `<tr data-id="${j.id}"><td class="num">${j.id}</td><td class="mono">${esc(j.type)}</td><td>${pill(j.status)}</td><td style="min-width:110px"><div class="bar"><div style="width:${100 * (j.progress || 0)}%"></div></div></td><td>${esc(j.node || "")}</td><td style="max-width:360px;overflow:hidden;text-overflow:ellipsis" title="${esc(j.message)}">${esc(j.message)}</td><td>${["waiting", "queued"].includes(j.status) ? `<button class="btn danger small" data-cancel="${j.id}">Cancel</button>` : ""}</td></tr>`).join("");
  tb.querySelectorAll("tr").forEach((tr) => (tr.onclick = async () => { $("#log-title").textContent = `job ${tr.dataset.id}`; $("#job-log").textContent = await api(`/api/jobs/${tr.dataset.id}/log`); }));
  tb.querySelectorAll("[data-cancel]").forEach((b) => (b.onclick = async (e) => { e.stopPropagation(); try { await api(`/api/jobs/${b.dataset.cancel}/cancel`, { method: "POST" }); } catch (err) { toast(err.message); } }));
}
setInterval(() => S.view === "cluster" && $("#app").style.display !== "none" && loadCluster(), 3000);

/* ---------------- boot ---------------- */
async function boot() {
  try { S.me = await api("/api/me"); } catch { showAuth(); return; }
  $("#auth").style.display = "none"; $("#app").style.display = "block";
  $("#avatar").textContent = S.me.email.slice(0, 2).toUpperCase();
  $("#avatar").title = S.me.email;
  $("#theme-toggle use").setAttribute("href", document.documentElement.dataset.theme === "dark" ? "#i-sun" : "#i-moon");
  connectWs();
  S.sources = await api("/api/sources").catch(() => []);
  showView(location.hash.slice(1) || "sources");
}
setAuthMode(false);
boot();
