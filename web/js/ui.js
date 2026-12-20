import { classColor, LINE_COLOR, ZONE_COLOR } from "./draw.js";

export const $ = (sel, root = document) => root.querySelector(sel);
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sum = (o) => Object.values(o || {}).reduce((a, b) => a + b, 0);
export const fmt = (v, d = 0) => (v == null || Number.isNaN(v) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));

export function toast(msg, isError = false, ms = 4500) {
  const el = document.createElement("div");
  el.className = "toast" + (isError ? " err" : "");
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), ms);
}

export function fmtDuration(s) {
  if (s == null) return "—";
  s = Math.round(s);
  const m = Math.floor(s / 60);
  return m ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${s}s`;
}

// ------------------------------------------------------------------ settings panel
const COMMON = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat"];

export function buildSettings(container, meta, mode) {
  const names = meta.classes;
  const selected = new Set(meta.default_classes);
  const live = mode === "live";
  container.innerHTML = `
    <h3>Detection</h3>
    <label class="field"><span>Confidence threshold <b data-out="conf"></b></span>
      <input type="range" min="0.1" max="0.9" step="0.05" value="${meta.default_config.conf_threshold}" data-k="conf"></label>
    <label class="field"><span>Model input size</span>
      <select data-k="imgsz">
        <option value="320">320 px · fastest</option><option value="416">416 px</option>
        <option value="512">512 px</option><option value="640" selected>640 px · most accurate</option>
      </select></label>
    ${live ? `
    <label class="field"><span>Frame width analysed</span>
      <select data-k="live_width"><option value="480">480 px · fastest</option><option value="640" selected>640 px</option><option value="960">960 px</option></select></label>`
    : `
    <label class="field"><span>Frames analysed per second</span>
      <select data-k="target_fps"><option value="5">5 fps · fastest</option><option value="10">10 fps</option>
        <option value="15" selected>15 fps</option><option value="0">Every frame · slowest</option></select></label>`}
    <div><span class="muted small">Classes to detect</span>
      <div class="chips" data-chips="common" style="margin-top:6px"></div>
      <details><summary>All ${names.length} model classes</summary><div class="chips" data-chips="all" style="margin-top:6px"></div></details>
    </div>
    <h3>Analytics</h3>
    <label class="field"><span>Flag objects stationary for (seconds)</span>
      <input type="number" min="1" max="600" step="1" value="${meta.default_config.stationary_seconds}" data-k="stationary"></label>
    <label class="field"><span>Point used for counting</span>
      <select data-k="anchor"><option value="bottom_center">Bottom-centre of box (ground contact)</option><option value="center">Centre of box</option></select></label>
    ${meta.plates_available ? `
    <h3>Number plates</h3>
    <label class="check"><input type="checkbox" data-k="plates"> Read number plates</label>
    <div class="stack" data-plate-opts hidden>
      <label class="field"><span>Camera view</span>
        <select data-k="plate_source"><option value="vehicles">Road or wide view · plates on detected vehicles</option>
          <option value="frame">Close-up gate or parking camera · whole frame</option></select></label>
      <label class="field"><span>Plate format</span>
        <select data-k="plate_region"><option value="IN">India (uses Indian plate rules)</option><option value="ANY">Other countries</option></select></label>
      <label class="check"><input type="checkbox" data-k="blur_plates"> Blur plates in the annotated video</label>
      <p class="muted small">Plates are read on cars, motorcycles, buses and trucks near the camera: characters need to be
        about 15&nbsp;px tall${live ? ", so use the 960 px frame width" : ""}. Plate numbers are personal data: keep only what you need.</p>
    </div>` : ""}`;

  const chip = (n) => {
    const id = names.indexOf(n);
    const el = document.createElement("label");
    el.className = "chip" + (selected.has(n) ? " on" : "");
    el.innerHTML = `<span class="sw" style="background:${classColor(id)}"></span>${esc(n)}`;
    el.dataset.cls = n;
    el.onclick = (e) => {
      e.preventDefault();
      selected.has(n) ? selected.delete(n) : selected.add(n);
      container.querySelectorAll(`[data-cls="${CSS.escape(n)}"]`).forEach((c) => c.classList.toggle("on", selected.has(n)));
    };
    return el;
  };
  COMMON.filter((n) => names.includes(n)).forEach((n) => $("[data-chips=common]", container).appendChild(chip(n)));
  names.forEach((n) => $("[data-chips=all]", container).appendChild(chip(n)));

  const plates = $("[data-k=plates]", container);
  if (plates) plates.onchange = () => ($("[data-plate-opts]", container).hidden = !plates.checked);

  const conf = $("[data-k=conf]", container), out = $("[data-out=conf]", container);
  const sync = () => (out.textContent = Number(conf.value).toFixed(2));
  conf.oninput = sync; sync();

  return {
    get config() {
      const cfg = {
        conf_threshold: Number(conf.value),
        imgsz: Number($("[data-k=imgsz]", container).value),
        classes: [...selected],
        stationary_seconds: Number($("[data-k=stationary]", container).value) || 5,
        anchor: $("[data-k=anchor]", container).value,
      };
      const tf = $("[data-k=target_fps]", container);
      if (tf) cfg.target_fps = Number(tf.value);
      if (plates?.checked) {
        cfg.plates = true;
        cfg.plate_region = $("[data-k=plate_region]", container).value;
        cfg.plate_source = $("[data-k=plate_source]", container).value;
        cfg.blur_plates = $("[data-k=blur_plates]", container).checked;
      }
      return cfg;
    },
    get liveWidth() { return Number($("[data-k=live_width]", container)?.value || 640); },
    setDisabled(d) { container.querySelectorAll("input,select").forEach((i) => (i.disabled = d)); container.style.opacity = d ? 0.6 : 1; },
  };
}

// ------------------------------------------------------------------ number plates
// Cards with the stored plate image, its enhanced version and the reading.
// opts.showSession: label each card with its session (search results).
export function renderPlates(el, plates, imageUrl, opts = {}) {
  if (!plates.length) { el.innerHTML = `<p class="empty">${esc(opts.empty || "No plates")}</p>`; return; }
  el.innerHTML = plates.map((p) => {
    const others = Object.entries(p.candidates || {}).filter(([t]) => t !== p.text).map(([t, n]) => `${t} ×${n}`);
    const img = (enh) => imageUrl(p, enh);
    return `<div class="plate-card${opts.clickable ? " clickable" : ""}" data-session="${esc(p.session_id)}" data-t="${p.best_t}">
      <div class="plate-imgs">
        <figure><img loading="lazy" src="${img(false)}" alt="Plate as captured"><figcaption>as captured</figcaption></figure>
        <figure><img loading="lazy" src="${img(true)}" alt="Plate enhanced"><figcaption>enhanced</figcaption></figure>
      </div>
      <div class="plate-text${p.text ? "" : " unread"}">${p.text ? esc(p.text) : "Not readable"}</div>
      <div class="muted small">#${p.track_id} ${esc(p.class_name)} · at ${fmt(p.best_t, 1)} s${p.text ? ` · confidence ${Math.round(p.confidence * 100)}%` : ""}</div>
      <div class="muted small">${p.reads ? `${p.agreeing} of ${p.reads} readings agree` : "no confident reading"}${p.lines === 2 ? " · two-line plate" : ""}</div>
      ${others.length ? `<div class="muted small">Also read as ${esc(others.join(", "))}</div>` : ""}
      ${opts.showSession ? `<div class="small">${esc(p.source_name)} · ${new Date(p.created_at * 1000).toLocaleString()}</div>` : ""}
    </div>`;
  }).join("");
}

// ------------------------------------------------------------------ geometry toolbar + list
export function bindGeometryUI(editor, toolbarEl, listEl) {
  toolbarEl.innerHTML = `
    <button data-act="line">＋ Counting line</button>
    <button data-act="zone">＋ Zone</button>
    <button data-act="finish" class="hidden">Finish zone</button>
    <button data-act="cancel" class="hidden">Cancel</button>
    <button data-act="clear">Clear all</button>
    <span class="hint" data-hint>Draw a line across the path objects take; the arrow marks the “in” direction.</span>`;
  const hint = $("[data-hint]", toolbarEl);
  toolbarEl.onclick = (e) => {
    const act = e.target.closest("button")?.dataset.act;
    if (act === "line" || act === "zone") editor.setMode(editor.mode === act ? null : act);
    if (act === "finish") editor.finishZone();
    if (act === "cancel") editor.setMode(null);
    if (act === "clear") editor.clear();
  };
  const render = () => {
    toolbarEl.querySelectorAll("button").forEach((b) => (b.disabled = editor.locked));
    $("[data-act=line]", toolbarEl).classList.toggle("active", editor.mode === "line");
    $("[data-act=zone]", toolbarEl).classList.toggle("active", editor.mode === "zone");
    $("[data-act=finish]", toolbarEl).classList.toggle("hidden", editor.mode !== "zone");
    $("[data-act=cancel]", toolbarEl).classList.toggle("hidden", !editor.mode);
    hint.textContent = editor.locked ? "Lines and zones are fixed while analysis runs."
      : editor.mode === "line" ? "Click the two end points of the line."
      : editor.mode === "zone" ? "Click the corners; double-click, press Enter or click the first point to finish."
      : "Draw a line across the path objects take; the arrow marks the “in” direction.";

    const items = [...editor.lines.map((l) => ({ ...l, kind: "line" })), ...editor.zones.map((z) => ({ ...z, kind: "zone" }))];
    listEl.innerHTML = items.length ? "" : `<span class="muted small">None yet. Use the tools under the video.</span>`;
    for (const g of items) {
      const row = document.createElement("div");
      row.className = "geo-item";
      row.innerHTML = `<span class="sw" style="background:${g.kind === "line" ? LINE_COLOR : ZONE_COLOR}"></span>
        <input type="text" value="${esc(g.name)}" ${editor.locked ? "disabled" : ""}>
        <button class="icon" title="Remove" ${editor.locked ? "disabled" : ""}>✕</button>`;
      $("input", row).onchange = (e) => editor.rename(g.id, e.target.value.trim());
      $("button", row).onclick = () => editor.remove(g.id);
      listEl.appendChild(row);
    }
  };
  const prev = editor.onChange;
  editor.onChange = () => { prev(); render(); };
  render();
  return render;
}

// ------------------------------------------------------------------ KPIs
export function renderKpis(el, s, perf, opts = {}) {
  s = s || {};
  const g = s.groups || {};
  const lines = s.lines || [], zones = s.zones || [];
  const lin = lines.reduce((a, l) => a + l.in_total, 0), lout = lines.reduce((a, l) => a + l.out_total, 0);
  const zin = zones.reduce((a, z) => a + sum(z.entries), 0), zout = zones.reduce((a, z) => a + sum(z.exits), 0);
  const occ = zones.reduce((a, z) => a + sum(z.occupancy), 0);
  const dwell = zones.map((z) => z.avg_dwell_s).filter((v) => v != null);
  const tiles = [
    ["Unique objects", fmt(s.unique_total), opts.live ? `${fmt(s.active_total)} active now` : `avg track ${fmt(s.avg_track_duration_s, 1)} s`],
    ["People", fmt(g.people), "unique"],
    ["Vehicles", fmt(g.vehicles), `${fmt(g.two_wheelers)} two-wheelers`],
    ["Line crossings", lines.length ? `${fmt(lin)} / ${fmt(lout)}` : "—", lines.length ? "in / out" : "no line drawn"],
    ["Zone entries", zones.length ? `${fmt(zin)} / ${fmt(zout)}` : "—",
      zones.length ? (opts.live ? `${occ} inside now` : `entries / exits · dwell ${dwell.length ? fmt(dwell.reduce((a, b) => a + b) / dwell.length, 1) + " s" : "—"}`) : "no zone drawn"],
    ["Stationary", fmt(opts.live ? s.stationary_now : s.stationary_events), opts.live ? `${fmt(s.stationary_events)} alerts so far` : "alerts"],
    ["Processing", perf ? `${fmt(perf.fps, 1)} FPS` : "—", perf ? `inference ${fmt(perf.inference_ms ?? perf.avg_inference_ms, 0)} ms` : ""],
  ];
  if (s.avg_speed_kmh != null) tiles.push(["Avg speed", `${fmt(s.avg_speed_kmh, 1)} km/h`, "calibrated"]);
  if (s.plates) tiles.push(["Number plates", fmt(s.plates.plates_read), `read · ${fmt(s.plates.plates_seen)} plates found`]);
  if (opts.extra) tiles.push(...opts.extra);
  el.innerHTML = tiles.map(([l, v, sub]) => `<div class="kpi"><div class="label">${l}</div><div class="value">${v}</div><div class="sub">${sub || "&nbsp;"}</div></div>`).join("");
}

// ------------------------------------------------------------------ charts
const LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#c9d4e0", size: 12 }, margin: { l: 40, r: 10, t: 10, b: 40 },
  xaxis: { gridcolor: "#2a3441", zerolinecolor: "#2a3441" }, yaxis: { gridcolor: "#2a3441", zerolinecolor: "#2a3441", rangemode: "tozero" },
  legend: { orientation: "h", y: -0.2 }, bargap: 0.3,
};
const CFG = { displayModeBar: false, responsive: true };

function plot(el, data, layout = {}) {
  if (!window.Plotly) { el.innerHTML = `<p class="empty">Charts unavailable (Plotly failed to load).</p>`; return; }
  const empty = !data.length || data.every((t) => !(t.y || []).length);
  if (empty) { window.Plotly.purge(el); el.innerHTML = `<p class="empty">No data yet</p>`; return; }
  if (el.querySelector(".empty")) el.innerHTML = "";
  window.Plotly.react(el, data, { ...LAYOUT, ...layout, xaxis: { ...LAYOUT.xaxis, ...(layout.xaxis || {}) }, yaxis: { ...LAYOUT.yaxis, ...(layout.yaxis || {}) } }, CFG);
}

export function chartByClass(el, byClass, names) {
  const entries = Object.entries(byClass || {}).sort((a, b) => b[1] - a[1]);
  plot(el, [{
    type: "bar", x: entries.map((e) => e[0]), y: entries.map((e) => e[1]),
    marker: { color: entries.map((e) => classColor(names.indexOf(e[0]))) }, hovertemplate: "%{x}: %{y}<extra></extra>",
  }]);
}

export function chartOverTime(el, series, names) {
  const classes = [...new Set(series.flatMap((p) => Object.keys(p.active || {})))];
  const x = series.map((p) => p.t);
  const traces = classes.map((c) => ({
    type: "scatter", mode: "lines", name: `${c} (active)`, x, y: series.map((p) => p.active?.[c] || 0),
    line: { color: classColor(names.indexOf(c)), width: 2, shape: "hv" },
  }));
  traces.push({ type: "scatter", mode: "lines", name: "unique so far", x, y: series.map((p) => p.unique),
    line: { color: "#ffffff", width: 1.5, dash: "dot" } });
  if (series.some((p) => p.in || p.out)) {
    traces.push({ type: "scatter", mode: "lines", name: "crossed in", x, y: series.map((p) => p.in), line: { color: "#36c5a0", width: 1.5 } });
    traces.push({ type: "scatter", mode: "lines", name: "crossed out", x, y: series.map((p) => p.out), line: { color: "#f26b6b", width: 1.5 } });
  }
  plot(el, x.length ? traces : [], { xaxis: { ticksuffix: " s" } });
}

export function chartLines(el, lines, names) {
  if (!lines || !lines.length) { plot(el, []); el.innerHTML = `<p class="empty">No counting line was drawn</p>`; return; }
  const classes = [...new Set(lines.flatMap((l) => [...Object.keys(l.in), ...Object.keys(l.out)]))];
  const x = lines.flatMap((l) => [`${l.name} · in`, `${l.name} · out`]);
  const traces = classes.map((c) => ({
    type: "bar", name: c, x, y: lines.flatMap((l) => [l.in[c] || 0, l.out[c] || 0]),
    marker: { color: classColor(names.indexOf(c)) },
  }));
  plot(el, traces.length ? traces : [{ type: "bar", x, y: x.map(() => 0) }], { barmode: "stack" });
}
