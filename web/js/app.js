import { api, apiUrl, uploadVideo, wsUrl } from "./api.js";
import { drawDetections, GeometryEditor } from "./draw.js";
import {
  $, bindGeometryUI, buildSettings, chartByClass, chartLines, chartOverTime, esc, fmt, fmtDuration, renderKpis,
  renderPlates, toast,
} from "./ui.js";

const plateImage = (p, enhanced) =>
  apiUrl(`/api/sessions/${encodeURIComponent(p.session_id)}/plates/${p.track_id}/image${enhanced ? "?enhanced=true" : ""}`);

const state = { meta: null, sessionTimer: null, sessionId: null };

// ====================================================================== boot
async function boot() {
  window.addEventListener("hashchange", route);
  const slow = setTimeout(() => setStatus("Loading the model…"), 2500);
  for (let attempt = 0; ; attempt++) {
    try {
      state.meta = await api("/api/meta");
      break;
    } catch (e) {
      setStatus(`Server unreachable, retrying… (${e.message})`, "err");
      await new Promise((r) => setTimeout(r, Math.min(10000, 2000 * (attempt + 1))));
    }
  }
  clearTimeout(slow);
  const m = state.meta;
  const device = { CUDAExecutionProvider: "GPU (CUDA)", DmlExecutionProvider: "GPU (DirectML)", CPUExecutionProvider: "CPU" }[m.providers[0]]
    || m.providers[0]?.replace("ExecutionProvider", "") || "?";
  setStatus(`${m.model} · ${device}`, "ok");
  const lim = m.limits;
  $("#upload-limits").textContent = "MP4, MOV, AVI, MKV or WebM · processed on this computer" +
    (lim.max_upload_mb ? ` · up to ${lim.max_upload_mb} MB` : "") +
    (lim.max_video_seconds ? ` · first ${Math.round(lim.max_video_seconds)} s are analysed` : "");
  $("#about-model").textContent = `Model: ${m.model} (${m.classes.length} classes) · API version ${m.version}`;
  initAnalyze();
  initLive();
  initHistory();
  initSession();
  route();
  setInterval(async () => {
    try { await api("/api/health"); $("#server-dot").className = "dot ok"; } catch { $("#server-dot").className = "dot err"; }
  }, 30000);
}

function setStatus(text, kind = "") {
  $("#server-status").textContent = text;
  $("#server-dot").className = "dot " + kind;
}

function route() {
  const [, view = "analyze", arg] = location.hash.split("/");
  const name = ["analyze", "live", "history", "session", "about"].includes(view) ? view : "analyze";
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === name));
  clearTimeout(state.sessionTimer);
  if (!state.meta) return;
  if (name === "history") loadHistory();
  if (name === "session" && arg) openSession(arg);
}

// ====================================================================== analyze
function initAnalyze() {
  const settings = buildSettings($("[data-settings=analyze]"), state.meta, "analyze");
  const video = $("#analyze-video");
  const editor = new GeometryEditor($("#analyze-editor"));
  bindGeometryUI(editor, $("[data-geo-toolbar=analyze]"), $("[data-geo-list=analyze]"));
  const fileInput = $("#file-input"), drop = $("#dropzone"), startBtn = $("#analyze-start"), note = $("#analyze-note");
  let file = null;

  const choose = (f) => {
    if (!f) return;
    const maxMb = state.meta.limits.max_upload_mb;
    if (maxMb && f.size > maxMb * 1e6) return toast(`That file is ${(f.size / 1e6).toFixed(0)} MB; the limit is ${maxMb} MB.`, true);
    file = f;
    if (video.src) URL.revokeObjectURL(video.src);
    video.src = URL.createObjectURL(f);
    drop.classList.add("hidden");
    $("#analyze-stage-wrap").classList.remove("hidden");
    $("#analyze-file-info").textContent = `${f.name} · ${(f.size / 1e6).toFixed(1)} MB`;
    startBtn.disabled = false;
    note.textContent = "";
  };
  video.onloadedmetadata = () => {
    $("#analyze-stage").style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    video.currentTime = Math.min(0.1, video.duration / 2 || 0);
    const maxS = state.meta.limits.max_video_seconds;
    if (maxS && video.duration > maxS)
      note.textContent = `This clip is ${fmtDuration(video.duration)}; only the first ${fmtDuration(maxS)} will be analysed.`;
    editor.draw();
  };
  video.onerror = () => {
    $("#analyze-stage").style.aspectRatio = "16 / 9";
    note.textContent = "Your browser can't preview this format, but the server can still process it. Lines and zones are placed relative to the frame.";
  };
  $("#analyze-scrub").oninput = (e) => { if (video.duration) video.currentTime = (video.duration * e.target.value) / 1000; };
  fileInput.onchange = () => choose(fileInput.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("drag"); };
  drop.ondragleave = () => drop.classList.remove("drag");
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("drag"); choose(e.dataTransfer.files[0]); };
  $("#analyze-change").onclick = () => { fileInput.value = ""; fileInput.click(); };

  startBtn.onclick = async () => {
    if (!file) return;
    const config = { ...settings.config, ...editor.config };
    if (!config.classes.length) return toast("Select at least one class.", true);
    startBtn.disabled = true;
    try {
      const res = await uploadVideo(file, config, (p) => (startBtn.textContent = `Uploading… ${Math.round(p * 100)}%`));
      toast(res.note || "Upload complete. Processing has started.");
      location.hash = `#/session/${res.id}`;
    } catch (e) {
      toast(e.message, true);
    } finally {
      startBtn.disabled = false;
      startBtn.textContent = "Start processing";
    }
  };
}

// ====================================================================== live
function initLive() {
  const settings = buildSettings($("[data-settings=live]"), state.meta, "live");
  const video = $("#live-video"), overlay = $("#live-overlay"), stage = $("#live-stage");
  const editor = new GeometryEditor($("#live-editor"));
  const renderGeo = bindGeometryUI(editor, $("[data-geo-toolbar=live]"), $("[data-geo-list=live]"));
  const camBtn = $("#live-camera"), startBtn = $("#live-start"), stopBtn = $("#live-stop"), info = $("#live-info");
  const deviceSel = $("#live-device"), log = $("#live-events");
  const names = state.meta.classes;
  let stream = null, ws = null, frameW = 0, frameH = 0, series = [], lastChart = 0, rtts = [], sentAt = 0;
  const grab = document.createElement("canvas");

  renderKpis($("#live-kpis"), {}, null, { live: true });

  async function startCamera(deviceId) {
    stopCamera();
    if (!navigator.mediaDevices?.getUserMedia) return toast("Camera access needs HTTPS (or localhost) and a supported browser.", true);
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { ...(deviceId ? { deviceId: { exact: deviceId } } : {}), width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false,
      });
    } catch (e) {
      return toast(`Could not open the camera: ${e.message}`, true);
    }
    video.srcObject = stream;
    await video.play();
    $("#live-placeholder").classList.add("hidden");
    video.classList.remove("hidden");
    stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    camBtn.textContent = "Stop camera";
    startBtn.disabled = false;
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
    deviceSel.classList.toggle("hidden", cams.length < 2);
    deviceSel.innerHTML = cams.map((c, i) => `<option value="${esc(c.deviceId)}">${esc(c.label || `Camera ${i + 1}`)}</option>`).join("");
    deviceSel.value = stream.getVideoTracks()[0].getSettings().deviceId || "";
    editor.draw();
  }
  function stopCamera() {
    stopAnalysis();
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    video.classList.add("hidden");
    $("#live-placeholder").classList.remove("hidden");
    stage.style.aspectRatio = "";
    camBtn.textContent = "Start camera";
    startBtn.disabled = true;
  }
  camBtn.onclick = () => (stream ? stopCamera() : startCamera());
  deviceSel.onchange = () => startCamera(deviceSel.value);

  function sendFrame() {
    if (!ws || ws.readyState !== WebSocket.OPEN || !stream) return;
    grab.width = frameW; grab.height = frameH;
    grab.getContext("2d").drawImage(video, 0, 0, frameW, frameH);
    grab.toBlob((blob) => {
      if (blob && ws?.readyState === WebSocket.OPEN) { sentAt = performance.now(); ws.send(blob); }
    }, "image/jpeg", 0.7);
  }

  function setRunning(on) {
    editor.locked = on;
    settings.setDisabled(on);
    renderGeo();
    startBtn.classList.toggle("hidden", on);
    stopBtn.classList.toggle("hidden", !on);
    camBtn.disabled = on;
    deviceSel.disabled = on;
  }

  function addEvent(e) {
    if (log.querySelector(".small")) log.innerHTML = "";
    const geo = [...editor.lines, ...editor.zones].find((g) => g.id === e.ref_id);
    const what = e.type === "line_cross" ? `crossed ${geo?.name || e.ref_id} (${e.direction})`
      : e.type === "zone_enter" ? `entered ${geo?.name || e.ref_id}`
      : e.type === "zone_exit" ? `left ${geo?.name || e.ref_id} after ${fmt(e.value, 1)} s`
      : e.type === "plate" ? `plate ${e.ref_id} (${Math.round((e.value || 0) * 100)}%)`
      : `stationary for ${fmt(e.value, 0)} s`;
    const div = document.createElement("div");
    div.textContent = `${e.t.toFixed(1).padStart(6)}s  #${e.track_id} ${e.class_name} ${what}`;
    log.prepend(div);
    while (log.children.length > 200) log.lastChild.remove();
  }

  startBtn.onclick = () => {
    const cfg = { ...settings.config, ...editor.config };
    if (!cfg.classes.length) return toast("Select at least one class.", true);
    frameW = Math.min(settings.liveWidth, video.videoWidth) & ~1;
    frameH = Math.round((frameW * video.videoHeight) / video.videoWidth) & ~1;
    series = []; rtts = [];
    log.innerHTML = `<span class="muted small">Connecting…</span>`;
    ws = new WebSocket(wsUrl("/api/ws/live"));
    ws.binaryType = "arraybuffer";
    setRunning(true);
    ws.onopen = () => ws.send(JSON.stringify({ type: "start", config: cfg, width: frameW, height: frameH, name: "Webcam" }));
    ws.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.type === "started") {
        state.liveSession = msg.session_id;
        log.innerHTML = `<span class="muted small">Session ${msg.session_id} started${msg.max_seconds ? ` (max ${Math.round(msg.max_seconds / 60)} min)` : ""}.</span>`;
        sendFrame();
      } else if (msg.type === "result") {
        rtts.push(performance.now() - sentAt);
        if (rtts.length > 20) rtts.shift();
        const rtt = rtts.reduce((a, b) => a + b, 0) / rtts.length;
        requestAnimationFrame(sendFrame); // one frame in flight: the server sets the pace
        drawDetections(overlay, msg.objects, frameW, frameH, true, msg.plates || []);
        editor.stats = msg.stats;
        editor.draw();
        msg.events.forEach(addEvent);
        const s = msg.stats;
        info.textContent = `${fmt(1000 / rtt, 1)} FPS end-to-end · round trip ${fmt(rtt)} ms · server inference ${fmt(s.perf.inference_ms)} ms`;
        if (!series.length || s.t - series[series.length - 1].t >= 1) {
          series.push({ t: s.t, active: s.active_by_class, unique: s.unique_total,
            in: s.lines.reduce((a, l) => a + l.in_total, 0), out: s.lines.reduce((a, l) => a + l.out_total, 0) });
        }
        if (performance.now() - lastChart > 1000) {
          lastChart = performance.now();
          renderKpis($("#live-kpis"), s, { ...s.perf, fps: 1000 / rtt }, { live: true });
          chartOverTime($("#live-chart-time"), series.slice(-300), names);
          chartByClass($("#live-chart-class"), s.unique_by_class, names);
        }
      } else if (msg.type === "ended") {
        const div = document.createElement("div");
        div.innerHTML = `Session ended (${esc(msg.reason)}). <a href="#/session/${esc(msg.session_id)}">Open the report →</a>`;
        log.prepend(div);
        toast("Live session saved to history.");
      } else if (msg.type === "error") {
        toast(msg.message, true);
      }
    };
    ws.onclose = () => { ws = null; setRunning(false); drawDetections(overlay, [], 1, 1); editor.stats = null; editor.draw(); };
    ws.onerror = () => toast("Connection to the server failed.", true);
  };

  function stopAnalysis() {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "stop" }));
  }
  stopBtn.onclick = stopAnalysis;
  window.addEventListener("hashchange", () => { if (!location.hash.startsWith("#/live")) stopAnalysis(); });
}

// ====================================================================== history
function initHistory() {
  $("#history-refresh").onclick = loadHistory;
  $("#plate-search-panel").classList.toggle("hidden", !state.meta.plates_available);
  const results = $("#plate-results"), note = $("#plate-search-note");
  $("#plate-search-form").onsubmit = async (e) => {
    e.preventDefault();
    const q = $("#plate-search").value.trim();
    if (!/[a-z0-9]/i.test(q)) { results.innerHTML = ""; note.textContent = "Enter part of a plate number."; return; }
    try {
      const found = await api(`/api/plates?q=${encodeURIComponent(q)}`);
      note.textContent = `${found.length} match${found.length === 1 ? "" : "es"}`;
      renderPlates(results, found, plateImage, { showSession: true, clickable: true, empty: "No plate matches that search." });
    } catch (err) { toast(err.message, true); }
  };
  results.onclick = (e) => {
    const card = e.target.closest(".plate-card");
    if (card) location.hash = `#/session/${card.dataset.session}`;
  };
}

async function loadHistory() {
  const body = $("#history-body");
  let rows;
  try { rows = await api("/api/sessions"); } catch (e) { body.innerHTML = `<tr><td colspan="9" class="empty">${esc(e.message)}</td></tr>`; return; }
  if (!rows.length) { body.innerHTML = `<tr><td colspan="9" class="empty">No sessions yet. Analyze a video or start a live session.</td></tr>`; return; }
  body.innerHTML = rows.map((s) => {
    const sm = s.summary || {};
    const lin = (sm.lines || []).reduce((a, l) => a + l.in_total, 0), lout = (sm.lines || []).reduce((a, l) => a + l.out_total, 0);
    return `<tr class="clickable" data-id="${s.id}">
      <td>${new Date(s.created_at * 1000).toLocaleString()}</td>
      <td>${esc(s.source_name)}</td><td>${s.source_type}</td>
      <td><span class="badge ${s.status}">${s.status}</span>${s.status === "processing" ? ` ${Math.round(s.progress * 100)}%` : ""}</td>
      <td class="num">${fmtDuration(s.duration_s)}</td>
      <td class="num">${fmt(sm.unique_total)}</td>
      <td class="num">${(sm.lines || []).length ? `${lin} / ${lout}` : "—"}</td>
      <td class="num">${fmt(s.perf?.fps ?? s.fps, 1)}</td>
      <td class="num"><button class="icon danger" data-del="${s.id}" title="Delete">✕</button></td></tr>`;
  }).join("");
  body.onclick = async (e) => {
    const del = e.target.closest("[data-del]");
    if (del) {
      e.stopPropagation();
      if (!confirm("Delete this session and its files?")) return;
      try { await api(`/api/sessions/${del.dataset.del}`, { method: "DELETE" }); loadHistory(); } catch (err) { toast(err.message, true); }
      return;
    }
    const row = e.target.closest("tr[data-id]");
    if (row) location.hash = `#/session/${row.dataset.id}`;
  };
}

// ====================================================================== session
function initSession() {
  $("#session-cancel").onclick = async () => {
    try { await api(`/api/sessions/${state.sessionId}/cancel`, { method: "POST" }); toast("Cancelling…"); } catch (e) { toast(e.message, true); }
  };
  $("#session-delete").onclick = async () => {
    if (!confirm("Delete this session and its files?")) return;
    try { await api(`/api/sessions/${state.sessionId}`, { method: "DELETE" }); location.hash = "#/history"; } catch (e) { toast(e.message, true); }
  };
}

async function openSession(id) {
  state.sessionId = id;
  const names = state.meta.classes;
  let lastProgress = null;
  const video = $("#session-video");
  video.removeAttribute("src"); video.load();
  ["chart-class", "chart-time", "chart-lines"].forEach((c) => { window.Plotly?.purge($("#" + c)); $("#" + c).innerHTML = ""; });

  const tick = async () => {
    let s;
    try { s = await api(`/api/sessions/${id}`); } catch (e) {
      $("#session-title").textContent = "Session not found";
      $("#session-error").classList.remove("hidden");
      $("#session-error").textContent = e.message;
      return false;
    }
    if (state.sessionId !== id) return false;
    const running = ["queued", "processing", "live"].includes(s.status);
    $("#session-title").textContent = s.source_name || "Session";
    $("#session-badge").className = `badge ${s.status}`;
    $("#session-badge").textContent = s.status;
    $("#session-sub").textContent = `${new Date(s.created_at * 1000).toLocaleString()} · ${s.source_type}` +
      (s.width ? ` · ${s.width}×${s.height}` : "") + (s.model ? ` · ${s.model}` : "") +
      (s.config ? ` · conf ${s.config.conf_threshold} · ${s.config.imgsz}px` : "");
    $("#session-cancel").classList.toggle("hidden", !["queued", "processing"].includes(s.status));
    $("#session-delete").classList.toggle("hidden", running);
    $("#session-error").classList.toggle("hidden", !s.error || s.status === "completed");
    $("#session-error").textContent = s.error || "";

    const pp = $("#session-progress-panel");
    pp.classList.toggle("hidden", !running);
    if (running) {
      const p = s.live?.progress ?? s.progress ?? 0;
      $("#session-progress-bar").style.width = `${Math.round(p * 100)}%`;
      $("#session-progress-label").textContent = s.status === "queued"
        ? `Queued${s.queue_position ? ` (position ${s.queue_position})` : ""}…`
        : s.status === "live" ? "Live session in progress…" : `Processing… ${Math.round(p * 100)}%`;
      const now = performance.now();
      if (lastProgress && p > lastProgress.p) {
        const rate = (p - lastProgress.p) / ((now - lastProgress.t) / 1000);
        $("#session-progress-eta").textContent = `about ${fmtDuration((1 - p) / rate)} left · ${fmt(s.live?.perf?.fps, 1)} FPS`;
      }
      if (!lastProgress || p > lastProgress.p) lastProgress = { p, t: now };
      if (s.live) renderKpis($("#session-kpis"), s.live, s.live.perf, { live: true });
      return true;
    }

    const sm = s.summary || {};
    renderKpis($("#session-kpis"), sm, s.perf, {
      extra: [["Frames analysed", fmt(s.frames_processed), `${fmtDuration(s.duration_s)} of ${s.source_type === "webcam" ? "live video" : "video"}`]],
    });
    $("#session-video-panel").classList.toggle("hidden", !s.has_video);
    if (s.has_video) video.src = apiUrl(`/api/sessions/${id}/video`) + "#t=0.1"; // #t: show a frame before play

    const dl = [
      ...(s.has_video ? [[`/api/sessions/${id}/video?download=true`, "Annotated video (MP4)", "boxes, IDs, trails, counts"]] : []),
      ...Object.entries(state.meta.reports).map(([k, d]) => [`/api/sessions/${id}/export/${k}.csv`, `${k}.csv`, d]),
    ];
    $("#session-downloads").innerHTML = dl.map(([href, t, d]) => `<a href="${apiUrl(href)}" download>${t}<span>${esc(d)}</span></a>`).join("");

    const zones = sm.zones || [];
    $("#session-zones-panel").classList.toggle("hidden", !zones.length);
    $("#session-zones").innerHTML = `<table><thead><tr><th>Zone</th><th class="num">Entries</th><th class="num">Exits</th><th class="num">Avg dwell</th></tr></thead><tbody>${
      zones.map((z) => `<tr><td>${esc(z.name)}</td><td class="num">${fmt(Object.values(z.entries).reduce((a, b) => a + b, 0))}</td>
        <td class="num">${fmt(Object.values(z.exits).reduce((a, b) => a + b, 0))}</td><td class="num">${z.avg_dwell_s == null ? "—" : fmt(z.avg_dwell_s, 1) + " s"}</td></tr>`).join("")}</tbody></table>`;

    chartByClass($("#chart-class"), sm.unique_by_class, names);
    chartOverTime($("#chart-time"), sm.timeseries || [], names);
    chartLines($("#chart-lines"), sm.lines, names);

    const platesOn = Boolean(s.config?.plates);
    $("#session-plates-panel").classList.toggle("hidden", !platesOn);
    if (platesOn) {
      const plates = await api(`/api/sessions/${id}/plates`);
      const read = plates.filter((p) => p.text).length;
      $("#session-plates-note").textContent = `${read} read of ${plates.length} found` +
        (s.has_video ? " · click a plate to jump to it in the video" : "") +
        (s.config.blur_plates ? " · blurred in the video" : "");
      renderPlates($("#session-plates"), plates, plateImage, {
        clickable: s.has_video, empty: "No plates were found. Plates need to be fairly close to the camera.",
      });
      $("#session-plates").onclick = (e) => {
        const card = e.target.closest(".plate-card");
        if (!card || !s.has_video) return;
        video.currentTime = Math.max(0, Number(card.dataset.t) - 0.5);
        video.scrollIntoView({ behavior: "smooth", block: "center" });
      };
    }
    return false;
  };
  // Poll only while the session is running; tick() returns false once it has rendered the final report.
  const loop = async () => {
    if (state.sessionId !== id || !location.hash.startsWith(`#/session/${id}`)) return;
    if (await tick()) state.sessionTimer = setTimeout(loop, 1500);
  };
  clearTimeout(state.sessionTimer);
  loop();
}

boot();
