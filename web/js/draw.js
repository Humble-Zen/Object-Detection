// Canvas drawing: the line/zone editor and the live detection overlay.

export const LINE_COLOR = "#ffd23f";
export const ZONE_COLOR = "#3ca0ff";

/** Same palette as the Python annotator: hue = class_id * 0.137. */
export function classColor(id) {
  const h = ((id * 0.137) % 1) * 6, s = 0.75, v = 1;
  const i = Math.floor(h), f = h - i, p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f));
  const [r, g, b] = [[v, t, p], [q, v, p], [p, v, t], [p, q, v], [t, p, v], [v, p, q]][i % 6];
  return `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
}

function fitCanvas(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  return { w, h, dpr };
}

function label(ctx, text, x, y, bg, dpr, fg = "#141414") {
  ctx.font = `${12 * dpr}px system-ui, sans-serif`;
  const pad = 4 * dpr, th = 16 * dpr, tw = ctx.measureText(text).width + pad * 2;
  y = Math.max(y, th);
  ctx.fillStyle = bg;
  ctx.fillRect(x, y - th, tw, th);
  ctx.fillStyle = fg;
  ctx.fillText(text, x + pad, y - 4 * dpr);
}

const sum = (o) => Object.values(o || {}).reduce((a, b) => a + b, 0);

export class GeometryEditor {
  constructor(canvas, onChange = () => {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.lines = [];
    this.zones = [];
    this.mode = null;
    this.draft = [];
    this.hover = null;
    this.seq = 0;
    this.stats = null;      // live stats (counts shown on lines/zones)
    this.locked = false;
    this.onChange = onChange;
    canvas.addEventListener("click", (e) => this._click(e));
    canvas.addEventListener("dblclick", () => this.mode === "zone" && this.finishZone());
    canvas.addEventListener("mousemove", (e) => { this.hover = this._pt(e); if (this.mode) this.draw(); });
    canvas.addEventListener("mouseleave", () => { this.hover = null; this.draw(); });
    window.addEventListener("keydown", (e) => {
      if (!this.mode) return;
      if (e.key === "Escape") this.setMode(null);
      if (e.key === "Enter" && this.mode === "zone") this.finishZone();
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  _pt(e) {
    const r = this.canvas.getBoundingClientRect();
    const c = (v) => Math.min(1, Math.max(0, v));
    return [c((e.clientX - r.left) / r.width), c((e.clientY - r.top) / r.height)];
  }

  setMode(mode) {
    if (this.locked) return;
    this.mode = mode;
    this.draft = [];
    this.canvas.classList.toggle("idle", !mode);
    this.draw();
    this.onChange();
  }

  _click(e) {
    if (!this.mode || this.locked) return;
    const p = this._pt(e);
    if (this.mode === "line") {
      this.draft.push(p);
      if (this.draft.length === 2) {
        const n = ++this.seq;
        this.lines.push({ id: `L${n}`, name: `Line ${this.lines.length + 1}`, p1: this.draft[0], p2: this.draft[1] });
        this.setMode(null);
      } else this.draw();
    } else if (this.mode === "zone") {
      const last = this.draft[this.draft.length - 1];
      if (last && Math.hypot(p[0] - last[0], p[1] - last[1]) < 0.006) return; // double-click duplicate
      const first = this.draft[0];
      if (first && this.draft.length >= 3 && Math.hypot(p[0] - first[0], p[1] - first[1]) < 0.02) return this.finishZone();
      this.draft.push(p);
      this.draw();
    }
  }

  finishZone() {
    if (this.draft.length >= 3) {
      const n = ++this.seq;
      this.zones.push({ id: `Z${n}`, name: `Zone ${this.zones.length + 1}`, points: this.draft.slice() });
    }
    this.setMode(null);
  }

  remove(id) {
    this.lines = this.lines.filter((l) => l.id !== id);
    this.zones = this.zones.filter((z) => z.id !== id);
    this.draw(); this.onChange();
  }

  rename(id, name) {
    const item = [...this.lines, ...this.zones].find((g) => g.id === id);
    if (item) { item.name = name || item.name; this.draw(); }
  }

  clear() { this.lines = []; this.zones = []; this.setMode(null); }

  get config() {
    return { lines: this.lines.map((l) => ({ ...l })), zones: this.zones.map((z) => ({ ...z })) };
  }

  draw() {
    const { w, h, dpr } = fitCanvas(this.canvas);
    const ctx = this.ctx;
    ctx.clearRect(0, 0, w, h);
    const P = ([x, y]) => [x * w, y * h];
    const zstats = Object.fromEntries((this.stats?.zones || []).map((z) => [z.id, z]));
    const lstats = Object.fromEntries((this.stats?.lines || []).map((l) => [l.id, l]));

    for (const z of this.zones) {
      ctx.beginPath();
      z.points.map(P).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = "rgba(60,160,255,0.16)";
      ctx.fill();
      ctx.lineWidth = 2 * dpr;
      ctx.strokeStyle = ZONE_COLOR;
      ctx.stroke();
      const s = zstats[z.id];
      const [x, y] = P(z.points[0]);
      label(ctx, s ? `${z.name}: ${sum(s.occupancy)} inside` : z.name, x, y - 2 * dpr, "#8cc8ff", dpr);
    }

    for (const l of this.lines) {
      const [x1, y1] = P(l.p1), [x2, y2] = P(l.p2);
      ctx.lineWidth = 3 * dpr;
      ctx.strokeStyle = LINE_COLOR;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      // arrow along the left-hand normal = "in" direction
      const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
      const nx = dy / len, ny = -dx / len, mx = (x1 + x2) / 2, my = (y1 + y2) / 2, a = 28 * dpr;
      const tx = mx + nx * a, ty = my + ny * a;
      ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(tx, ty); ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(tx - nx * 9 * dpr + ny * 6 * dpr, ty - ny * 9 * dpr - nx * 6 * dpr);
      ctx.lineTo(tx - nx * 9 * dpr - ny * 6 * dpr, ty - ny * 9 * dpr + nx * 6 * dpr);
      ctx.closePath(); ctx.fillStyle = LINE_COLOR; ctx.fill();
      const s = lstats[l.id];
      label(ctx, s ? `${l.name}  in ${s.in_total}  out ${s.out_total}` : `${l.name} (arrow = in)`, x1, y1 - 6 * dpr, LINE_COLOR, dpr);
    }

    if (this.mode && this.draft.length) {
      const pts = [...this.draft, ...(this.hover ? [this.hover] : [])].map(P);
      ctx.setLineDash([6 * dpr, 4 * dpr]);
      ctx.lineWidth = 2 * dpr;
      ctx.strokeStyle = this.mode === "line" ? LINE_COLOR : ZONE_COLOR;
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.setLineDash([]);
      for (const [x, y] of this.draft.map(P)) {
        ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, 4 * dpr, 0, Math.PI * 2); ctx.fill();
      }
    }
  }
}

/** Draws server results (boxes in frame pixels) scaled onto an overlay canvas. */
export function drawDetections(canvas, objects, frameW, frameH, showTrails = true, plates = []) {
  const { w, h, dpr } = fitCanvas(canvas);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  const sx = w / frameW, sy = h / frameH;
  for (const o of objects) {
    const col = classColor(o.class_id);
    if (showTrails && o.trail.length > 1) {
      ctx.strokeStyle = col; ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      o.trail.forEach(([x, y], i) => (i ? ctx.lineTo(x * sx, y * sy) : ctx.moveTo(x * sx, y * sy)));
      ctx.stroke();
    }
    const [x1, y1, x2, y2] = o.box;
    ctx.strokeStyle = col; ctx.lineWidth = 2 * dpr;
    ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
    let txt = `#${o.id} ${o.cls} ${o.conf.toFixed(2)}`;
    if (o.still) txt += " · still";
    else if (o.speed != null) txt += ` · ${Math.round(o.speed)} km/h`;
    else if (o.dir && o.dir !== "still") txt += ` · ${o.dir}`;
    label(ctx, txt, x1 * sx, y1 * sy - 2 * dpr, col, dpr);
    if (o.plate) label(ctx, o.plate, x1 * sx, y2 * sy + 18 * dpr, "#ffffff", dpr);
  }
  for (const p of plates) { // close-up mode: plates tracked on their own
    const [x1, y1, x2, y2] = p.box;
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5 * dpr;
    ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
    if (p.text) label(ctx, p.text, x1 * sx, y1 * sy - 2 * dpr, "#ffffff", dpr);
  }
}
