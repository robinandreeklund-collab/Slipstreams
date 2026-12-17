// truetok's list for the RTX 5090 and Slipstream's own run in one figure. The list is read once a day by a job in the repository
// (.github/workflows/board.yml); /board.json is the copy that came with the page. /ours.json is our own run, and it is drawn only
// when it was made with the same version of the suite as the list. Names from the list are written as text, never as markup.
(function () {
"use strict";
const plot = document.getElementById("bdPlot"), body = document.getElementById("bdBody"); if (!plot || !body) return;
const NS = "http://www.w3.org/2000/svg", LIVE = "https://raw.githubusercontent.com/robinandreeklund-collab/Slipstreams/board/board.json";
const svg = (n, a, to, t) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (t != null) e.textContent = t; if (to) to.appendChild(e); return e; };
const el = (n, c, t) => { const e = document.createElement(n); if (c) e.className = c; if (t != null) e.textContent = t; return e; };
const f0 = (v) => v == null ? "–" : Math.round(v).toLocaleString("en-US"), ms = (v) => v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(1) + " s" : Math.round(v) + " ms";
const AXES = {
  solo: { name: "Tokens per second, one request", show: f0, unit: " tok/s" },
  c4: { name: "Tokens per second, four requests at once", show: f0, unit: " tok/s" },
  warm: { name: "First token of the next turn, milliseconds (shorter to the right)", show: ms, unit: "", log: true }
};
let data = null, ours = null, axis = "solo";

const draw = () => {
  const A = AXES[axis], all = data.rows.concat(ours ? [ours] : []).filter((r) => r[axis] > 0 && r.quality > 0);
  const small = plot.clientWidth < 620, W = small ? 400 : 1000, H = small ? 440 : 520, L = small ? 42 : 62, R = 18, T = 18, B = 62, fs = small ? 13 : 14;
  plot.setAttribute("viewBox", `0 0 ${W} ${H}`); plot.replaceChildren();
  const qs = all.map((r) => r.quality).concat(data.reference ? [data.reference.quality] : []), y0 = Math.floor((Math.min(...qs) - 0.8) / 2) * 2, y1 = Math.ceil((Math.max(...qs) + 0.8) / 2) * 2;
  const vs = all.map((r) => r[axis]); let ticks, x;
  if (A.log) { const lo = Math.min(10, ...vs), hi = Math.max(10000, ...vs); ticks = [10, 100, 1000, 10000]; x = (v) => W - R - (Math.log(v) - Math.log(lo * 0.8)) / (Math.log(hi * 1.15) - Math.log(lo * 0.8)) * (W - L - R); }
  else { const step = 250, hi = Math.ceil((Math.max(...vs) + 40) / step) * step; ticks = []; for (let t = 0; t <= hi; t += small ? 2 * step : step) ticks.push(t); x = (v) => L + v / hi * (W - L - R); }
  const y = (q) => T + (y1 - q) / (y1 - y0) * (H - T - B);
  for (let q = y0; q <= y1; q += 2) { svg("line", { x1: L, x2: W - R, y1: y(q), y2: y(q), class: "bd-grid" }, plot); svg("text", { x: L - 10, y: y(q) + 5, "text-anchor": "end", class: "bd-tick", "font-size": fs }, plot, q + " %"); }
  ticks.forEach((t) => svg("text", { x: x(t), y: H - B + 26, "text-anchor": x(t) > W - 40 ? "end" : "middle", class: "bd-tick", "font-size": fs }, plot, A.log ? ms(t) : f0(t)));
  svg("text", { x: L, y: H - 8, class: "bd-tick", "font-size": fs }, plot, A.name);
  const box = [];
  if (data.reference) {
    const q = y(data.reference.quality); svg("line", { x1: L, x2: W - R, y1: q, y2: q, class: "bd-ref" }, plot);
    svg("text", { x: L + 8, y: q - 8, class: "bd-tick", "font-size": fs }, plot, "The model unquantized, " + data.reference.quality.toFixed(1) + " %"); box.push([L, q - 24, L + 250, q]);
  }
  const pts = all.map((r) => ({ r, x: x(r[axis]), y: y(r.quality), me: r === ours })).sort((a, b) => b.me - a.me || b.y - a.y);
  pts.forEach((p) => { const k = p.me ? 13 : 9; box.push([p.x - k, p.y - k, p.x + k, p.y + k]); });
  // Each name goes where it covers least: beside its dot, above or below it.
  pts.forEach((p) => {
    const size = p.me ? fs + 4 : fs, w = p.r.engine.length * size * 0.56 + 4, h = size + 4, k = p.me ? 18 : 13; let best = null;
    for (const [dx, dy, an] of [[k, 0, "start"], [-k, 0, "end"], [0, -k - 4, "middle"], [0, k + 8, "middle"], [k, -14, "start"], [k, 14, "start"], [-k, -14, "end"], [-k, 14, "end"]]) {
      const ax = p.x + dx, l = an === "start" ? ax : an === "end" ? ax - w : ax - w / 2, t = p.y + dy - h / 2, b = [l, t, l + w, t + h];
      let bad = (l < L ? 400 : 0) + (l + w > W ? 400 : 0) + (t < 0 ? 400 : 0); for (const o of box) bad += Math.max(0, Math.min(b[2], o[2]) - Math.max(b[0], o[0])) * Math.max(0, Math.min(b[3], o[3]) - Math.max(b[1], o[1]));
      if (!best || bad < best.bad) best = { bad, ax, ay: p.y + dy + size * 0.35, an, b };
    }
    box.push(best.b); const g = svg("g", { class: p.me ? "bd-me" : "bd-dot" }, plot);
    svg("title", {}, g, `${p.r.engine} ${p.r.version}: quality ${p.r.quality.toFixed(1)} %, ${A.show(p.r[axis])}${A.unit}`);
    svg("circle", { cx: p.x, cy: p.y, r: 22, fill: "transparent" }, g); svg("circle", { cx: p.x, cy: p.y, r: p.me ? 10 : 6, class: "bd-mark" }, g);
    svg("text", { x: best.ax, y: best.ay, "text-anchor": best.an, "font-size": size }, g, p.r.engine);
  });
};

const table = () => {
  const rows = data.rows.concat(ours ? [ours] : []).sort((a, b) => b.quality - a.quality || b.solo - a.solo);
  body.replaceChildren(...rows.map((r) => {
    const tr = el("tr", r === ours ? "bd-own" : ""), n = el("td"); n.append(el("span", "bd-name", r.engine), el("span", "bd-ver", [r.version, r.quant].filter(Boolean).join(", "))); tr.append(n);
    for (const t of [r.quality.toFixed(1) + " %", f0(r.solo), f0(r.c4), ms(r.warm), r.vram ? (r.vram / 1024).toFixed(1) + " GB" : "–"]) tr.append(el("td", "", t));
    return tr;
  }));
};

const good = (d) => d && Array.isArray(d.rows) && d.rows.length > 4 && d.rows.every((r) => typeof r.engine === "string" && r.quality > 0 && r.quality <= 100 && r.solo > 0);
const read = (u) => fetch(u, { credentials: "omit", referrerPolicy: "no-referrer" }).then((r) => r.ok ? r.json() : null).catch(() => null);
const put = (d, own) => {
  data = d; const same = own && own.quality > 0 && own.suite === d.rows[0].suite; ours = same ? own : null;
  const day = new Date(d.read.replace("Z", ":00Z")).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  document.getElementById("bdRead").textContent = "List read " + day;
  document.getElementById("bdOwn").textContent = same ? "Slipstream's figures are our own run of the same suite on our own RTX 5090. They have not been submitted to truetok, and the other engines ran on truetok's machine."
    : `Slipstream is not in the figure yet: our last run used an earlier version of the suite, and figures from two versions cannot be compared. A run with version ${d.rows[0].suite} is queued.`;
  table(); draw();
};
const load = async () => {
  const [here, own] = await Promise.all([read("/board.json"), read("/ours.json")]); if (good(here)) put(here, own);
  const live = await read(LIVE); if (good(live) && (!data || live.read > data.read)) put(live, own);
};
document.querySelectorAll("[data-axis]").forEach((b) => b.addEventListener("click", () => { axis = b.getAttribute("data-axis"); document.querySelectorAll("[data-axis]").forEach((o) => o.setAttribute("aria-pressed", o === b ? "true" : "false")); if (data) draw(); }));
let w = 0; window.addEventListener("resize", () => { if (data && plot.clientWidth !== w) { w = plot.clientWidth; draw(); } });
load();
})();
