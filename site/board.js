// truetok's list for the RTX 5090 and Slipstream's own run in one figure. The list is read once a day by a job in the repository
// (.github/workflows/board.yml); /board.json is the copy that came with the page. /ours.json is our own run, and it is drawn only
// when it was made with the same version of the suite as the list. Names from the list are written as text, never as markup.
(function () {
"use strict";
const plot = document.getElementById("bdPlot"), body = document.getElementById("bdBody"); if (!plot || !body) return;
const LIVE = "https://raw.githubusercontent.com/robinandreeklund-collab/Slipstreams/board/board.json";
const el = (n, c, t) => { const e = document.createElement(n); if (c) e.className = c; if (t != null) e.textContent = t; return e; };
const f0 = (v) => v == null ? "–" : Math.round(v).toLocaleString("en-US"), ms = (v) => v == null ? "–" : v >= 1000 ? (v / 1000).toFixed(1) + " s" : Math.round(v) + " ms", pc = (v) => v.toFixed(1) + " %";
// Speeds are bars from zero. Quality and the wait differ in ways a bar from zero would hide or flatten, so they are points on a marked scale.
const AXES = {
  solo: { name: "Tokens per second with one request. Longer is faster.", show: f0 },
  c4: { name: "Tokens per second with four requests at once, all together. Longer is faster.", show: f0 },
  warm: { name: "Wait for the first token of the next turn, on a logarithmic scale. Further left is faster.", show: ms, dot: true, less: true, scale: () => ({ ticks: [10, 100, 1000, 10000], at: (v) => Math.log10(v / 8) / Math.log10(10000 / 8) }) },
  quality: { name: "Quality, the mean of five parts. The scale does not start at zero. Further right is better.", show: pc, dot: true, scale: (vs) => { const lo = Math.floor((Math.min(...vs) - 1) / 2) * 2, hi = Math.ceil((Math.max(...vs) + 0.5) / 2) * 2, t = []; for (let q = lo; q <= hi; q += 2) t.push(q); return { ticks: t, at: (v) => (v - lo) / (hi - lo) }; } }
};
let data = null, ours = null, axis = "solo"; const made = new Map();

const row = (r) => {
  const li = el("li", "bd-row"), id = el("div", "bd-id"), track = el("div", "bd-track"), mark = el("span", "bd-bar"), rank = el("span", "bd-rank"), val = el("span", "bd-val"), q = el("span", "bd-q");
  id.append(el("span", "bd-name"), el("span", "bd-ver")); track.append(mark); li.append(rank, id, track, val, q); plot.append(li);
  return { li, mark, rank, val, q, id };
};
const draw = () => {
  const A = AXES[axis], all = data.rows.concat(ours ? [ours] : []), has = all.filter((r) => r[axis] > 0).sort((a, b) => A.less ? a[axis] - b[axis] : b[axis] - a[axis]);
  const vs = has.map((r) => r[axis]), top = Math.max(...vs), sc = A.scale ? A.scale(vs) : null, at = sc ? sc.at : (v) => v / top, keep = new Set();
  has.forEach((r, i) => {
    const key = r === ours ? "ours" : r.engine + "|" + r.version; keep.add(key); if (!made.has(key)) made.set(key, row(r)); const m = made.get(key);
    m.li.classList.toggle("bd-me", r === ours); m.li.classList.toggle("bd-dotted", !!A.dot); m.li.style.setProperty("--i", i); m.mark.style.setProperty("--v", Math.max(0, Math.min(1, at(r[axis]))).toFixed(4));
    m.rank.textContent = i + 1; m.id.firstChild.textContent = r.engine; m.id.lastChild.textContent = [r.version, r.quant].filter(Boolean).join(", "); m.val.textContent = A.show(r[axis]); m.q.textContent = axis === "quality" ? f0(r.solo) + " tok/s" : pc(r.quality);
    plot.append(m.li);
  });
  made.forEach((m, k) => { if (!keep.has(k)) { m.li.remove(); made.delete(k); } });
  plot.style.setProperty("--n", has.length); document.getElementById("bdAxis").textContent = A.name; document.getElementById("bdSide").textContent = axis === "quality" ? "One request" : "Quality";
  const t = document.getElementById("bdTicks"); t.replaceChildren(...(sc ? sc.ticks.map((v) => { const s = el("span", "", A.show(v).replace(".0 %", " %").replace(".0 s", " s")); s.style.setProperty("--v", at(v).toFixed(4)); return s; }) : []));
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
  document.getElementById("bdOwn").textContent = same ? "Slipstream's figures are our own run of the same suite on our own RTX 5090. They have not been submitted to truetok, and the other engines ran on truetok's machine. Slipstream ran with its defaults: in the everyday part and with four at once, where replies are capped at 2,048 tokens or fewer, it asks the model for low reasoning effort."
    : `Slipstream is not in the figure yet: our last run used an earlier version of the suite, and figures from two versions cannot be compared. A run with version ${d.rows[0].suite} is queued.`;
  table(); draw();
};
const load = async () => {
  const [here, own] = await Promise.all([read("/board.json"), read("/ours.json")]); if (good(here)) put(here, own);
  const live = await read(LIVE); if (good(live) && (!data || live.read > data.read)) put(live, own);
};
document.querySelectorAll("[data-axis]").forEach((b) => b.addEventListener("click", () => { axis = b.getAttribute("data-axis"); document.querySelectorAll("[data-axis]").forEach((o) => o.setAttribute("aria-pressed", o === b ? "true" : "false")); if (data) draw(); }));
load();
})();
