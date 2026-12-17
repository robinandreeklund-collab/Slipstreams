// The engine that works on itself: a replay of one change the engine made to its own source, from the saved log of session 6.
// Everything on the stage is a function of the time t, so a step can be jumped to and the replay looped.
(function () {
"use strict";
const card = document.getElementById("selfCard"); if (!card) return;
const still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id), NS = "http://www.w3.org/2000/svg";
const clamp = (x) => x < 0 ? 0 : x > 1 ? 1 : x, ease = (x) => { x = clamp(x); return 1 - Math.pow(1 - x, 3); };
const svg = (n, a, to) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); if (to) to.appendChild(e); return e; };

// The steps, each with its length in seconds.
const STEPS = [["think", 6.5, "Thinks"], ["try", 5.5, "Experiments"], ["write", 5.5, "Rewrites"], ["check", 4.5, "Checks"], ["time", 6.5, "Times"], ["keep", 5, "Keeps"]];
const START = []; let TOTAL = 0; for (const s of STEPS) { START.push(TOTAL); TOTAL += s[1]; }

// The model's own words, shortened.
const IDEA = "Both stages are pure dependency waits, so the only token-preserving lever left is the memory traffic they generate. Each load's latency is paid before the next is issued.\n\nIssue every input load into registers first, then do the arithmetic in exactly the same order with the same values. The bits written are identical, but the loads are all in flight at once.";
// Per cent by which the new engine was faster with drafts, pair by pair, in the final proof.
const PAIRS = [0.215, 0.403, 0.481, 0.129, 0.285, 0.462, 0.522, 0.399, 0.160, 0.365, 0.634, 0.238, 0.356];
const median = (a) => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

// The ring: one lap is one round.
const ring = $("selfRing"), C = 150, R = 112, at = (f, r) => { const a = f * 2 * Math.PI - Math.PI / 2; return [C + (r || R) * Math.cos(a), C + (r || R) * Math.sin(a)]; };
svg("circle", { cx: C, cy: C, r: R, class: "wk-track" }, ring);
const arc = svg("circle", { cx: C, cy: C, r: R, class: "wk-arc", pathLength: 1, "stroke-dasharray": "0 1", transform: `rotate(-90 ${C} ${C})` }, ring);
const tail = Array.from({ length: 14 }, (_, i) => svg("circle", { r: (7 - i * 0.42).toFixed(2), class: "wk-comet", opacity: (0.9 * Math.pow(1 - i / 14, 2)).toFixed(3) }, ring));
const nodes = STEPS.map((s, i) => { const [x, y] = at(START[i] / TOTAL); return svg("circle", { cx: x.toFixed(1), cy: y.toFixed(1), r: 7, class: "wk-node" }, ring); });

// The timing chart: a dot a pair, above the line when the new engine was faster.
const plot = $("selfPlot"), PW = 640, PH = 230, px = (i) => 64 + i * (PW - 100) / 12, py = (g) => 190 - g * 230;
for (const g of [0, 0.2, 0.4, 0.6]) {
  svg("line", { x1: 44, x2: PW - 12, y1: py(g), y2: py(g), class: g ? "wk-grid" : "wk-zero" }, plot);
  svg("text", { x: 36, y: py(g) + 4, class: "wk-tick", "text-anchor": "end" }, plot).textContent = g ? "+" + g.toFixed(1) : "0";
}
const mid = svg("line", { x1: 44, x2: PW - 12, class: "wk-med" }, plot);
const stems = PAIRS.map((g, i) => svg("line", { x1: px(i), x2: px(i), y1: py(0), y2: py(0), class: "wk-stem" }, plot));
const dots = PAIRS.map((g, i) => { const c = svg("circle", { cx: px(i), cy: py(0), r: 6.5, class: "wk-dot" }, plot); svg("title", {}, c).textContent = `Pair ${i + 1}: +${g.toFixed(2)} %`; return c; });
PAIRS.forEach((g, i) => { svg("text", { x: px(i), y: 214, class: "wk-tick", "text-anchor": "middle" }, plot).textContent = i + 1; });

const all = (s) => Array.from(card.querySelectorAll(s));
const scenes = STEPS.map((s) => card.querySelector(`[data-scene="${s[0]}"]`)), tabs = all("[data-step]");
const reads = all(".wk-read"), tries = all(".wk-try"), code = all(".wk-code span"), checks = all(".wk-check"), text = $("selfIdea"), name = $("selfName"), num = $("selfNum"), med = $("selfMed"), won = $("selfWon"), same = $("selfSame"), gain = $("selfGain"), us = $("selfUs");
const show = (els, k, span) => els.forEach((e, i) => e.toggleAttribute("data-on", k >= i * span));

const draw = {
  think(k) { show(reads, k, 0.1); const n = Math.floor(clamp((k - 0.3) / 0.6) * IDEA.length); if (text.textContent.length !== n) text.textContent = IDEA.slice(0, n); },
  try(k) { show(tries, k, 0.36); },
  write(k) { show(code, k, 0.075); },
  check(k) { const n = Math.min(9, Math.floor(k / 0.09)); checks.forEach((e, i) => { e.toggleAttribute("data-on", i < n); e.toggleAttribute("data-run", i === n); }); same.textContent = `${n} of 9 the same`; },
  time(k) {
    let n = 0;
    PAIRS.forEach((g, i) => { const e = ease((k - i * 0.055) / 0.09), y = py(g * e); if (e > 0) n = i + 1; dots[i].setAttribute("cy", y); dots[i].setAttribute("opacity", e > 0 ? 1 : 0); stems[i].setAttribute("y2", y); });
    const m = n ? median(PAIRS.slice(0, n)) : 0; mid.setAttribute("y1", py(m)); mid.setAttribute("y2", py(m)); mid.setAttribute("opacity", n ? 1 : 0);
    med.textContent = `+${(Math.round(m * 100 + 1e-6) / 100).toFixed(2)} %`; won.textContent = `${n} of ${n} pairs faster`;
  },
  keep(k) { const e = ease(k / 0.35); gain.textContent = `+${(0.37 * e).toFixed(2)} %`; us.textContent = Math.round(3543 - 27 * e).toLocaleString("en-US"); }
};

let now = -1;
const paint = (t) => {
  let i = STEPS.length - 1; while (t < START[i]) --i;
  const k = (t - START[i]) / STEPS[i][1], f = t / TOTAL;
  if (i !== now) {
    now = i; name.textContent = STEPS[i][2]; num.textContent = `Step ${i + 1} of 6`;
    scenes.forEach((s, j) => { s.hidden = j !== i; }); tabs.forEach((b, j) => b.setAttribute("aria-pressed", j === i ? "true" : "false"));
    nodes.forEach((c, j) => { c.setAttribute("class", "wk-node" + (j <= i ? " on" : "") + (j === i ? " now" : "")); });
  }
  arc.setAttribute("stroke-dasharray", `${f.toFixed(4)} 1`);
  tail.forEach((c, j) => { const [x, y] = at(f - j * 0.0065); c.setAttribute("cx", x.toFixed(1)); c.setAttribute("cy", y.toFixed(1)); });
  draw[STEPS[i][0]](k);
};

let t = 0, last = 0, raf = 0, seen = false, held = still;
const play = $("selfPlay"), label = () => { play.textContent = held ? "Play" : "Pause"; };
const tick = (n) => { const dt = Math.min(0.1, (n - last) / 1000); last = n; t = (t + dt) % TOTAL; paint(t); raf = requestAnimationFrame(tick); };
const run = () => { cancelAnimationFrame(raf); raf = 0; if (seen && !held) { last = performance.now(); raf = requestAnimationFrame(tick); } };
// A step that is picked is shown finished and held there, so it can be read.
tabs.forEach((b, i) => b.addEventListener("click", () => { held = true; t = START[i] + STEPS[i][1] * 0.999; paint(t); label(); run(); }));
play.addEventListener("click", () => { held = !held; if (!held && (t % TOTAL) > TOTAL - 0.1) t = 0; label(); run(); });
t = still ? TOTAL * 0.9999 : 0; paint(t); label(); card.setAttribute("data-live", "");
if (window.IntersectionObserver) new IntersectionObserver((es) => { seen = es[es.length - 1].isIntersecting; run(); }, { threshold: 0.2 }).observe(card); else { seen = true; run(); }
})();
