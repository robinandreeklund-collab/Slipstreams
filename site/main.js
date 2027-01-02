/* Slipstream site. No dependencies. The benchmark charts are drawn from the tables in the page,
   so the table is the single source of every plotted value. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  function el(name, attrs, text) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (text != null) n.textContent = text;
    return n;
  }
  function fmt(v) { return Math.round(v).toLocaleString("en-US"); }
  var still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------------------------------------ theme */
  var root = document.documentElement, themeBtn = document.getElementById("theme");
  function isDark() {
    return root.getAttribute("data-theme")
      ? root.getAttribute("data-theme") === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  function label() { themeBtn.textContent = isDark() ? "Light" : "Dark"; }
  themeBtn.addEventListener("click", function () {
    var next = isDark() ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("slipstream-theme", next); } catch (e) {}
    label();
  });
  label();
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", label);

  /* ------------------------------------------------------------- hero
     A field of particles flows past a body. Those that fall in behind it ride its slipstream:
     they speed up and take the accent colour. The body follows the pointer on a spring. */
  (function () {
    var cv = document.getElementById("flow"), hero = cv && cv.parentNode;
    if (!cv || !cv.getContext) return;
    var ctx = cv.getContext("2d"), readout = document.getElementById("readout");
    var W = 0, H = 0, dpr = 1, R = 60, N = 0, P = [], TR = 30;
    var body = { x: 0, y: 0, vx: 0, vy: 0 }, target = null, ink = "#000", ac = "#0a0", raf = 0, last = 0, seen = true;

    function colours() {
      var cs = getComputedStyle(root);
      ink = cs.getPropertyValue("--ink").trim() || ink; ac = cs.getPropertyValue("--ac").trim() || ac;
    }
    function rest() { return { x: W * (W < 700 ? 0.7 : 0.72), y: H * (W < 700 ? 0.26 : 0.5) }; }
    function spawn(p, anywhere) {
      p.x = anywhere ? Math.random() * W : -10 - Math.random() * 40;
      p.y = Math.random() * H; p.s = 0.7 + Math.random() * 0.6; p.w = 0; p.n = 0;
      // eight bits as a dash pattern: a long dash is a one, a dot is a zero
      p.d = []; for (var b = 0; b < 8; b++) p.d.push(Math.random() < 0.5 ? 8 : 2, 5);
      p.tw = 10 + Math.round(Math.random() * 4) * 5; p.tok = Math.random() < 0.8;   // width of the token it becomes
    }
    function size() {
      var r = hero.getBoundingClientRect();
      W = r.width; H = r.height; dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      R = Math.max(34, Math.min(70, H * 0.11));
      N = Math.round(Math.min(460, W * H / 1700));
      while (P.length < N) { var p = { hx: new Float32Array(TR), hy: new Float32Array(TR) }; spawn(p, true); P.push(p); }
      P.length = N;
      var t = rest(); if (!target) { body.x = t.x; body.y = t.y; }
    }
    function step(dt) {
      var t = target || rest();
      body.vx += (100 * (t.x - body.x) - 18 * body.vx) * dt; body.vy += (100 * (t.y - body.y) - 18 * body.vy) * dt;
      body.x += body.vx * dt; body.y += body.vy * dt;
      var U = Math.max(70, W * 0.085), R2 = R * R;
      for (var i = 0; i < N; i++) {
        var p = P[i], dx = p.x - body.x, dy = p.y - body.y, r2 = dx * dx + dy * dy;
        if (r2 < R2 * 1.02) { var r = Math.sqrt(r2) || 1; dx = dx / r * R * 1.01; dy = dy / r * R * 1.01; p.x = body.x + dx; p.y = body.y + dy; r2 = R2 * 1.02; }
        var r4 = r2 * r2;
        var u = 1 - R2 * (dx * dx - dy * dy) / r4, v = -2 * R2 * dx * dy / r4;
        // the slipstream: a narrow lane behind the body where the flow runs faster and draws inward
        var lane = dx > 0 ? Math.exp(-dx / (R * 12)) * Math.exp(-(dy * dy) / (R2 * 1.1)) : 0;
        p.w += (lane - p.w) * Math.min(1, dt * 6);
        var k = U * p.s * (1 + 1.6 * lane);
        p.x += u * k * dt; p.y += (v * k - dy * lane * 0.5) * dt;
        var n = p.n % TR; p.hx[n] = p.x; p.hy[n] = p.y; p.n++;
        if (p.x > W + 20 || p.y < -30 || p.y > H + 30) spawn(p, false);
      }
    }
    function pill(x, y, w, h) {
      var r = h / 2;
      ctx.beginPath();
      ctx.moveTo(x - w / 2 + r, y - r); ctx.lineTo(x + w / 2 - r, y - r);
      ctx.arc(x + w / 2 - r, y, r, -Math.PI / 2, Math.PI / 2);
      ctx.lineTo(x - w / 2 + r, y + r);
      ctx.arc(x - w / 2 + r, y, r, Math.PI / 2, Math.PI * 1.5);
      ctx.stroke();
    }
    // Upstream the flow is bits: each particle trails eight of them as dashes and dots.
    // In the slipstream the bits close up into tokens: small outlined pills in the accent colour.
    function draw() {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.lineCap = "round";
      for (var i = 0; i < N; i++) {
        var p = P[i], len = Math.min(p.n, TR); if (len < 2) continue;
        var hx = p.hx[(p.n - 1) % TR], hy = p.hy[(p.n - 1) % TR];
        if (p.w < 0.3) {
          ctx.setLineDash(p.d); ctx.strokeStyle = p.w > 0.1 ? ac : ink; ctx.lineWidth = 1.5;
          ctx.globalAlpha = (p.w > 0.1 ? 0.7 : 0.42) * (1 - p.w / 0.3);
          ctx.beginPath(); ctx.moveTo(hx, hy);
          for (var j = len - 2; j >= 0; j--) { var q = (p.n - len + j) % TR; ctx.lineTo(p.hx[q], p.hy[q]); }
          ctx.stroke();
        }
        if (p.tok && p.w > 0.16) {
          ctx.setLineDash([]); ctx.strokeStyle = ac; ctx.lineWidth = 1.2;
          ctx.globalAlpha = Math.min(1, (p.w - 0.16) * 4);
          pill(hx, hy, p.tw, 7);
        }
      }
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    function frame(now) {
      raf = 0;
      var dt = Math.min(0.033, (now - last) / 1000 || 0.016); last = now;
      step(dt); draw();
      if (seen && !still) raf = requestAnimationFrame(frame);
    }
    function start() { if (!raf && seen && !still) { last = performance.now(); raf = requestAnimationFrame(frame); } }

    colours(); size();
    for (var s = 0; s < 240; s++) step(0.016);   // settle, so the first frame is already a flow
    draw();
    if (readout) readout.textContent = "rest";
    start();

    hero.addEventListener("pointermove", function (e) {
      if (e.pointerType === "touch" || still) return;
      var r = hero.getBoundingClientRect();
      target = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (readout) readout.textContent = "wake";
    });
    hero.addEventListener("pointerleave", function () { target = null; if (readout) readout.textContent = "rest"; });
    window.addEventListener("resize", function () { size(); if (still) { for (var s = 0; s < 120; s++) step(0.016); draw(); } });
    new MutationObserver(function () { colours(); if (still) draw(); }).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", function () { colours(); if (still) draw(); });
    if ("IntersectionObserver" in window) new IntersectionObserver(function (en) { seen = en[0].isIntersecting; start(); }).observe(hero);
  })();

  /* ---------------------------------------------------------- KL bars */
  (function () {
    var cells = document.querySelectorAll("td.kl"), max = 0;
    cells.forEach(function (c) { max = Math.max(max, +c.dataset.kl); });
    cells.forEach(function (c) {
      var w = document.createElement("span"); w.className = "klbar";
      var b = document.createElement("b"); b.style.width = Math.round(120 * c.dataset.kl / max) + "px";
      var s = document.createElement("span"); s.textContent = c.textContent;
      c.textContent = ""; w.appendChild(b); w.appendChild(s); c.appendChild(w);
    });
  })();

  /* ----------------------------------------------------------- charts */
  var tip = document.getElementById("tip");

  function readTable(table) {
    var heads = [].slice.call(table.querySelectorAll("thead th.g")).map(function (th) { return th.dataset.g; });
    var series = [].slice.call(table.querySelectorAll("tbody tr")).map(function (tr) {
      return {
        slot: tr.dataset.s,
        name: tr.querySelector("th").textContent.trim(),
        cells: [].slice.call(tr.querySelectorAll("td:not(.meta)")).map(function (td) {
          var clone = td.cloneNode(true), sub = clone.querySelector("i"), extra = "";
          if (sub) { extra = sub.textContent.trim(); sub.remove(); }
          return { v: td.dataset.v === "" ? null : +td.dataset.v, text: clone.textContent.trim(), extra: extra };
        })
      };
    });
    return { heads: heads, series: series };
  }

  function niceMax(v) {
    var p = Math.pow(10, Math.floor(Math.log10(v))), m = v / p;
    var step = m <= 1.2 ? 0.25 : m <= 2.4 ? 0.5 : m <= 6 ? 1 : 2;
    return { max: Math.ceil(v / (step * p)) * step * p, step: step * p };
  }

  function draw(panel) {
    var box = panel.querySelector(".chart"), data = readTable(panel.querySelector("table.bench"));
    var W = Math.max(300, Math.round(box.clientWidth)), narrow = W < 560;
    var H = narrow ? 280 : 340, L = narrow ? 44 : 56, R = 8, T = 22, B = 46;
    var pw = W - L - R, ph = H - T - B, top = 0;
    data.series.forEach(function (s) { s.cells.forEach(function (c) { if (c.v != null) top = Math.max(top, c.v); }); });
    var ax = niceMax(top), y = function (v) { return T + ph - ph * v / ax.max; };

    box.textContent = "";
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": panel.querySelector(".chart-title").textContent + ". The same values are in the table below." });
    for (var t = 0; t <= ax.max + 1e-6; t += ax.step) {
      svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(t), y2: y(t), "class": t === 0 ? "base" : "grid" }));
      svg.appendChild(el("text", { x: L - 8, y: y(t) + 4, "text-anchor": "end" }, narrow && t >= 1000 ? (t / 1000) + "k" : fmt(t)));
    }
    var G = data.heads.length, S = data.series.length, gw = pw / G;
    var gap = 2, bw = Math.min(36, (gw * (narrow ? 0.84 : 0.7) - gap * (S - 1)) / S);
    var inner = bw * S + gap * (S - 1);

    data.heads.forEach(function (h, gi) {
      var gx = L + gw * gi, x0 = gx + (gw - inner) / 2;
      var hit = el("rect", { x: gx, y: T - 14, width: gw, height: ph + 14, "class": "hit" });
      svg.appendChild(hit);
      data.series.forEach(function (s, si) {
        var c = s.cells[gi], x = x0 + si * (bw + gap);
        if (c.v == null) {
          var tx = x + bw / 2, ty = T + ph - 8;
          svg.appendChild(el("text", { x: tx, y: ty, "class": "missing", transform: "rotate(-90 " + tx + " " + ty + ")", "dominant-baseline": "middle" }, c.text));
          return;
        }
        var yy = y(c.v), hgt = Math.max(1, T + ph - yy), r = Math.min(4, bw / 2, hgt);
        svg.appendChild(el("path", {
          d: "M" + x + " " + (T + ph) + "V" + (yy + r) + "q0 -" + r + " " + r + " -" + r + "h" + (bw - 2 * r) + "q" + r + " 0 " + r + " " + r + "V" + (T + ph) + "z",
          "class": "b" + s.slot
        }));
        // Direct value label on the leading Slipstream series only; the table carries the rest.
        if (si === 0 && !(narrow && G > 4)) svg.appendChild(el("text", { x: x + bw / 2, y: yy - 6, "text-anchor": "middle", "class": "val" }, fmt(c.v)));
      });
      svg.appendChild(el("text", { x: gx + gw / 2, y: T + ph + 20, "text-anchor": "middle", "class": "xl" }, h));

      function show(ev) {
        hit.classList.add("on");
        tip.textContent = "";
        var b = document.createElement("b");
        b.textContent = h + " concurrent " + (h === "1" ? "request" : "requests");
        tip.appendChild(b);
        data.series.forEach(function (s) {
          var c = s.cells[gi], row = document.createElement("div");
          var sw = document.createElement("i"); sw.style.setProperty("--c", "var(--s" + s.slot + ")");
          var nm = document.createElement("span"); nm.textContent = s.name;
          var em = document.createElement("em");
          em.textContent = c.v == null ? c.text : c.text + " tok/s" + (c.extra ? ", " + c.extra : "");
          row.appendChild(sw); row.appendChild(nm); row.appendChild(em); tip.appendChild(row);
        });
        tip.hidden = false;
        var tw = tip.offsetWidth, th = tip.offsetHeight;
        var px = Math.min(window.innerWidth - tw - 8, Math.max(8, ev.clientX + 14));
        var py = ev.clientY - th - 14; if (py < 8) py = ev.clientY + 18;
        tip.style.left = px + "px"; tip.style.top = py + "px";
      }
      function hide() { hit.classList.remove("on"); tip.hidden = true; }
      hit.addEventListener("pointermove", show);
      hit.addEventListener("pointerdown", show);
      hit.addEventListener("pointerleave", hide);
    });
    svg.appendChild(el("text", { x: L + pw / 2, y: H - 4, "text-anchor": "middle", "class": "ax" }, "Concurrent requests"));
    box.appendChild(svg);
  }

  var tabs = [].slice.call(document.querySelectorAll('[role="tab"]'));
  function select(tab, focus) {
    tabs.forEach(function (t) {
      var on = t === tab, p = document.getElementById(t.getAttribute("aria-controls"));
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      p.hidden = !on;
      if (on) draw(p);
    });
    if (focus) tab.focus();
  }
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () { select(t); });
    t.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") select(tabs[(i + 1) % tabs.length], true);
      if (e.key === "ArrowLeft") select(tabs[(i + tabs.length - 1) % tabs.length], true);
    });
  });
  function current() { return tabs.filter(function (t) { return t.getAttribute("aria-selected") === "true"; })[0]; }
  select(current());
  var rt;
  window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(function () { select(current()); }, 120); });
  window.addEventListener("scroll", function () { tip.hidden = true; }, { passive: true });

  /* ---------------------------------------------------------- weights */
  document.querySelectorAll(".dl").forEach(function (dl) {
    var pack = dl.querySelector(".pack"), gb = dl.querySelector(".dl-gb"); if (!pack || !gb) return;
    var to = parseFloat(gb.textContent);
    function show() {
      dl.classList.add("in"); pack.classList.add("in");
      if (still) return;
      var t0 = performance.now(), D = 1500;
      (function tick(now) {
        var k = Math.min(1, (now - t0) / D), e = 1 - Math.pow(1 - k, 4);
        gb.textContent = (to * e).toFixed(1);
        if (k < 1) requestAnimationFrame(tick);
      })(t0);
    }
    if (still || !("IntersectionObserver" in window)) show();
    else {
      var io = new IntersectionObserver(function (en) {
        if (en[0].isIntersecting) { io.disconnect(); show(); }
      }, { threshold: 0.35 });
      io.observe(dl);
    }
    dl.querySelectorAll(".parts li").forEach(function (li) {
      var seg = li.getAttribute("data-p") && pack.querySelector("." + li.getAttribute("data-p")); if (!seg) return;
      li.addEventListener("mouseenter", function () { pack.classList.add("dim"); seg.classList.add("hot"); });
      li.addEventListener("mouseleave", function () { pack.classList.remove("dim"); seg.classList.remove("hot"); });
    });
  });

  /* ------------------------------------------------------------- copy */
  document.querySelectorAll(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var text = b.parentNode.querySelector("code").textContent;
      function done() { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); }
      function fallback() {
        var ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); done(); } catch (e) {}
        ta.remove();
      }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, fallback);
      else fallback();
    });
  });
})();
