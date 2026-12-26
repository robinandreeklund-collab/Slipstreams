// Slipstream start page: the hero flow, the reveals, the token race, the format and the chart tabs.
(function () {
"use strict";
class DCLogic { constructor() { this.props = {}; this.state = {}; } setState() {} }
class Component extends DCLogic {
  componentDidMount() { this.run(); }
  componentWillUnmount() { cancelAnimationFrame(this.raf); if (this.io) this.io.disconnect(); }
  run() {
    const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const deep = (sel, root, out) => { root.querySelectorAll(sel).forEach((e) => out.push(e)); root.querySelectorAll('*').forEach((n) => { if (n.shadowRoot) deep(sel, n.shadowRoot, out); }); return out; };
    const one = (sel) => deep(sel, document, [])[0] || null;
    const fmt = (v, dec) => v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });

    // Reveal on scroll, with count-up for the figures inside the revealed block.
    const count = (el) => {
      const to = parseFloat(el.getAttribute('data-count')), dec = parseInt(el.getAttribute('data-dec') || '0', 10), t0 = performance.now();
      const f = (now) => { const k = Math.min(1, (now - t0) / 1400), e = 1 - Math.pow(1 - k, 4); el.textContent = fmt(to * e, dec); if (k < 1) requestAnimationFrame(f); };
      requestAnimationFrame(f);
    };
    const show = (el) => { if (el.hasAttribute('data-in')) return; el.setAttribute('data-in', ''); if (!still) el.querySelectorAll('[data-count]').forEach(count); };
    this.io = window.IntersectionObserver ? new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { show(e.target); this.io.unobserve(e.target); } }), { threshold: 0.18 }) : null;
    const scan = () => {
      const root = one('.ss'); if (!root) return;
      if (!still && this.io && !root.hasAttribute('data-js')) {
        root.setAttribute('data-js', '');
        root.addEventListener('pointermove', (e) => { const c = e.target.closest && e.target.closest('.card'); if (!c) return; const r = c.getBoundingClientRect(); c.style.setProperty('--mx', (e.clientX - r.left) + 'px'); c.style.setProperty('--my', (e.clientY - r.top) + 'px'); });
      }
      deep('[data-rv]:not([data-obs])', document, []).forEach((el) => { el.setAttribute('data-obs', ''); if (this.io && !still) this.io.observe(el); else show(el); });
    };

    // Hero: particles flow past a body that follows the pointer. Those that fall in behind it
    // ride its slipstream: they speed up and take the accent colour.
    const P = [], body = { x: 0, y: 0, vx: 0, vy: 0 };
    let cv = null, host = null, ctx = null, W = 0, H = 0, dpr = 1, R = 60, target = null, ac = '#2fd6b7';
    const spawn = (p, any) => { p.x = any ? Math.random() * W : -20; p.y = Math.random() * H; p.px = p.x; p.py = p.y; p.s = 0.6 + Math.random() * 0.8; p.w = 0; };
    const size = () => {
      W = host.clientWidth; H = host.clientHeight; dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); R = Math.max(40, Math.min(84, H * 0.1));
      const n = Math.round(Math.min(520, W * H / 2200));
      while (P.length < n) { const p = {}; spawn(p, true); P.push(p); }
      P.length = n;
      if (!target) { body.x = W * 0.74; body.y = H * 0.4; }
    };
    const attach = () => {
      cv = one('#heroflow'); if (!cv) return false;
      host = cv.parentNode; ctx = cv.getContext('2d'); size();
      host.addEventListener('pointermove', (e) => { const r = host.getBoundingClientRect(); target = { x: e.clientX - r.left, y: e.clientY - r.top }; });
      host.addEventListener('pointerleave', () => { target = null; });
      return true;
    };
    const flow = (dt) => {
      const t = target || { x: W * 0.74, y: H * 0.4 };
      body.vx += (60 * (t.x - body.x) - 12 * body.vx) * dt; body.vy += (60 * (t.y - body.y) - 12 * body.vy) * dt;
      body.x += body.vx * dt; body.y += body.vy * dt;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.globalCompositeOperation = 'destination-out'; ctx.fillStyle = 'rgba(0,0,0,0.13)'; ctx.fillRect(0, 0, W, H);
      ctx.globalCompositeOperation = 'source-over'; ctx.lineCap = 'round';
      const R2 = R * R, L = R * 10;
      for (const p of P) {
        let dx = p.x - body.x, dy = p.y - body.y, r2 = dx * dx + dy * dy;
        if (r2 < R2) { const k = R / Math.sqrt(r2 || 1); p.x = body.x + dx * k; p.y = body.y + dy * k; dx = p.x - body.x; dy = p.y - body.y; r2 = R2; p.px = p.x; p.py = p.y; }
        const U = 150 * p.s, q = R2 / (r2 * r2);
        let u = U * (1 - q * (dx * dx - dy * dy)), v = -U * 2 * q * dx * dy;
        const inW = dx > R * 0.5 && dx < L && Math.abs(dy) < R * 0.85 * (1 - dx / L);
        p.w += ((inW ? 1 : 0) - p.w) * Math.min(1, dt * 3.5);
        u = Math.max(24, u) * (1 + 2.2 * p.w); v -= dy * 2.2 * p.w;
        p.px = p.x; p.py = p.y; p.x += u * dt; p.y += v * dt;
        if (p.x > W + 20 || p.y < -30 || p.y > H + 30) { spawn(p, false); continue; }
        const hot = p.w > 0.2;
        ctx.strokeStyle = hot ? ac : '#eef2f1'; ctx.globalAlpha = hot ? 0.4 + 0.6 * p.w : 0.34; ctx.lineWidth = hot ? 2 : 1.1;
        ctx.beginPath(); ctx.moveTo(p.px, p.py); ctx.lineTo(p.x, p.y); ctx.stroke();
      }
      ctx.globalAlpha = 0.55; ctx.strokeStyle = ac; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(body.x, body.y, R - 6, 0, Math.PI * 2); ctx.stroke();
      ctx.globalAlpha = 1;
    };

    // The race: two lanes of 256 squares fill at the two measured rates, slowed 12 times.
    const TA = 256 / 1621 * 12, TB = 256 / 961 * 12, CYCLE = TB + 2.2;
    let t0 = 0; const shown = { A: -1, B: -1 };
    const lane = (id, n, col) => {
      const c = one('#race' + id); if (!c) return;
      const w = c.clientWidth, h = c.clientHeight; if (!w) return;
      const d = Math.min(2, window.devicePixelRatio || 1);
      if (c.width !== Math.round(w * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); shown[id] = -1; }
      if (shown[id] === n) return; shown[id] = n;
      const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
      const gap = Math.max(2, w / 200), s = (w - gap * 31) / 32;
      for (let i = 0; i < 256; i++) {
        const x = (i % 32) * (s + gap), y = Math.floor(i / 32) * (s + gap);
        g.globalAlpha = 1; g.fillStyle = i < n - 1 ? col : i === n - 1 && n < 256 ? '#ffffff' : i < n ? col : 'rgba(238,242,241,0.08)';
        g.beginPath(); if (g.roundRect) g.roundRect(x, y, s, s, s * 0.22); else g.rect(x, y, s, s); g.fill();
      }
      const lab = one('#race' + id + 'n'), done = one('#race' + id + 'd');
      if (lab) lab.textContent = n + ' / 256 tokens';
      if (done) done.style.opacity = n >= 256 ? '1' : '0';
    };
    const race = (now) => {
      if (!t0) t0 = now;
      const t = still ? CYCLE : ((now - t0) / 1000) % CYCLE;
      lane('A', Math.min(256, Math.floor(t / TA * 256)), ac);
      lane('B', Math.min(256, Math.floor(t / TB * 256)), '#8fb8b0');
    };

    // The Stream format: one row of 64 weights is rotated, scaled, coded and laid out as tiles.
    const FM = (() => {
      let s = 11; const rnd = () => { s = s + 0x6D2B79F5 | 0; let x = Math.imul(s ^ s >>> 15, 1 | s); x = x + Math.imul(x ^ x >>> 7, 61 | x) ^ x; return ((x ^ x >>> 14) >>> 0) / 4294967296; };
      const N = 64, raw = [];
      for (let i = 0; i < N; i++) { let a = 0; for (let j = 0; j < 6; j++) a += rnd(); raw.push((a - 3) * 0.24); }
      [5, 13, 22, 30, 41, 49, 58].forEach((i) => { raw[i] = (rnd() < 0.5 ? -1 : 1) * (2 + 1.6 * rnd()); });
      const rot = raw.map((v) => v * (rnd() < 0.5 ? -1 : 1));
      for (let h = 1; h < N; h *= 2) for (let i = 0; i < N; i += h * 2) for (let j = i; j < i + h; j++) { const a = rot[j], b = rot[j + h]; rot[j] = a + b; rot[j + h] = a - b; }
      const mr = Math.max(...raw.map(Math.abs)), mq = Math.max(...rot.map(Math.abs)) / 8;
      const lvl = rot.map((v) => Math.max(-4, Math.min(3, Math.floor(v / 8 / mq * 4))));
      return { N, A: raw.map((v) => v / mr), B: rot.map((v) => v / 8 / mr), C: lvl.map((l) => (l + 0.5) / 4), lvl };
    })();
    let fmStep = -1, fmT0 = 0;
    const ease = (x) => x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x), mix = (a, b, k) => a + (b - a) * k;
    const fmt2 = (now) => {
      const card = one('#fmtCard'), c = one('#fmtFlow'); if (!card || !c) return;
      if (!still && !card.hasAttribute('data-in')) return;
      if (!fmT0) fmT0 = now;
      const t = still ? 6 : ((now - fmT0) / 1000) % 11.4;
      const w = c.clientWidth, h = c.clientHeight; if (!w) return;
      const d = Math.min(2, window.devicePixelRatio || 1);
      if (c.width !== Math.round(w * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
      const g = c.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
      const k1 = ease((t - 2) / 1.2), k2 = ease((t - 4.4) / 1), k3 = ease((t - 6.8) / 1.4), out = 1 - ease((t - 10.8) / 0.6);
      const pad = 8, slot = (w - 2 * pad) / FM.N, bw = Math.max(2, slot * 0.6), mid = h / 2, amp = h * 0.44;
      const ts = Math.max(6, Math.min((h - 24) / 4 - 4, (w - 2 * pad) / 16 - 4)), gw = 16 * (ts + 4) - 4, x0 = (w - gw) / 2, y0 = (h - (4 * (ts + 4) - 4)) / 2;
      g.fillStyle = '#eef2f1';
      g.globalAlpha = 0.14 * (1 - k3) * out; g.fillRect(pad, mid - 0.5, w - 2 * pad, 1);
      g.globalAlpha = 0.09 * k2 * (1 - k3) * out;
      for (let l = -4; l < 4; l++) g.fillRect(pad, mid - (l + 0.5) / 4 * amp - 0.5, w - 2 * pad, 1);
      const sweep = (t - 8.6) / 1.6, sx = x0 + sweep * (gw + ts * 2) - ts;
      for (let i = 0; i < FM.N; i++) {
        const v = mix(mix(FM.A[i], FM.B[i], k1), FM.C[i], k2), big = Math.abs(FM.A[i]) > 0.4;
        const bx = pad + i * slot + (slot - bw) / 2, bh = Math.max(1.5, Math.abs(v) * amp), by = v >= 0 ? mid - bh : mid;
        const tx = x0 + (i % 16) * (ts + 4), ty = y0 + Math.floor(i / 16) * (ts + 4);
        const x = mix(bx, tx, k3), y = mix(by, ty, k3), ww = mix(bw, ts, k3), hh = mix(bh, ts, k3);
        const read = k3 === 1 && sweep > 0 && x + ww < sx;
        g.fillStyle = k2 > 0.5 || (big && k1 < 0.5) ? ac : '#eef2f1';
        g.globalAlpha = out * (read ? 1 : mix(mix(big ? 0.95 : 0.38, 0.7, Math.max(k1, k2)), 0.22 + 0.6 * (FM.lvl[i] + 4) / 7, k3));
        g.beginPath(); if (g.roundRect) g.roundRect(x, y, ww, hh, Math.min(ww, hh) * 0.22); else g.rect(x, y, ww, hh); g.fill();
      }
      if (k3 === 1 && sweep > 0 && sweep < 1) { g.globalAlpha = 0.5 * out; g.fillStyle = '#ffffff'; g.fillRect(sx, y0 - 8, 2, 4 * (ts + 4) + 12); }
      g.globalAlpha = 1;
      const st = t < 2 ? 0 : t < 4.4 ? 1 : t < 6.8 ? 2 : 3;
      if (st !== fmStep) { fmStep = st; for (let i = 0; i < 4; i++) { const e = one('#fmtS' + i); if (e) { if (i === st || still) e.setAttribute('data-on', ''); else e.removeAttribute('data-on'); } } }
    };

    let last = 0, tick = 0;
    const frame = (now) => {
      if (tick % 45 === 0) { scan(); const r = one('.ss'); if (r) ac = getComputedStyle(r).getPropertyValue('--ac').trim() || ac; }
      tick++;
      if (!cv || !cv.isConnected) { if (attach() && !still) for (let s = 0; s < 200; s++) flow(0.016); }
      else {
        if (host.clientWidth !== W || host.clientHeight !== H) size();
        const dt = Math.min(0.033, (now - last) / 1000 || 0.016);
        if (!still) flow(dt);
      }
      last = now; race(now); fmt2(now);
      this.raf = requestAnimationFrame(frame);
    };
    this.raf = requestAnimationFrame(frame);
  }
  renderVals() {
    const st = this.state || {}, tab = st.tab || 'm2';
    const A = 'var(--ac)';
    const D = {
      m2: { label: 'Qwen3.5-2B', title: 'Tokens per second through HTTP, Qwen3.5-2B, by concurrent requests', max: 28000, groups: ['1', '8', '32', '64'],
        series: [{ name: 'Slipstream, Stream 3.5 bits', c: A, v: [1621, 7099, 18064, 26309] }] },
      m9: { label: 'Qwen3.5-9B', title: 'Tokens per second through HTTP, Qwen3.5-9B, by concurrent requests', max: 9500, groups: ['1', '8', '32', '64'],
        series: [{ name: 'Slipstream, Stream 3.5 bits', c: A, v: [361, 2451, 5753, 8891] }] }
    };
    const how = 'One RTX 5090, an idle GPU, greedy decoding, 256 tokens per request, median of 3 runs, measured through the HTTP server.';
    const notes = {
      m2: [how, 'The Stream format at 3.5 bits per weight, coded with calibration: KL 0.096 to the float model on held-out text.', 'One request.', 'The figure at one request uses drafts from the model\'s own draft head, with the same tokens; without them it is 961.'],
      m9: [how, 'The Stream format at 3.5 bits per weight, coded with calibration: KL 0.188 to the float model on held-out text.', 'One request.', 'The 9B server does not draft yet, so one request decodes one token a step.']
    };
    const d = D[tab], n = notes[tab], H = 290, f = (v) => v.toLocaleString('en-US');
    const cell = (s, i) => (s.t && s.t[i]) || f(s.v[i]);
    return {
      accent: this.props.accent ?? '#2fd6b7',
      tabs: Object.keys(D).map((k) => ({ label: D[k].label, on: k === tab ? 'true' : 'false', pick: () => this.setState({ tab: k }),
        bg: k === tab ? 'var(--ink)' : 'transparent', fg: k === tab ? 'var(--bg)' : 'var(--ink2)' })),
      chartTitle: d.title, chartAria: d.title + '. The same values are in the table below.',
      same: n[0], diffW: n[1], thirdHead: n[2], third: n[3],
      series: d.series.map((s) => ({ name: s.name, c: s.c, cells: d.groups.map((g, i) => ({ t: cell(s, i) })) })),
      groups: d.groups.map((g, i) => ({ label: g + (g === '1' ? ' request' : ' requests'), th: (i === 0 ? 'tok/s at ' : 'at ') + g, bars: d.series.map((s, si) => ({
        c: s.c, h: s.v[i] == null ? 0 : Math.max(3, Math.round(H * s.v[i] / d.max)),
        top: si === 0 ? f(s.v[i]) : '', tip: s.name + ': ' + cell(s, i) + (s.v[i] == null ? '' : ' tok/s') })) }))
    };
  }
}
const c = new Component(); c.componentDidMount();
const tabs = document.querySelectorAll("[data-tab]");
tabs.forEach((b) => b.addEventListener("click", () => {
  tabs.forEach((t) => t.setAttribute("aria-selected", t === b ? "true" : "false"));
  document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.getAttribute("data-panel") !== b.getAttribute("data-tab"); });
}));
})();
