// Slipstream start page: the hero flow, the reveals, the token race, the recorded chat and the chart tabs.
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
    const TA = 256 / 1621 * 12, TB = 256 / 712 * 12, CYCLE = TB + 2.2;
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
      lane('B', Math.min(256, Math.floor(t / TB * 256)), '#8b979d');
    };

    // The chat: one recorded answer, replayed at the speed it arrived and then slowed ten times.
    const TAKE = {"t":[2.7,4.0,5.1,5.1,6.3,6.3,7.5,7.5,8.6,8.6,9.8,9.8,10.9,10.9,12.1,12.1,13.3,13.3,14.4,14.4,15.6,15.6,16.8,16.8,17.9,17.9,19.1,19.1,20.3,20.3,21.5,21.5,22.6,22.6,23.8,23.8,25.0,25.0,26.1,26.1,27.3,27.3,28.5,28.5,29.7,29.7,30.8,30.8,32.0,33.2,33.2,34.4,34.4,35.6,35.6,36.7,37.8,39.1,39.1,40.2,40.2,41.5,41.5,42.5,43.7,44.9,46.1,47.2,47.2,48.4,48.4,49.5,50.7,51.9,53.1,53.1,54.3,54.3,55.5,55.5,56.7,57.9,59.0,59.0,60.2,60.2,61.4,61.4,62.6,62.6,63.8,63.8,65.0,65.0,66.2,67.3,68.5,68.5,69.7,69.7,70.9,72.1,73.3,73.3,74.5,74.5,75.8,75.8,76.9,76.9,78.1,78.1,79.3,79.3,80.5,80.5,81.8,81.8,83.0,83.0,84.2,84.2,85.4,85.4,86.6,86.6,87.8,87.8,89.0,89.0,90.2,90.2,91.4,91.4,92.7,92.7,93.8,93.8,95.0,95.0,96.3,96.3,97.5,97.5,98.8,98.8,100.0,100.0,101.2,101.2,102.4,102.4,103.6,103.6,104.8,104.8,106.0,106.0,107.2,107.2,108.4,108.4,109.7,109.7,110.9,110.9,112.1,112.1,113.3,113.3,114.5,114.5,115.8,115.8,117.0,117.0,118.1,118.1,119.4,119.4,120.5,120.5,121.8,121.8,123.0,123.0,124.2,124.2,125.4,125.4,126.6,126.6,127.8,127.8,129.0,129.0,130.3,130.3,131.5,131.5,132.7,132.7,133.9,133.9,135.1,135.1,136.3,137.4,138.6,138.6,139.8,139.8,141.0,141.0,142.2,142.2,143.4,143.4,144.7,144.7,145.8,145.8,147.1,147.1,148.3,148.3,149.5,149.5,150.7,150.7,151.9,151.9,153.1,153.1,154.3,154.3,155.6,155.6,156.7,156.7,157.9,157.9,159.1,159.1,160.4,160.4,161.6,161.6,162.8,162.8,164.0,164.0,165.2,165.2,166.4,166.4,167.6,167.6,168.8,168.8,170.0,171.2,171.2,172.3,173.5,173.5,174.7,174.7,176.0,176.0,177.2,177.2,178.4,178.4,179.6,179.6,180.8,180.8,182.1,182.1,183.3,183.3,184.5,184.5,185.7,185.7,186.9,186.9,188.1,188.1,189.3,189.3,190.5,190.5,191.7,191.7,193.0,193.0,194.2,194.2,195.4,195.4,196.6,196.6,197.8,197.8,199.0,200.2,200.2,201.4,201.4,202.5,203.7,203.7,204.9,204.9,206.1,206.1,207.3,207.3,208.6,208.6,209.8,209.8,211.0,211.0,212.2,213.3,214.5,214.5,215.7,215.7,216.9,216.9,218.2,218.2,219.3,219.3,220.6,220.6,221.8,221.8,223.0,223.0,224.2,224.2,225.4,226.6,226.6,227.8,227.8,228.9,230.1,230.1,231.3,231.3,232.6,232.6,233.8,233.8,235.0,235.0,236.2,236.2,237.4,237.4,238.6,238.6,239.9,239.9,241.1,241.1,242.3,242.3,243.6,243.6,244.8,244.8,246.0,246.0,247.2,247.2,248.4,248.4,249.7,250.9,250.9,252.1,252.1,253.3,253.3,254.4,255.6,255.6,256.8,256.8,258.0,258.0,259.2,259.2,260.4,260.4,261.6,262.8,262.8,264.0,264.0,265.1,266.3,266.3,267.5,267.5,268.7,268.7,270.0,271.1,272.3,272.3,273.5,273.5,274.7,274.7,275.9,275.9,277.1,277.1,278.3,278.3,279.5,279.5,280.7,280.7,281.9,283.1,283.1,284.3,284.3,285.6,285.6,286.7,287.9,287.9,289.1,289.1,290.3,290.3,291.5,291.5,292.8,292.8,293.9,293.9,295.1,295.1,296.4,296.4,297.6,297.6,298.8,298.8,300.0,300.0,301.2,301.2,302.4,302.4,303.7,303.7,304.9,304.9,306.1,306.1,307.3,307.3,308.5,309.7,309.7,310.9,310.9,312.0,313.2,314.4,314.4,315.7,315.7,316.9,316.9,318.0,319.2,319.2,320.5,321.7,321.7,322.9,322.9,324.0,325.2,325.2,326.4,326.4,327.7,327.7,328.9,328.9,330.2,330.2,331.4,331.4,332.7,332.7,333.9,333.9,335.1,336.4,336.4,337.6,337.6,338.8,338.8,339.9,341.1,341.1,342.4,343.6,343.6,344.8,344.8,345.9,347.1,347.1,348.4,348.4,349.6,350.9,350.9,352.0,353.2,353.2,354.4,354.4,355.6,355.6,356.9,356.9,358.1,359.3,359.3],"s":["Thinking"," Process",":","\n\n","1","."," "," **","An","alyze"," the"," Request",":**","\n","   "," *","  "," Task",":"," List"," the"," four"," SI"," base"," units",".","\n","   "," *","  "," Categories",":"," Length",","," Mass",","," Time",","," Electric"," Current",".","\n","   "," *","  "," Requirement",":"," Include"," their"," symbols",".","\n\n","2","."," "," **","Retrieve"," Knowledge",":**","\n","   "," *","  "," SI"," Base"," Units"," are"," the"," fundamental"," units"," used"," to"," measure"," physical"," quantities",".","\n","   "," *","  "," There"," are"," seven"," base"," units"," in"," total",".","\n","   "," *","  "," The"," user"," specifically"," asked"," for"," *","four","*"," specific"," categories",":"," Length",","," Mass",","," Time",","," Electric"," Current",".","\n\n","3","."," "," **","Ident","ify"," the"," Units",":**","\n","   "," *","  "," **","Length",":**"," Meter"," (","symbol",":"," m",")","\n","   "," *","  "," **","Mass",":**"," Kil","ogram"," (","symbol",":"," kg",")","\n","   "," *","  "," **","Time",":**"," Second"," (","symbol",":"," s",")","\n","   "," *","  "," **","Electric"," Current",":**"," Amp","ere"," (","symbol",":"," A",")","\n\n","4","."," "," **","Format"," the"," Output",":**","\n","   "," *","  "," Present"," the"," information"," clearly",","," matching"," the"," categories"," requested",".","\n\n","5","."," "," **","Draft"," the"," Response",":**","\n","   "," *","  "," Length",":"," Meter"," (","m",")","\n","   "," *","  "," Mass",":"," Kil","ogram"," (","kg",")","\n","   "," *","  "," Time",":"," Second"," (","s",")","\n","   "," *","  "," Electric"," Current",":"," Amp","ere"," (","A",")","\n\n","6","."," "," **","Ref","ine",":**"," Ensure"," the"," symbols"," are"," correct"," and"," the"," names"," are"," standard",".","\n\n","   "," *","  "," Length",":"," meter"," (","m",")","\n","   "," *","  "," Mass",":"," kilogram"," (","kg",")","\n","   "," *","  "," Time",":"," second"," (","s",")","\n","   "," *","  "," Electric"," current",":"," amp","ere"," (","A",")","\n\n","7","."," "," **","Final"," Polish",":**"," Present"," it"," in"," a"," list"," format"," for"," clarity",".","\n\n","   "," *","  "," Length",":"," meter"," (","m",")","\n","   "," *","  "," Mass",":"," kilogram"," (","kg",")","\n","   "," *","  "," Time",":"," second"," (","s",")","\n","   "," *","  "," Electric"," current",":"," amp","ere"," (","A",")","\n\n","   "," (","Self","-cor","rection",":"," The"," prompt"," asks"," for"," \"","four"," SI"," base"," units"," for"," length",","," mass",","," time"," and"," electric"," current","\"."," It"," implies"," listing"," the"," unit"," for"," each"," of"," these"," four"," categories","."," I"," will"," provide"," them"," clearly",".)","\n\n","   "," *","  "," Length",":"," meter"," (","m",")","\n","   "," *","  "," Mass",":"," kilogram"," (","kg",")","\n","   "," *","  "," Time",":"," second"," (","s",")","\n","   "," *","  "," Electric"," current",":"," amp","ere"," (","A",")","\n\n","   "," This"," looks"," correct",".","\n\n","8","."," "," **","Final"," Output"," Generation","**"," (","matches"," the"," thought"," process",").","\n","</think>","\n\n","Here"," are"," the"," four"," SI"," base"," units"," for"," length",","," mass",","," time",","," and"," electric"," current",","," along"," with"," their"," symbols",":","\n\n","*","  "," **","Length",":**"," meter"," (**","m","**)","\n","*","  "," **","Mass",":**"," kilogram"," (**","kg","**)","\n","*","  "," **","Time",":**"," second"," (**","s","**)","\n","*","  "," **","Electric"," current",":**"," amp","ere"," (**","A","**)"]};
    const FULL = TAKE.s.join(''), CUM = []; { let c = 0; for (const s of TAKE.s) { c += s.length; CUM.push(c); } }
    const KT = FULL.indexOf('</think>'), KA = KT + 8, END = 358;
    const pretty = (s) => s.replace(/^\s+/, '').replace(/\*\*/g, '').replace(/^\*\s+/gm, '\u2022  ');
    let chatN = -2;
    const chat = (now) => {
      const card = one('#chatCard'); if (!card) return;
      if (!still && !card.hasAttribute('data-in')) return;
      if (this.chatT0 == null) this.chatT0 = now;
      const s = still ? 0 : (now - this.chatT0) % 11000, slow = s >= 3200 && s < 7600;
      const tau = still ? 1e9 : slow ? (s - 3200) / 10 : s < 3200 ? s : 1e9;
      let n = 0; while (n < TAKE.t.length && TAKE.t[n] <= tau) n++;
      const key = n + (slow ? 10000 : 0); if (key === chatN && n === TAKE.t.length) return; chatN = key;
      const chars = n ? CUM[n - 1] : 0, th = one('#chatThink'), an = one('#chatAns'), bar = one('#chatBar');
      if (th) th.textContent = FULL.slice(Math.max(0, Math.min(chars, KT) - 420), Math.min(chars, KT));
      if (an) an.textContent = chars > KA ? pretty(FULL.slice(KA, chars)) : '';
      const ms = Math.min(END, tau), all = n === TAKE.t.length;
      if (bar) bar.style.transform = 'scaleX(' + (ms / END).toFixed(3) + ')';
      const tk = one('#chatTok'), mm = one('#chatMs'), md = one('#chatMode');
      if (tk) tk.textContent = (all ? 548 : n) + ' tokens';
      if (mm) mm.textContent = Math.round(ms) + ' ms of 358';
      if (md) md.textContent = slow ? 'Slowed 10 times' : 'Real speed';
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
      last = now; race(now); chat(now); fmt2(now);
      this.raf = requestAnimationFrame(frame);
    };
    this.raf = requestAnimationFrame(frame);
  }
  renderVals() {
    const st = this.state || {}, tab = st.tab || 'tf2';
    const A = 'var(--ac)', A2 = 'color-mix(in srgb, var(--ac) 45%, #07090a)', N = 'var(--nt)';
    const D = {
      tf2: { label: 'Qwen3.5-2B', title: 'Tokens per second through HTTP, Qwen3.5-2B, by concurrent requests', max: 28000, groups: ['1', '8', '32', '64'],
        series: [
          { name: 'Slipstream, Stream 3.5 bits', c: A, v: [1621, 7099, 18064, 26309] },
          { name: 'TensorFold 1.4.2, MLX 4-bit', c: N, v: [712, 3585, 5928, 6060] } ] },
      tf9: { label: 'Qwen3.5-9B', title: 'Tokens per second through HTTP, Qwen3.5-9B, by concurrent requests', max: 9500, groups: ['1', '8', '32', '64'],
        series: [
          { name: 'Slipstream, Stream 3.5 bits', c: A, v: [361, 2451, 5753, 8891] },
          { name: 'TensorFold 1.4.2, MLX 4-bit', c: N, v: [260, 1401, 2493, 2470], t: ['251–260', '1,348–1,401', '2,465–2,493', '2,464–2,470'] } ] },
      trt: { label: 'Against TensorRT-LLM', title: 'Tokens per second through HTTP, Qwen3.5-9B, by concurrent requests', max: 10000, groups: ['1', '8', '32', '64', '128'],
        series: [
          { name: 'Slipstream, Stream 4.0 bits', c: A, v: [329, 2219, 5282, 8776, 9526] },
          { name: 'Slipstream, MLX 4-bit', c: A2, v: [198, 1679, 4235, 5065, null], t: [null, null, null, null, 'not measured'] },
          { name: 'TensorRT-LLM 1.3.0, bf16', c: N, v: [94, 688, 2543, 4610, null], t: [null, null, null, null, 'did not run'] } ] }
    };
    const sameTf = 'The model, the RTX 5090, an idle GPU, greedy decoding, 256 tokens per request, median of 3 runs, and both engines measured through their HTTP servers.';
    const diffTf = 'Each engine runs the format it is built for: Slipstream its own Stream format at 3.5 bits per weight, coded with calibration, and TensorFold the MLX 4-bit file.';
    const clientTf = 'Slipstream was measured with its own load generator, TensorFold with another client. The two have not been compared on the same server, so read the lead at one request with that in mind; the lead at 32 and 64 is far outside what a client can change.';
    const notes = {
      tf2: [sameTf, diffTf + ' The Stream file is not smaller on disk.', 'Different clients.', clientTf + ' The figure at one request uses drafts from the model\'s own draft head; without them it is 961, which is 1.35 times TensorFold\'s 712.'],
      tf9: [sameTf, diffTf, 'Different clients.', clientTf + ' TensorFold ran two prompt types, hence the ranges; the chart draws the higher figure.'],
      trt: ['One client for both servers, the same prompts, 256 tokens per request, greedy decoding, median of 3 runs, idle GPU.',
        'TensorRT-LLM serves the unquantized bf16 model and Slipstream serves coded weights. What the coding costs in quality is measured under the Stream format.',
        'At 128 requests.', 'TensorRT-LLM did not complete a run at 128 concurrent requests on this card, and Slipstream with the MLX file was not measured there.']
    };
    const d = D[tab], n = notes[tab], H = 290, f = (v) => v.toLocaleString('en-US');
    const cell = (s, i) => (s.t && s.t[i]) || f(s.v[i]);
    return {
      accent: this.props.accent ?? '#2fd6b7',
      playReal: () => { this.chatT0 = performance.now(); },
      playSlow: () => { this.chatT0 = performance.now() - 3200; },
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
const on = (id, f) => { const e = document.getElementById(id); if (e) e.addEventListener("click", f); };
on("playReal", () => { c.chatT0 = performance.now(); });
on("playSlow", () => { c.chatT0 = performance.now() - 3200; });
const tabs = document.querySelectorAll("[data-tab]");
tabs.forEach((b) => b.addEventListener("click", () => {
  tabs.forEach((t) => t.setAttribute("aria-selected", t === b ? "true" : "false"));
  document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.getAttribute("data-panel") !== b.getAttribute("data-tab"); });
}));
})();
