// Slipstream chat. One module, no dependencies, no build step.
//
// Two things here are not ordinary chat-interface code, and both exist because the engine is fast.
//
//   1. Tokens arrive faster than a screen refreshes. At 1,571 tok/s a token lands every 0.64 ms, and a browser
//      repaints every 8 to 16 ms. Writing to the DOM per token would mean about 1,500 layouts a second: the page
//      would stutter and the engine would look SLOWER than it is. So every arriving piece goes into a string and
//      the DOM is written once per animation frame. The wire is still token by token; the paint is not, because
//      nothing can paint that often.
//   2. Re-rendering the whole answer as Markdown on every frame is quadratic in the length of the answer. The text
//      is therefore split at blank lines (outside code fences) into settled blocks, which are rendered once and
//      never touched again, and an open tail, which is the only part re-rendered as it grows.
//
// Nothing is asked of the engine that it would not do anyway: one request per message, no polling while a request
// is in flight, no warm-up call, and the numbers come from timestamps this page already has.

const $ = (id) => document.getElementById(id);
const el = {
  thread: $("thread"), helloP: $("hello-p"), helloCmd: $("hello-cmd"),
  status: $("status"), statusText: $("status-text"),
  input: $("composer-input"), send: $("send"), form: $("composer"), hint: $("composer-hint"),
  sheet: $("settings"), sheetToggle: $("settings-toggle"),
  models: $("models"), modelBtn: $("model-btn"), modelNow: $("model-now"), modelMenu: $("model-menu"),
  ctx: $("ctx"), ctxFill: $("ctx-fill"), ctxNum: $("ctx-num"),
  files: $("files"), attach: $("attach"), fileInput: $("file-input"),
  stats: $("stats"), statsToggle: $("stats-toggle"), statsBody: $("st-body"), statsNow: $("st-now"),
};

// ---------------------------------------------------------------- settings
const DEFAULTS = {
  system: "", temp: 0.7, top_p: 0.95, top_k: 0, max_tokens: 2048, seed: "",
  base: "", think: true, thinkOpen: false, effort: "", mistralEffort: "high", folderMode: "read", theme: "auto", switchPort: 8210,
  stats: true,
};
// Reasoning controls are model-specific. Keep the two preferences independent when switching engines.
function isMistral(info) { return info?.family === "mistral5"; }
function mistralEffort(config) { return ["low", "high", "max"].includes(config.mistralEffort) ? config.mistralEffort : "high"; }
function reasoningFields(info, config) {
  if (isMistral(info)) return { reasoning_effort: mistralEffort(config) };
  if (!config.think) return { enable_thinking: false };
  return config.effort ? { reasoning_effort: config.effort } : {};
}
function reasoningExhausted(reply) {
  return reply.why === "length" && !!reply.thought?.trim() && !reply.answer?.trim() && !reply.calls?.length;
}
function continuationThought(turn) { return turn.think || turn.content || ""; }
function matchingReasoningSource(turn, info, model, base) {
  const source = turn?.reasoningSource;
  return turn?.role === "assistant" && turn.reasoningExhausted === true && !turn.tool_calls?.length && !!continuationThought(turn).trim()
    && isMistral(info) && source?.family === "mistral5" && source.model === model && source.base === base;
}
function continuationMessages(history, turn) {
  return [...history.slice(0, -1), { role: "assistant", content: [{ type: "thinking", thinking: continuationThought(turn), closed: false }] }];
}
function mergeContinuation(previous, reply, meter, failure) {
  if (!reply.frames) return previous;
  const exhausted = !failure && reasoningExhausted(reply);
  const reasoningOnly = !!reply.thought.trim() && !reply.answer.trim();
  // Preserve the history convention for a reasoning-only turn while keeping it folded in the display.
  return { ...previous, content: reasoningOnly ? reply.thought : reply.answer, think: reply.thought || undefined,
    think_s: (previous.think_s || 0) + (reply.thought ? Math.max(0, ((reply.tThink || reply.tLast) - reply.t0) / 1000) : 0),
    meter, reasoningOnly: reasoningOnly || undefined, reasoningExhausted: exhausted || undefined,
    reasoningSource: exhausted ? previous.reasoningSource : undefined };
}
const store = {
  load(key, fallback) { try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  save(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode: run without memory */ } },
};
let cfg = { ...DEFAULTS, ...store.load("slipstream.cfg", {}) };
const saveCfg = () => store.save("slipstream.cfg", cfg);
let settingsMistral = false;

const FIELDS = [
  ["s-system", "system", "string"], ["s-temp", "temp", "number"], ["s-top-p", "top_p", "number"],
  ["s-top-k", "top_k", "number"], ["s-max", "max_tokens", "number"], ["s-seed", "seed", "string"],
  ["s-base", "base", "string"], ["s-switch-port", "switchPort", "number"],
  ["s-effort", "effort", "string"], ["s-folder-mode", "folderMode", "string"],
  ["s-think", "think", "bool"], ["s-think-open", "thinkOpen", "bool"],
];
function fieldsFromCfg() {
  for (const [id, key, kind] of FIELDS) {
    const node = $(id);
    if (id === "s-effort" && settingsMistral) node.value = mistralEffort(cfg);
    else if (id === "s-think" && settingsMistral) node.checked = true;
    else if (kind === "bool") node.checked = !!cfg[key]; else node.value = cfg[key];
  }
}
function fieldsToCfg() {
  for (const [id, key, kind] of FIELDS) {
    const node = $(id);
    if (settingsMistral && id === "s-think") continue;
    if (settingsMistral && id === "s-effort") { cfg.mistralEffort = node.value; continue; }
    if (kind === "bool") cfg[key] = node.checked;
    else if (kind === "number") { const n = node.valueAsNumber; cfg[key] = Number.isFinite(n) ? n : DEFAULTS[key]; }
    else cfg[key] = node.value;
  }
  cfg.base = cfg.base.trim().replace(/\/+$/, "");
  saveCfg();
}
function configureReasoning(info) {
  const mistral = isMistral(info);
  if (mistral === settingsMistral) return;
  settingsMistral = mistral;
  const options = mistral ? [["low", "low"], ["high", "high"], ["max", "max"]]
    : [["", "as the model was built"], ["low", "low"], ["high", "high"], ["xhigh", "as hard as it can"]];
  $("s-effort").replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  $("s-effort-help").textContent = mistral
    ? "Mistral supports low, high and max reasoning effort. High is the default."
    : "Only the Qwen4 server reads this; the others ignore the field rather than refusing it. To stop it thinking at all, use the switch below.";
  $("s-think-row").style.display = mistral ? "none" : "";
  $("s-think").disabled = mistral;
  fieldsFromCfg();
}
fieldsFromCfg();
for (const [id] of FIELDS) $(id).addEventListener("change", () => { fieldsToCfg(); fieldsFromCfg(); drawFiles(); settleHint(); ctxDraw(); syncContinueControl(); });
$("s-reset").addEventListener("click", () => {
  const { theme, stats } = cfg;                                   // neither is a decoding setting; both stay
  cfg = { ...DEFAULTS, theme, stats }; saveCfg(); fieldsFromCfg(); syncContinueControl();
});
el.sheetToggle.addEventListener("click", () => {
  const open = el.sheet.hidden;
  el.sheet.hidden = !open;
  el.sheetToggle.setAttribute("aria-expanded", String(open));
});

// ---------------------------------------------------------------- theme
function applyTheme() { document.documentElement.dataset.theme = cfg.theme; }
applyTheme();
$("theme").addEventListener("click", () => {
  cfg.theme = { auto: "light", light: "dark", dark: "auto" }[cfg.theme] || "auto";
  saveCfg(); applyTheme();
  flash(`Theme: ${cfg.theme === "auto" ? "whatever the system says" : cfg.theme}.`);
});

// ---------------------------------------------------------------- small helpers
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 0) => n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
let hintTimer = 0;
const KEYS = "Enter sends, Shift and Enter make a new line.";
// What the last reply cost, prompt and all: the engine holds the whole conversation in its context, so this is
// also roughly what the next request will carry. Said out loud only once there is a reason to care.
function used() {
  for (let i = turns.length - 1; i >= 0; i--) {
    const m = turns[i].meter;
    if (m) return (m.prompt || 0) + (m.tokens || 0);
  }
  return 0;
}
function rest() {
  const imageProblem = imageRequestProblem(true);
  if (imageProblem) return imageProblem;
  const ctx = engine.info?.context, u = used();
  if (!ctx || !u || u / ctx < 0.85) return KEYS;          // under that, the bar in the header says it
  if (u >= ctx) return `The context of ${fmt(ctx)} tokens is full. The oldest exchange has to go.`;
  const line = `${fmt(u)} of ${fmt(ctx)} tokens of context.`;
  return u / ctx > 0.85 ? line + " The oldest exchange has to go soon." : line;
}
function settleHint() { clearTimeout(hintTimer); el.hint.textContent = rest(); }
function flash(text) {
  el.hint.textContent = text;
  clearTimeout(hintTimer);
  hintTimer = setTimeout(settleHint, 3200);
}

// ---------------------------------------------------------------- Markdown
// Small on purpose: headings, fenced and inline code, lists, quotes, rules, tables, emphasis, links.
const SAFE_URL = /^(https?:\/\/|mailto:|#|\/)/i;
function inline(src) {
  const spans = [];
  let s = src.replace(/`([^`]+)`/g, (_, code) => `\u0000${spans.push(`<code>${code}</code>`) - 1}\u0000`);
  s = s.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (m, text, href) =>
    SAFE_URL.test(href) ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${text}</a>` : m);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
       .replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
       .replace(/(^|[\s(])_([^_\n]+)_(?=[\s).,;:!?]|$)/g, "$1<em>$2</em>")
       .replace(/~~([^~]+)~~/g, "<del>$1</del>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => spans[+i]);
}
function listItems(lines, ordered) {
  const items = [];
  const head = ordered ? /^(\s*)\d+[.)]\s+(.*)$/ : /^(\s*)[-*+]\s+(.*)$/;
  for (const line of lines) {
    const m = line.match(head);
    if (m && m[1].length < 2) items.push([m[2]]);
    else if (items.length) items[items.length - 1].push(line.replace(/^ {1,4}/, ""));
    else items.push([line]);
  }
  return items.map((part) => {
    const rest = part.slice(1).join("\n").trim();
    return `<li>${inline(part[0])}${rest ? blocks(rest) : ""}</li>`;
  }).join("");
}
function blocks(src) {
  const lines = src.replace(/\r\n?/g, "\n").split("\n");
  let out = "", i = 0;
  const isBreak = (l) => /^\s*$/.test(l) || /^\s*```/.test(l) || /^\s{0,3}#{1,6}\s/.test(l) || /^\s*([-*+]|\d+[.)])\s/.test(l) || /^\s*>/.test(l);
  while (i < lines.length) {
    const line = lines[i];
    if (/^\s*$/.test(line)) { i++; continue; }
    let m;
    if (/^\s*```/.test(line)) {                                   // fenced code, open fences included
      const body = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) body.push(lines[i]);
      if (i < lines.length) i++;
      out += `<div class="block"><pre><code>${esc(body.join("\n"))}</code></pre><button class="copy" type="button">copy</button></div>`;
    } else if ((m = line.match(/^\s{0,3}(#{1,6})\s+(.*)$/))) {
      const h = Math.min(m[1].length + 1, 4); i++;
      out += `<h${h}>${inline(esc(m[2].replace(/\s*#+\s*$/, "")))}</h${h}>`;
    } else if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) { i++; out += "<hr>"; }
    else if (/^\s*>/.test(line)) {
      const body = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) body.push(lines[i].replace(/^\s*>\s?/, ""));
      out += `<blockquote>${blocks(body.join("\n"))}</blockquote>`;
    } else if (/^\s*\|.*\|\s*$/.test(line) && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1] || "")) {
      const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(esc(c.trim())));
      const head = cells(line); i += 2;
      let body = "";
      for (; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++) body += `<tr>${cells(lines[i]).map((c) => `<td>${c}</td>`).join("")}</tr>`;
      out += `<table><thead><tr>${head.map((c) => `<th>${c}</th>`).join("")}</tr></thead><tbody>${body}</tbody></table>`;
    } else if (/^\s*([-*+]|\d+[.)])\s/.test(line)) {
      const ordered = /^\s*\d/.test(line), body = [];
      for (; i < lines.length && !/^\s*$/.test(lines[i]); i++) {
        if (body.length && /^\s*([-*+]|\d+[.)])\s/.test(lines[i]) && /^\s*\d/.test(lines[i]) !== ordered && !/^\s\s/.test(lines[i])) break;
        body.push(lines[i]);
      }
      out += ordered ? `<ol>${listItems(body, true)}</ol>` : `<ul>${listItems(body, false)}</ul>`;
    } else {
      const body = [line];
      for (i++; i < lines.length && !isBreak(lines[i]); i++) body.push(lines[i]);
      out += `<p>${inline(esc(body.join("\n")))}</p>`;
    }
  }
  return out;
}
// The position after the last blank line that is not inside a code fence: everything before it will never change.
function settledUpTo(text) {
  let fence = false, cut = 0;
  const lines = text.split("\n");
  for (let i = 0, at = 0; i < lines.length; i++) {
    if (/^\s*```/.test(lines[i])) fence = !fence;
    at += lines[i].length + 1;
    if (!fence && /^\s*$/.test(lines[i]) && i > 0 && !/^\s*$/.test(lines[i - 1])) cut = at;
  }
  return cut;
}
const CARET_IN = /^(P|H1|H2|H3|H4|LI|TD|BLOCKQUOTE)$/;
function tail(node) {                                             // where the caret belongs: the end of the last line
  let at = node;
  while (at.lastElementChild && CARET_IN.test(at.lastElementChild.tagName)) at = at.lastElementChild;
  return at;
}
class Prose {                                                     // a growing answer, rendered without doing it twice
  constructor(node) { this.node = node; this.settled = ""; this.at = 0; }
  write(text) {
    const cut = settledUpTo(text);
    if (cut > this.at) { this.settled += blocks(text.slice(this.at, cut)); this.at = cut; }
    this.node.innerHTML = this.settled + blocks(text.slice(this.at));
    const caret = document.createElement("span");
    caret.className = "caret";
    tail(this.node).append(caret);
  }
}
el.thread.addEventListener("click", (ev) => {
  const copy = ev.target.closest(".copy");
  if (!copy) return;
  const code = copy.parentElement.querySelector("code");
  navigator.clipboard?.writeText(code.textContent).then(() => {
    copy.textContent = "copied";
    setTimeout(() => { copy.textContent = "copy"; }, 1400);
  }, () => flash("The browser would not give the page the clipboard."));
});

// ---------------------------------------------------------------- the conversation
let turns = store.load("slipstream.chat", []);                    // [{ role, content, think?, meter? }]
let live = null;                                                  // the turn being streamed
let abort = null;

// Keep the existing small text history in localStorage, and keep large image payloads in IndexedDB.
// The image IDs in the history let us detect a missing attachment after a reload.
let storedImages = {};
let imageWrites = Promise.resolve();
let chatReady = !turns.some(t => t.images?.length);
function saveChat() {
  const snapshot = turns.slice(-200);
  const images = Object.fromEntries(snapshot.flatMap(t => t.images || []).filter(i => i.url).map(i => [i.id, i.url]));
  const text = snapshot.map(t => t.images?.length ? { ...t, images: t.images.map(({ url, ...image }) => image) } : t);
  try { localStorage.setItem("slipstream.chat", JSON.stringify(text)); }
  catch {
    flash("The browser could not save this conversation.");
    return imageWrites;
  }
  imageWrites = imageWrites.then(async () => {
    if (Object.keys(images).length === Object.keys(storedImages).length &&
        Object.keys(images).every(id => images[id] === storedImages[id])) return;
    try {
      await idb.set("chatImages", images);
      storedImages = images;
    } catch { flash("The browser could not save the image attachments for reload."); }
  });
  return imageWrites;
}
async function restoreChatImages() {
  if (chatReady) return;
  try { storedImages = await idb.get("chatImages") || {}; } catch { /* missing attachments are shown in the chat */ }
  for (const turn of turns) for (const image of turn.images || []) {
    const url = storedImages[image.id];
    if (imageDataUrl(url)) image.url = url;
  }
  chatReady = true;
}
function setEmpty() { document.body.dataset.empty = turns.length ? "0" : "1"; }

function pinned() { return window.innerHeight + window.scrollY >= document.body.scrollHeight - 90; }
function toBottom(force) { if (force || pinned()) window.scrollTo({ top: document.body.scrollHeight, behavior: "instant" }); }

const DOT = '<span class="sep">&#183;</span>';
const AGAIN = '<button class="act" type="button" data-again="1">again</button>';
const CONTINUE = '<button class="act" type="button" data-continue="1" disabled style="display:none">Continue</button>';
// Which settings produced this answer, where they were not the defaults. Two answers in one conversation can
// differ by a factor of three for no reason visible in the text, and the reason is usually here: the reply
// limit moved, or thinking went off. Recorded when the request goes out rather than when it settles, because
// the settings can be changed while an answer is arriving.
const SAID = { temp: "temperature", top_p: "top_p", top_k: "top_k", max_tokens: "reply limit", seed: "seed", effort: "reasoning" };
function offDefaults() {
  const out = [];
  for (const k of ["temp", "top_p", "top_k", "max_tokens", "seed", "effort"]) {
    const value = k === "effort" && isMistral(engine.info) ? mistralEffort(cfg) : cfg[k];
    const defaultValue = k === "effort" && isMistral(engine.info) ? DEFAULTS.mistralEffort : DEFAULTS[k];
    if (String(value) !== String(defaultValue)) out.push(`${SAID[k]} ${value === "" ? "unset" : value}`);
  }
  if (!isMistral(engine.info) && !cfg.think) out.push("thinking off");
  if (cfg.system.trim()) out.push("a system prompt");
  return out.length ? out : undefined;
}

function meterHTML(m, extra) {
  // Two measurements of the same answer, on two lines, never one quietly standing in for the other. The first is
  // what a person received, socket and all; the second is what the engine did, which excludes the socket and so
  // reads better. Both are labelled, because an unlabelled pair invites the reader to take the kinder one.
  const seen = [], bits = [];
  const both = !!m.engine && m.rate != null;
  if (m.rate != null) seen.push(`<span class="rate"><b>${fmt(m.rate)}</b> tok/s</span>`);
  if (m.ttft != null) seen.push(`<span><b>${fmt(m.ttft)}</b> ms to first token</span>`);
  if (seen.length) bits.push((both ? "as it arrived " : "") + seen.join(DOT));
  if (m.tokens != null) bits.push(`<span><b>${fmt(m.tokens)}</b> tokens</span>`);
  if (m.prompt != null) bits.push(`<span><b>${fmt(m.prompt)}</b> in the prompt</span>`);
  if (m.why === "length") bits.push(`<span>stopped at the reply limit</span>`);
  if (m.why === "abort") bits.push(`<span>stopped</span>`);
  if (extra) bits.push(extra);
  let out = `<span class="line">${bits.join(DOT)}</span>`;
  if (m.off) out += `<span class="line sub">not the defaults: ${m.off.join(", ")}</span>`;
  if (m.engine) {
    out += `<span class="line sub">by the engine's clock <b>${fmt(m.engine.rate)}</b> tok/s`
         + `${DOT}<b>${fmt(m.engine.ttft, 1)}</b> ms to first token</span>`;
  }
  return out;
}

const TOOL_SAID = { read_file: "Read", list_files: "Listed", write_file: "Wrote" };
function toolNode(turn) {
  const node = document.createElement("article");
  node.className = "turn tool";
  const card = document.createElement("details");
  card.className = "tool-card" + (turn.ok ? "" : " bad");
  card.innerHTML = `<summary class="tool-top">`
    + `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M2.5 5.5h5l1.5 2h8.5v9h-15z"/></svg>`
    + `<b class="tool-k"></b><span class="tool-p num"></span><span class="tool-n"></span></summary>`
    + `<pre class="tool-body"><code></code></pre>`;
  card.querySelector(".tool-k").textContent = turn.ok ? (TOOL_SAID[turn.name] || turn.name) : "Refused";
  card.querySelector(".tool-p").textContent = turn.args || "";
  card.querySelector(".tool-n").textContent = turn.ok ? (turn.note || "") : turn.content;
  card.querySelector(".tool-body code").textContent = turn.content;
  node.append(card);
  return node;
}

function reasoningLimitNotice(canResume = false) {
  const note = document.createElement("div");
  note.className = "note";
  note.textContent = "The model used its reply token budget on reasoning and did not produce a visible answer.";
  if (canResume) note.textContent += " Continue sends a new request and may change the answer.";
  return note;
}
function imagePreview(image) {
  const img = document.createElement("img");
  img.alt = image.name;
  img.className = "image-preview";
  img.src = image.url;
  return img;
}
function drawTurn(turn, index) {
  if (turn.role === "tool") return toolNode(turn);
  const node = document.createElement("article");
  node.className = "turn " + (turn.role === "user" ? "me" : "it");
  if (turn.role === "user") {
    if (turn.images?.length) {
      const strip = document.createElement("div");
      strip.className = "sent-images";
      for (const image of turn.images) {
        const card = document.createElement("figure");
        if (imageDataUrl(image.url)) card.append(imagePreview(image));
        const name = document.createElement("figcaption");
        name.textContent = image.url ? image.name : image.name + " (image unavailable)";
        card.append(name);
        strip.append(card);
      }
      node.append(strip);
    }
    if (turn.files?.length) {
      const strip = document.createElement("div");
      strip.className = "sent-files";
      for (const f of turn.files) {
        const chip = document.createElement("span");
        chip.className = "sent-file";
        chip.innerHTML = "<b></b><span></span>";
        chip.firstChild.textContent = f.name;
        chip.lastChild.textContent = f.note;
        strip.append(chip);
      }
      node.append(strip);
    }
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = turn.said ?? turn.content;                 // the file went to the engine, not into the bubble
    if (!body.textContent) body.remove(); else node.append(body);
  } else {
    const exhausted = turn.reasoningExhausted || reasoningExhausted({ why: turn.meter?.why, thought: turn.think, answer: turn.content, calls: turn.tool_calls });
    const reasoningOnly = exhausted || turn.reasoningOnly;
    const thought = reasoningOnly ? continuationThought(turn) : turn.think;
    if (thought) node.append(thinkNode(thought, false, turn.think_s));
    const body = document.createElement("div");
    body.className = "body prose";
    if (exhausted) body.append(reasoningLimitNotice(turn.reasoningSource?.family === "mistral5" && index === turns.length - 1));
    else if (reasoningOnly) body.textContent = "The continuation stopped before a visible answer.";
    else body.innerHTML = blocks(turn.content || "");
    node.append(body);
    if (turn.meter) {
      const meter = document.createElement("div");
      meter.className = "meter";
      const extra = index != null ? AGAIN + (turn.reasoningExhausted && turn.reasoningSource?.family === "mistral5" ? DOT + CONTINUE : "") : "";
      meter.innerHTML = meterHTML(turn.meter, extra);
      node.append(meter);
    }
  }
  return node;
}
function thinkNode(text, open, seconds) {
  const box = document.createElement("details");
  box.className = "think";
  box.open = open;
  box.innerHTML = `<summary class="think-top"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="m8 5 5 5-5 5"/></svg><span class="think-k">Thinking</span><span class="think-peek"></span></summary><div class="think-body"></div>`;
  box.querySelector(".think-body").textContent = text;
  if (seconds) box.querySelector(".think-k").textContent = `Thought for ${fmt(seconds, 1)} s`;
  return box;
}
function redraw() {
  el.thread.replaceChildren(...turns.map((t, i) => drawTurn(t, i === turns.length - 1 && t.role === "assistant" ? i : null)));
  setEmpty();
  statsDraw();
  syncContinueControl();
}
function canContinue(turn) {
  return !live && !sw.busy && engine.up && engine.base === cfg.base && folderReady && !root && !mcpServers.size && turns[turns.length - 1] === turn
    && !imageRequestProblem(false) && matchingReasoningSource(turn, engine.info, engine.model, cfg.base);
}
function syncContinueControl() {
  const turn = turns[turns.length - 1];
  for (const button of el.thread.querySelectorAll("[data-continue]")) {
    const last = el.thread.lastElementChild?.contains(button);
    const matches = last && matchingReasoningSource(turn, engine.info, engine.model, cfg.base);
    button.style.display = matches ? "" : "none";
    button.disabled = !matches || !canContinue(turn);
    button.title = root ? "Close the folder before continuing" : "Continue in a new request. The answer may differ from an uninterrupted response.";
  }
}
el.thread.addEventListener("click", (ev) => {
  const last = turns[turns.length - 1];
  if (ev.target.closest("[data-continue]")) {
    if (canContinue(last)) send(null, 0, last);
    return;
  }
  if (!ev.target.closest("[data-again]")) return;
  if (!last || last.role !== "assistant" || live) return;
  const imageProblem = imageRequestProblem(false);
  if (imageProblem) return flash(imageProblem);
  turns.pop(); redraw(); saveChat(); ctxDraw(); send(null);
});

// ---------------------------------------------------------------- the engine
let engine = { up: false, model: null, info: null, base: null };
let probeTimer = 0, probeWait = 2000;

async function probe(byHand) {
  if (live) return;                                               // never a request of our own while the engine is answering
  clearTimeout(probeTimer);
  el.status.dataset.state = "wait";
  if (byHand) el.statusText.textContent = "checking";
  const checkedBase = cfg.base;
  try {
    const res = await fetch(checkedBase + "/v1/models", { cache: "no-store" });
    if (!res.ok) throw new Error(String(res.status));
    const body = await res.json();
    const was = engine.model;
    engine.model = body?.data?.[0]?.id || "slipstream";
    if (was && was !== engine.model) perTok = 3.6;                 // another model, another tokenizer
    engine.info = await fetch(checkedBase + "/v1/info", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    engine.base = checkedBase;
    configureReasoning(engine.info);
    engine.up = true; probeWait = 2000;
    drawFiles(); syncContinueControl();
    el.status.dataset.state = "up";
    el.statusText.innerHTML = describe(true);
    el.helloP.innerHTML = describe(false);
    el.helloCmd.hidden = true;
    settleHint();
    ctxDraw();
    if (byHand || !sw.tried) swLook();
    selfLook();
  } catch {
    engine.up = false;
    drawFiles(); syncContinueControl(); settleHint();
    el.status.dataset.state = "down";
    el.statusText.textContent = "no engine";
    const where = cfg.base || location.origin;
    el.helloP.innerHTML = `No engine answering at <span class="num">${esc(where)}</span>. Start it, and this line fills in by itself.`;
    el.helloCmd.firstElementChild.textContent = "engine\\serve.exe <packed dir> 8 8212";
    el.helloCmd.hidden = false;
    el.ctx.hidden = true;
    probeWait = Math.min(probeWait * 1.6, 20000);
    probeTimer = setTimeout(probe, probeWait);
  }
}
// The engine calls every model "slipstream"; its dims say which one it is.
const NAMES = { "2048x40x248320": "Qwen4 35B-A3B" };
const modelName = (i) => isMistral(i) ? "Mistral 5 Nano" : NAMES[`${i.hidden}x${i.layers}x${i.vocab}`] || "";
// tools/selfwork.py, when it runs beside this page: the model at work on its own engine. Without it there is no link.
async function selfLook() {
  const s = await fetch("/self/status", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  $("self").hidden = !s; if (s) $("self").textContent = s.paused ? "work paused" : "at work";
}
function describe(short) {
  const i = engine.info || {};
  const name = modelName(i) || i.model || engine.model || "slipstream";
  if (short) return i.format ? `${esc(name)} &#183; ${esc(i.format)}` : esc(name);
  const parts = [];
  if (i.format) parts.push(`weights <span class="num">${esc(i.format)}</span>`);
  if (i.layers && i.hidden) parts.push(`<span class="num">${fmt(i.layers)}</span> layers of <span class="num">${fmt(i.hidden)}</span>`);
  if (i.context) parts.push(`<span class="num">${fmt(i.context)}</span> tokens of context`);
  if (i.vision === true) parts.push("image input available");
  if (i.slots) parts.push(`<span class="num">${fmt(i.slots)}</span> slot${i.slots == 1 ? "" : "s"}`);
  // serve_q4.cu reports whether a drafter is loaded. It matters to a reader because it is the difference
  // between two rates on the same model, and it is safe to say out loud because the proposals are verified
  // exactly: the tokens are the ones plain decoding would have produced, so this is a speed claim only.
  if (i.drafter) parts.push("drafting blocks while it has the engine to itself");
  if (i.device) parts.push(esc(i.device));
  return parts.length ? `<b>${esc(name)}</b> &#8212; ${parts.join(", ")}.` : `Connected to <b>${esc(name)}</b>. Ask it something.`;
}
el.status.addEventListener("click", () => probe(true));

// ------------------------------------------------------------ changing model
// The models do not fit on the card together, so one engine runs at a time and switching means stopping it and
// starting the next. A small launcher beside this page does that (ui/switch.py); it listens on its own port and
// allows this origin itself, so the engine is not changed and never sees a request it would not have seen. The
// launcher is optional: while it is not answering this control stays hidden and the page behaves as it always did.
const sw = { models: [], running: null, foreign: false, busy: false, error: null, tried: false,
             since: 0, tick: 0, took: 0 };
const swUrl = (path) => `http://127.0.0.1:${cfg.switchPort || 8210}${path}`;

async function swAsk(path, body) {
  const res = await fetch(swUrl(path), {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
  });
  return res.json();                      // the launcher answers JSON for every outcome, refusals included
}

// The launcher is a program on the reader's own machine: a page opened from another one has none to ask. And one
// that looks after an engine on another port cannot change the engine this page talks to.
const enginePort = () => { const u = new URL(cfg.base || location.origin, location.href); return Number(u.port) || (u.protocol === "https:" ? 443 : 80); };
const isLocal = () => ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);

async function swLook() {
  if (sw.busy) return;
  sw.tried = true;
  if (!isLocal()) { el.models.hidden = true; return; }
  try {
    const s = await swAsk("/models");
    if (s.port && s.port !== enginePort()) { el.models.hidden = true; return; }
    sw.models = s.models || [];
    sw.running = s.running;
    sw.foreign = !!s.foreign;
    el.models.hidden = sw.models.length === 0;
    swDraw();
  } catch {
    el.models.hidden = true;              // no launcher running: nothing to offer, and nothing to explain
  }
}

const swSecs = () => Math.round((Date.now() - sw.since) / 1000);
const swName = (id) => (sw.models.find((x) => x.id === id) || {}).label || id;

function swLabel() {
  if (sw.busy) return sw.since ? `loading \u00b7 ${swSecs()} s` : "loading\u2026";
  const m = sw.models.find((x) => x.id === sw.running);
  if (m) return m.label;
  const i = engine.info || {};            // an engine the launcher did not start: say what it is, from its own dims
  if (modelName(i)) return modelName(i);
  if (i.hidden && i.layers) return `${fmt(i.hidden)}\u00d7${fmt(i.layers)}`;
  return engine.up ? "unknown model" : "no engine";
}

function swDraw() {
  el.modelNow.textContent = swLabel();
  el.modelBtn.disabled = sw.busy;
  const rows = sw.models.map((m) => {
    const running = m.id === sw.running;
    let state = "", why = "";
    if (running) state = "running";
    else if (!m.page) { state = "no page"; why = "this build serves no chat page"; }
    else if (!m.ready) { state = "missing"; why = `no ${m.missing.join(" and ")} on disk`; }
    return `<button class="model-row" type="button" role="menuitem" data-id="${esc(m.id)}"
              ${running || !m.page || !m.ready ? "disabled" : ""}>
        <span class="model-row-k">${esc(m.label)}${state ? ` <span class="model-tag">${esc(state)}</span>` : ""}</span>
        <span class="model-row-h">${esc(why || m.note || "")}</span>
      </button>`;
  }).join("");
  const note = sw.foreign && !sw.running
    ? `<p class="model-foot">The engine answering now was not started here, so it will not be stopped from here.
       Stop it yourself first, then pick a model.</p>` : "";
  const took = sw.took && sw.running
    ? `<p class="model-foot">${esc(swName(sw.running))} was ready ${sw.took} s after the switch.</p>` : "";
  const err = sw.error ? `<p class="model-err">${esc(sw.error)}</p>` : "";
  el.modelMenu.innerHTML = rows + note + took + err;
}

function swOpen(open) {
  el.modelMenu.hidden = !open;
  el.modelBtn.setAttribute("aria-expanded", open ? "true" : "false");
  if (open) swLook();
}

el.modelBtn.addEventListener("click", () => swOpen(el.modelMenu.hidden));
document.addEventListener("click", (e) => {
  if (!el.modelMenu.hidden && !el.models.contains(e.target)) swOpen(false);
});
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !el.modelMenu.hidden) swOpen(false); });

el.modelMenu.addEventListener("click", async (e) => {
  const row = e.target.closest(".model-row");
  if (!row || row.disabled || sw.busy) return;
  const id = row.dataset.id;
  const m = sw.models.find((x) => x.id === id);

  sw.busy = true; sw.error = null; sw.since = Date.now();
  engine.up = false;
  drawFiles(); syncContinueControl(); settleHint();
  clearTimeout(probeTimer);                                  // the engine is about to go away on purpose
  el.status.dataset.state = "wait";
  el.statusText.textContent = "switching";
  el.modelBtn.disabled = true;

  // a pack that is not in the file cache is read off disk, which takes far longer than one that is. A label
  // that does not move through a minute of that reads as a hang, so the seconds are shown as they pass.
  const line = () => {
    el.modelNow.textContent = swLabel();                     // not swDraw: it would wipe the line below
    el.modelMenu.innerHTML = `<p class="model-foot">Starting <b>${esc(m.label)}</b>, ${swSecs()} s so far.
      The weights are read off disk, and the first read after a restart is much the slowest.</p>`;
  };
  line();
  clearInterval(sw.tick);
  sw.tick = setInterval(line, 1000);

  try {
    const res = await swAsk("/start", { id });
    sw.running = res.running || null;
    sw.foreign = !!res.foreign;
    sw.models = res.models || sw.models;
    if (!res.ok) sw.error = res.error || "the launcher would not start it";
  } catch (e) {
    sw.error = "the launcher stopped answering while it was starting the engine";
  }
  sw.busy = false; clearInterval(sw.tick); sw.tick = 0;
  sw.took = sw.error ? 0 : swSecs(); sw.since = 0;
  swDraw();
  if (!sw.error) swOpen(false);
  probe(true);                                               // pick up whatever is answering now
});

// ---------------------------------------------------------------- the window
// The context window is the binding constraint on this engine, not its speed: 4,096 tokens hold about six
// pages, and the thinking and the answer are charged to the same window. So it is drawn, rather than left to
// be discovered when a request comes back refused.
//
// used() above is exact, because the engine counted it. Everything added since the last answer - the turn
// being typed, a retried turn - has not been tokenized by anybody yet, so it is estimated from characters,
// and the characters-per-token ratio is CALIBRATED against the engine's own prompt_tokens as soon as there
// is one. The estimate is therefore this tokenizer's, not a guess about tokenizers in general, and it is
// still called "about" because the prompt it describes has not been built.
let perTok = 3.6;                                                 // refined the moment the engine counts for us
const FRAME = 12;                                                 // roughly the role scaffolding around one turn

// Every character this request will carry, for calibrating the estimate against the engine's own count.
function promptChars() {
  let n = cfg.system.trim().length;
  for (const t of turns) n += (t.content || "").length + FRAME;
  return n;
}

function ctxNow(withPending = true) {
  let base = 0, counted = -1;
  for (let i = turns.length - 1; i >= 0; i--) {
    const m = turns[i].meter;
    if (m) { base = (m.prompt || 0) + (m.tokens || 0); counted = i; break; }
  }
  let chars = el.input.value.length;
  for (let i = counted + 1; i < turns.length; i++) chars += (turns[i].content || "").length + FRAME;
  if (counted < 0) chars += cfg.system.trim().length;
  // An answer on its way is spending the same window, so the bar fills while it arrives rather than
  // jumping at the end. The count is the engine's own: one frame is one token.
  const flying = live ? live.frames : 0;
  if (withPending) for (const f of pending) chars += f.text.length;
  const uncountedImages = turns.slice(counted + 1).some(t => t.images?.length) ||
    (withPending && pending.some(f => f.kind === "image"));
  return { n: base + flying + Math.ceil(chars / perTok), uncountedImages,
    exact: !uncountedImages && chars === 0 && counted >= 0 && !pending.length };
}
function ctxLimit() { return engine.info?.context || 0; }

function ctxDraw() {
  const lim = ctxLimit();
  if (!lim) { el.ctx.hidden = true; return; }
  const { n, exact, uncountedImages } = ctxNow(), reply = Math.max(1, Math.round(cfg.max_tokens));
  const share = Math.min(100, (n / lim) * 100);
  el.ctx.hidden = false;
  el.ctxFill.style.width = share.toFixed(1) + "%";
  el.ctxNum.textContent = `${fmt(n)}${uncountedImages ? "+" : ""} / ${fmt(lim)}`;
  el.ctx.dataset.level = n + reply > lim ? "full" : share > 70 ? "high" : "ok";
  const about = exact ? "" : "about ";
  el.ctx.title = n + reply > lim
    ? `The conversation is ${about}${fmt(n)} tokens of ${fmt(lim)}, and the reply limit is ${fmt(reply)} on top of that. The engine will cut the reply short to fit.`
    : `The conversation is ${about}${fmt(n)} tokens of ${fmt(lim)}, leaving room for ${fmt(lim - n)}.`;
  if (uncountedImages) el.ctx.title = `About ${fmt(n)} of ${fmt(lim)} tokens, plus the new images the engine has yet to count.`;
}

function ctxTell() {
  const lim = ctxLimit();
  if (!lim) return flash("The engine has not said how big its context is.");
  const { n, exact, uncountedImages } = ctxNow(), reply = Math.max(1, Math.round(cfg.max_tokens));
  if (uncountedImages) return flash(`About ${fmt(n)} of ${fmt(lim)} tokens, plus the new images the engine has yet to count.`);
  const left = lim - n, about = exact ? "" : "about ";
  if (left <= 0) return flash(`The conversation alone is ${about}${fmt(n)} tokens, past the ${fmt(lim)} this model has. The oldest exchange has to go.`);
  if (n + reply > lim) return flash(`${fmt(n)} of ${fmt(lim)} used${exact ? "" : ", roughly"}, so a reply has ${fmt(left)} tokens, not the ${fmt(reply)} you asked for.`);
  flash(`${fmt(n)} of ${fmt(lim)} used${exact ? "" : ", roughly"}, ${fmt(left)} left, and a reply may take ${fmt(reply)} of it.`);
}
el.ctx.addEventListener("click", ctxTell);

// ---------------------------------------------------------------- files to send with a message
// A document reaches the model as text in the prompt and by no other route: the engine is never told a file
// was involved, which is why this needs nothing from it. What it DOES need is honesty about the window. Six
// pages fill it, so every chip carries its cost and a file too large is cut on purpose, in the open, rather
// than quietly dropped off the end of a prompt.
//
// Image input is available only when the connected engine explicitly advertises vision.
// The server counts images over the full request, including the conversation history.
const TEXTY = /\.(txt|md|markdown|rst|log|csv|tsv|json|ya?ml|toml|ini|cfg|conf|env|sql|html?|css|jsx?|tsx?|py|rb|go|rs|java|kt|swift|c|h|cc|cpp|hpp|cu|cuh|cs|sh|bat|ps1|lua|r|m|pl|php|vue|svelte|gitignore|dockerfile|makefile)$/i;
const IMAGE_EXT = /\.(png|jpe?g|webp|gif|bmp|tiff?|svg|avif|heic|heif|ico)$/i;
const IMAGE_MIME = /^image\/(png|jpeg|webp)$/;
const READ_CAP = 8 << 20;                                         // past this a file is not a document
const IMAGE_CAP = 4 << 20;
const IMAGE_TOTAL_CAP = 12 << 20;
const IMAGE_COUNT_CAP = 4;

let pending = [];                                                 // what will go with the next message
let fileReads = 0;
let fileQueue = Promise.resolve();

function kindOf(file) {
  if ((file.type || "").startsWith("image/") || IMAGE_EXT.test(file.name)) return "image";
  if (file.size > READ_CAP) return "other";
  if (TEXTY.test(file.name) || (file.type || "").startsWith("text/") || file.type === "application/json") return "text";
  return "other";
}
function fileTokens(f) { return f.text ? Math.ceil(f.text.length / perTok) : 0; }
function visionReady() {
  return engine.up && engine.base === cfg.base && !sw.busy && engine.info?.vision === true;
}
function imageDataUrl(url) { return typeof url === "string" && /^data:image\/(png|jpeg|webp);base64,/.test(url); }
function chatImages() { return turns.flatMap(t => t.images || []); }
function requestImages(withPending) {
  return [...chatImages(), ...(withPending ? pending.filter(f => f.kind === "image") : [])];
}
function imageLimitProblem(images) {
  if (images.length > IMAGE_COUNT_CAP) return "A request can carry up to four images, including chat history. Start a new conversation or remove a draft image.";
  if (images.some(i => i.size > IMAGE_CAP)) return "Each image must be 4 MiB or smaller.";
  if (images.reduce((n, i) => n + i.size, 0) > IMAGE_TOTAL_CAP) return "Images can total at most 12 MiB, including chat history.";
  return "";
}
function imageRequestProblem(withPending) {
  const images = requestImages(withPending);
  if (!images.length) return "";
  if (images.some(i => !imageDataUrl(i.url))) return "A saved image is unavailable. Start a new conversation to send another message.";
  if (!visionReady()) return chatImages().length
    ? "This conversation contains images. Switch to a vision-enabled model or start a new conversation."
    : "Image input is unavailable on the current engine. Switch to a vision-enabled model or remove the draft images.";
  return imageLimitProblem(images);
}
async function readImage(file) {
  // Determine the actual image format from its signature. Files dropped from the desktop may have no MIME type.
  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
  let mime = "";
  if ([137, 80, 78, 71, 13, 10, 26, 10].every((n, i) => bytes[i] === n)) mime = "image/png";
  else if (bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255) mime = "image/jpeg";
  else if (String.fromCharCode(...bytes.slice(0, 4)) === "RIFF" && String.fromCharCode(...bytes.slice(8, 12)) === "WEBP") mime = "image/webp";
  if (!mime || (IMAGE_MIME.test(file.type) && file.type !== mime)) throw Error("Choose a valid PNG, JPEG or WebP image.");
  const blob = new Blob([file], { type: mime });
  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob).catch(() => { throw Error("The browser could not decode this image."); });
    bitmap.close();
  }
  return new Promise((ok, no) => {
    const reader = new FileReader();
    reader.onload = () => ok(reader.result);
    reader.onerror = () => no(Error("The browser could not read this image."));
    reader.readAsDataURL(blob);
  });
}
function addFiles(list) {
  const files = [...list];
  if (!chatReady || !files.length) return Promise.resolve();
  fileReads++;
  drawFiles();
  fileQueue = fileQueue.then(async () => {
    const problems = [];
    for (const file of files) {
      if (pending.length >= 12) { problems.push("Twelve files is already more than the window holds."); break; }
      const kind = kindOf(file);
      const f = { name: file.name, size: file.size, kind, text: "" };
      if (kind === "image") {
        if (!visionReady()) { problems.push("The current engine does not advertise image input."); continue; }
        const limit = imageLimitProblem([...requestImages(true), f]);
        if (limit) { problems.push(limit); continue; }
        try {
          f.url = await readImage(file);
          f.id = Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8, "0")).join("");
        } catch (error) { problems.push(`${file.name} - ${error.message}`); continue; }
      } else if (kind === "text") {
        try { f.text = await file.text(); }
        catch { f.kind = "other"; }
      }
      pending.push(f);
    }
    fileReads--;
    drawFiles(); ctxDraw();
    if (problems.length) flash([...new Set(problems)].join(" "));
    else settleHint();
  });
  return fileQueue;
}

function drawFiles() {
  el.files.replaceChildren();
  el.files.hidden = !pending.length;
  const supported = visionReady();
  el.attach.title = supported ? "Attach a document or image (PNG, JPEG or WebP)" : "Attach a document (image input unavailable)";
  el.attach.setAttribute("aria-label", supported ? "Attach a document or image" : "Attach a document");
  if (!live) el.send.disabled = !canSend();                       // a file on its own is a message
  pending.forEach((f, i) => {
    const chip = document.createElement("div");
    const tok = fileTokens(f);
    const lim = ctxLimit();
    const tight = lim > 0 && tok > lim / 2;
    chip.className = "file" + (f.kind === "other" ? " blind" : tight || (f.kind === "image" && !supported) ? " warn" : "");
    const cost = f.kind === "image" ? (supported ? `image &#183; ${fmt(f.size / 1024)} KiB` : "image input unavailable")
      : f.kind === "other" ? "not read &#183; no text taken from it"
      : `about ${fmt(tok)} tokens`;
    chip.innerHTML = `<span class="file-n"></span><span class="file-c">${cost}</span>`
      + `<button class="file-x" type="button" data-drop="${i}" aria-label="Remove this file">`
      + `<svg viewBox="0 0 20 20" aria-hidden="true"><path d="m5.5 5.5 9 9M14.5 5.5l-9 9"/></svg></button>`;
    chip.querySelector(".file-n").textContent = f.name;
    chip.querySelector(".file-x").setAttribute("aria-label", "Remove " + f.name);
    if (f.kind === "image") chip.prepend(imagePreview(f));
    el.files.append(chip);
  });
}
el.files.addEventListener("click", (ev) => {
  const b = ev.target.closest("[data-drop]");
  if (!b) return;
  pending.splice(Number(b.dataset.drop), 1);
  drawFiles(); ctxDraw(); settleHint();
});

// What the engine actually receives, and what the page will show was sent. Trimming happens here, once,
// against the room genuinely left after the conversation and the reply limit.
function composeUser(text) {
  if (!pending.length) return { content: text, files: null, images: [] };
  const lim = ctxLimit();
  const reply = Math.max(1, Math.round(cfg.max_tokens));
  const here = ctxNow(false).n;                                   // the conversation and what was typed, not the files
  let room = lim ? Math.max(0, lim - here - reply) : Infinity;

  const parts = [text], shown = [], images = [];
  for (const f of pending) {
    if (f.kind === "image") {
      const { id, name, size, url } = f;
      images.push({ id, name, size, url });
      continue;
    }
    if (f.kind !== "text") {
      parts.push(`[attached: ${f.name} \u2014 its text could not be read here]`);
      shown.push({ name: f.name, note: "not read" });
      continue;
    }
    const want = fileTokens(f);
    if (room <= 0) { shown.push({ name: f.name, note: "no room left" }); continue; }
    let body = f.text, note = `${fmt(want)} tokens`;
    if (want > room) {
      body = f.text.slice(0, Math.floor(room * perTok));
      note = `first ${fmt(room)} of ${fmt(want)} tokens`;
      parts.push(`--- ${f.name} (cut here: the rest did not fit in the context) ---\n${body}`);
      room = 0;
    } else {
      parts.push(`--- ${f.name} ---\n${body}`);
      room -= want;
    }
    shown.push({ name: f.name, note });
  }
  return { content: parts.filter(Boolean).join("\n\n"), files: shown.length ? shown : null, images };
}

// Attaching: the button, a drop anywhere on the page, and a paste.
el.attach.addEventListener("click", () => el.fileInput.click());
el.fileInput.addEventListener("change", () => { addFiles(el.fileInput.files); el.fileInput.value = ""; });
let dragDepth = 0;
window.addEventListener("dragenter", (ev) => { if (ev.dataTransfer?.types?.includes("Files")) { dragDepth++; document.body.classList.add("dropping"); } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; document.body.classList.remove("dropping"); } });
window.addEventListener("dragover", (ev) => { if (ev.dataTransfer?.types?.includes("Files")) ev.preventDefault(); });
window.addEventListener("drop", (ev) => {
  if (!ev.dataTransfer?.files?.length) return;
  ev.preventDefault(); dragDepth = 0; document.body.classList.remove("dropping");
  addFiles(ev.dataTransfer.files);
});
el.input.addEventListener("paste", (ev) => {
  const files = [...(ev.clipboardData?.files || [])];
  if (files.length) { ev.preventDefault(); addFiles(files); }
});

// ---------------------------------------------------------------- the folder the model works in
// The browser can hold a real handle to a folder the person picks, and read and write inside it. So this is
// page work: the engine is never asked for a file, only for a tool call, and serve_q4.cu already speaks that
// protocol. The older servers do not, and the control says so rather than failing quietly.
//
// Two layers, and they are not the same thing. The BOUNDARY is the picked folder minus the never-list, and it
// is enforced here on every call, whatever anyone clicks - no approval reaches outside it. The APPROVAL is
// judgement, and it is spent only on writes, because a dialog on every read teaches people to click Allow
// without reading it, and then the one that mattered goes through too.
const NEVER = [
  /(^|\/)\.git(\/|$)/i, /(^|\/)\.hg(\/|$)/i, /(^|\/)\.svn(\/|$)/i,
  /(^|\/)\.env($|\.)/i, /(^|\/)\.ssh(\/|$)/i, /(^|\/)\.aws(\/|$)/i, /(^|\/)\.npmrc$/i,
  /\.(pem|key|p12|pfx|keystore)$/i, /(^|\/)id_(rsa|ed25519|ecdsa)/i,
  /(^|\/)node_modules(\/|$)/i, /(^|\/)__pycache__(\/|$)/i,
];
const closed = (path) => NEVER.some((re) => re.test(path));
const FOLDER_OK = typeof window.showDirectoryPicker === "function";
const READ_CHARS = 6000;                                          // one read may not eat the whole window
const LIST_CAP = 300;
const TOOL_ROUNDS = 6;

let root = null;                                                  // FileSystemDirectoryHandle, or nothing
let folderReady = false;
let grants = [];                                                  // folders the person has opened for writing, this conversation

const idb = {
  open: () => new Promise((ok, no) => {
    const r = indexedDB.open("slipstream", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("h");
    r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error);
  }),
  async get(k) { const db = await idb.open(); return new Promise((ok, no) => { const q = db.transaction("h").objectStore("h").get(k); q.onsuccess = () => { db.close(); ok(q.result); }; q.onerror = () => { db.close(); no(q.error); }; }); },
  async set(k, v) { const db = await idb.open(); return new Promise((ok, no) => {
    const tx = db.transaction("h", "readwrite");
    tx.objectStore("h").put(v, k);
    tx.oncomplete = () => { db.close(); ok(); };
    tx.onabort = () => { db.close(); no(tx.error); };
  }); },
};

async function folderRemember() { try { await idb.set("folder", root); } catch { /* no memory: pick it again next time */ } }
async function folderRestore() {
  if (!FOLDER_OK) { folderReady = true; return folderDraw(); }
  try {
    const h = await idb.get("folder");
    if (h) root = h;                                              // kept; it asks again the first time it is used
  } catch { /* nothing kept */ }
  folderReady = true;
  folderDraw();
}
async function folderAsk(mode) {
  if (!root) return false;
  if (typeof root.queryPermission !== "function") return true;    // a handle with no gate is already open
  if ((await root.queryPermission({ mode })) === "granted") return true;
  return (await root.requestPermission({ mode })) === "granted";
}

function folderDraw() {
  syncContinueControl();
  const now = $("folder-now"), drop = $("folder-drop"), pick = $("folder-pick");
  if (!FOLDER_OK) {
    now.textContent = "this browser cannot open a folder";
    pick.disabled = true; drop.hidden = true;
    return;
  }
  now.textContent = root ? root.name : "none chosen";
  now.classList.toggle("num", !!root);
  drop.hidden = !root;
}
$("folder-pick")?.addEventListener("click", async () => {
  try {
    root = await window.showDirectoryPicker({ mode: "readwrite", id: "slipstream-workspace" });
    grants = [];
    await folderRemember();
    folderDraw();
    flash(`The model may read ${root.name}. Writing still asks, unless you change that here.`);
  } catch { /* the person closed the picker */ }
});
$("folder-drop")?.addEventListener("click", async () => {
  root = null; grants = [];
  await folderRemember();
  folderDraw();
  flash("The workspace folder is closed.");
});

// Walking the path, and refusing to leave the folder however the path is spelled.
async function walk(path, make) {
  const parts = String(path || "").replace(/\\/g, "/").split("/").filter((p) => p && p !== ".");
  if (!parts.length) throw new Error("no file was named");
  if (parts.some((p) => p === "..")) throw new Error("a path may not climb out of the folder");
  const rel = parts.join("/");
  if (closed(rel)) throw new Error(`${rel} is on the never list, which no permission opens`);
  let dir = root;
  for (let i = 0; i < parts.length - 1; i++) dir = await dir.getDirectoryHandle(parts[i], { create: !!make });
  return { dir, name: parts[parts.length - 1], rel };
}

async function listing(dir, prefix, out, depth) {
  for await (const [name, h] of dir.entries()) {
    if (out.length >= LIST_CAP) return;
    const rel = prefix ? `${prefix}/${name}` : name;
    if (closed(rel)) continue;
    if (h.kind === "directory") {
      out.push(rel + "/");
      if (depth > 0) await listing(h, rel, out, depth - 1);
    } else out.push(rel);
  }
}

// Local MCP clients. Connections and catalogues live only in this tab.
const mcpServers = new Map();
const mcpAliases = new Map();
// Reserve the names recorded in chat history, even when their server is disconnected.
// A legacy call has no recorded source, so its name cannot be safely assigned again.
for (const turn of turns) {
  const calls = turn.role === "tool" ? [{ function: { name: turn.name }, mcpSource: turn.mcpSource }] : turn.tool_calls || [];
  for (const call of calls) {
    const alias = call.function?.name;
    if (!alias?.startsWith("mcp_")) continue;
    const source = call.mcpSource ? JSON.stringify(call.mcpSource) : null;
    if (mcpAliases.has(alias) && mcpAliases.get(alias) !== source) mcpAliases.set(alias, null);
    else mcpAliases.set(alias, source);
  }
}
function mcpAlias(url, name) {
  const source = JSON.stringify([url, name]);
  for (const [alias, owner] of mcpAliases) if (owner === source) return alias;
  const base = "mcp_" + name.replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 60);
  let alias = base;
  for (let i = 2; mcpAliases.has(alias); i++) {
    const suffix = "_" + i;
    alias = base.slice(0, 64 - suffix.length) + suffix;
  }
  mcpAliases.set(alias, source);
  return alias;
}
function mcpServerFor(alias) {
  return [...mcpServers.values()].find(server => server.tools.has(alias));
}
const mcpVersions = ["2025-11-25", "2025-06-18", "2025-03-26"];
function localMcpURL(value) {
  const url = new URL(value);
  if (!["http:", "https:"].includes(url.protocol) || !["127.0.0.1", "localhost", "[::1]"].includes(url.hostname)
      || url.username || url.password || url.hash || url.search || url.port === "1234") {
    throw Error("Use a local MCP endpoint without credentials or query parameters.");
  }
  return url.href;
}

async function rpcResult(res, id) {
  const mime = res.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
  const stream = mime === "text/event-stream";
  if (!stream && mime !== "application/json") throw Error("Expected MCP JSON or an event stream.");
  const reader = res.body.getReader(), decoder = new TextDecoder();
  let buf = "", bytes = 0;
  function unpack(raw) {
    const msg = JSON.parse(raw);
    if (msg?.jsonrpc !== "2.0") throw Error("Invalid MCP response.");
    if (msg.id !== id || msg.method) {
      if (stream && msg.method && msg.id === undefined) return;
      throw Error("Unexpected MCP response ID.");
    }
    if (msg.error) throw Error(String(msg.error.message || "MCP request failed.").slice(0, 500));
    if (!msg.result || typeof msg.result !== "object") throw Error("Missing MCP result.");
    return msg.result;
  }
  try {
    for (;;) {
      const { value, done } = await reader.read();
      bytes += value?.length || 0;
      if (bytes > 1048576) throw Error("MCP response exceeded 1 MiB.");
      buf += decoder.decode(value, { stream: !done });
      if (stream) {
        const events = buf.split(/\r?\n\r?\n/);
        buf = events.pop();
        for (const event of events) {
          const raw = event.split(/\r?\n/).filter(s => s.startsWith("data:")).map(s => s.slice(5)).join("\n");
          if (raw) { const result = unpack(raw); if (result) return result; }
        }
      }
      if (done) break;
    }
    if (stream) throw Error("MCP stream ended without a result.");
    return unpack(buf);
  } finally { reader.cancel().catch(() => {}); }
}

class LocalMcp {
  constructor(url) {
    this.url = localMcpURL(url);
    this.next = 0;
    this.tools = new Map();
    this.specs = [];
  }
  headers() {
    const h = { Accept: "application/json, text/event-stream", "Content-Type": "application/json" };
    if (this.version) h["MCP-Protocol-Version"] = this.version;
    if (this.session) h["Mcp-Session-Id"] = this.session;
    return h;
  }
  async request(method, params, signal) {
    const id = method === "notifications/initialized" ? undefined : ++this.next;
    const timeout = AbortSignal.timeout(30000);
    const res = await fetch(this.url, {
      method: "POST", headers: this.headers(), credentials: "omit", redirect: "error", referrerPolicy: "no-referrer",
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      body: JSON.stringify({ jsonrpc: "2.0", id, method, params }),
    });
    if (!res.ok) throw Error("MCP HTTP " + res.status + (res.status === 404 ? ". Check the URL or reconnect." : ""));
    if (method === "initialize") this.session = res.headers.get("Mcp-Session-Id");
    if (id === undefined) { await res.body?.cancel(); return; }
    return rpcResult(res, id);
  }
  async open() {
    const hello = await this.request("initialize", {
      protocolVersion: mcpVersions[0], capabilities: {}, clientInfo: { name: "Slipstream", version: "1.0" },
    });
    if (!mcpVersions.includes(hello.protocolVersion) || !hello.capabilities?.tools) throw Error("No compatible MCP tools capability.");
    this.version = hello.protocolVersion;
    let cursor;
    const catalogue = new Map();
    await this.request("notifications/initialized");
    for (let page = 0; page < 16; page++) {
      const result = await this.request("tools/list", { cursor });
      if (!Array.isArray(result.tools)) throw Error("Invalid MCP tool list.");
      for (const t of result.tools) {
        if (typeof t.name !== "string" || !t.name || t.name.length > 128 || t.inputSchema?.type !== "object") throw Error("Invalid MCP tool schema.");
        if (catalogue.has(t.name)) throw Error("Duplicate MCP tool: " + t.name);
        catalogue.set(t.name, t);
        if (catalogue.size > 64) throw Error("Limit this MCP server to 64 tools.");
      }
      cursor = result.nextCursor;
      if (!cursor) break;
      if (typeof cursor !== "string" || page === 15) throw Error("Invalid or excessive MCP pagination.");
    }
    if (!catalogue.size) throw Error("The server offered no tools.");
    return catalogue;
  }
  register(catalogue) {
    for (const [name, t] of catalogue) {
      const alias = mcpAlias(this.url, name);
      this.tools.set(alias, name);
      this.specs.push({ type: "function", function: { name: alias,
        description: `MCP at ${this.url} · ${name}. ${String(t.description || "")}`, parameters: t.inputSchema } });
    }
  }
  close() {
    if (this.session) fetch(this.url, { method: "DELETE", headers: this.headers(), credentials: "omit",
      redirect: "error", referrerPolicy: "no-referrer", signal: AbortSignal.timeout(3000) }).catch(() => {});
  }
  async call(alias, args, signal) {
    const name = this.tools.get(alias);
    if (!name) throw Error("Unknown MCP tool.");
    const result = await this.request("tools/call", { name, arguments: args }, signal);
    const parts = (result.content || []).filter(p => p.type === "text" && typeof p.text === "string").map(p => p.text);
    if (!parts.length && result.structuredContent !== undefined) parts.push(JSON.stringify(result.structuredContent));
    if (!parts.length) throw Error("MCP returned no supported text or structured data.");
    const text = parts.join("\n");
    return { ok: !result.isError, text: text.length > READ_CHARS ? text.slice(0, READ_CHARS) + "\n[truncated]" : text, note: "MCP" };
  }
}

function drawMcpServers() {
  const list = $("mcp-servers");
  list.replaceChildren();
  for (const server of mcpServers.values()) {
    const row = document.createElement("div");
    row.className = "mcp-server";
    const header = document.createElement("div");
    header.className = "folder-row";
    const url = document.createElement("span");
    url.className = "folder-now num";
    url.textContent = server.url;
    const disconnect = document.createElement("button");
    disconnect.className = "ghost mcp-disconnect";
    disconnect.type = "button";
    disconnect.textContent = "Disconnect";
    disconnect.setAttribute("aria-label", `Disconnect ${server.url}`);
    disconnect.onclick = () => {
      if (live) return flash("Finish this turn before changing MCP servers.");
      server.close();
      mcpServers.delete(server.url);
      drawMcpServers();
      syncContinueControl();
    };
    header.append(url, disconnect);
    const tools = document.createElement("ul");
    for (const [alias, name] of server.tools) {
      const tool = document.createElement("li");
      tool.textContent = `${alias} → ${name}`;
      tools.append(tool);
    }
    row.append(header, tools);
    list.append(row);
  }
  const n = mcpServers.size;
  $("mcp-status").textContent = n ? `${n} connected MCP server${n === 1 ? "" : "s"}.` : "Disconnected.";
}

$("mcp-connect").addEventListener("click", async () => {
  const button = $("mcp-connect"), input = $("mcp-url"), status = $("mcp-status");
  if (live) return flash("Finish this turn before changing MCP servers.");
  let client;
  button.disabled = input.disabled = true;
  status.textContent = "Discovering tools…";
  try {
    client = new LocalMcp(input.value.trim());
    if (mcpServers.has(client.url)) throw Error("This endpoint is already connected.");
    const catalogue = await client.open();
    if (live) throw Error("Finish this turn and connect again.");
    client.register(catalogue);
    mcpServers.set(client.url, client);
    drawMcpServers();
  } catch (e) {
    client?.close();
    status.textContent = "Connection failed. " + (e instanceof TypeError ? "Check the local URL and server CORS settings." : e.message);
  } finally {
    button.disabled = input.disabled = false;
    syncContinueControl();
  }
});

function approveMcp(server, alias, args, signal) {
  return new Promise(resolve => {
    const box = document.createElement("dialog");
    box.className = "ask-in mcp-dialog";
    box.innerHTML = '<p class="ask-h">Allow this MCP tool call?</p><p class="ask-n"></p><pre class="ask-pre"><code></code></pre>' +
      '<p class="ask-n">The server receives these arguments. Its result goes to the model and is saved in this chat.</p>' +
      '<div class="ask-b"><button class="ask-no" autofocus>Refuse</button><button class="ask-yes">Allow once</button></div>';
    box.querySelector(".ask-n").textContent = server.url + " · " + server.tools.get(alias) + " (" + alias + ")";
    box.querySelector("code").textContent = JSON.stringify(args, null, 2);
    const cancel = () => box.close();
    box.querySelector(".ask-no").onclick = cancel;
    box.querySelector(".ask-yes").onclick = () => box.close("allow");
    box.onclose = () => {
      signal.removeEventListener("abort", cancel);
      box.remove(); resolve(box.returnValue === "allow");
    };
    document.body.append(box);
    box.showModal();
    signal.addEventListener("abort", cancel, { once: true });
  });
}

// Both engines can stream a call in pieces. An index belongs to a single assistant turn.
function collectCalls(calls, deltas) {
  if (!Array.isArray(deltas)) throw Error("Invalid tool call stream.");
  for (const [pos, d] of deltas.entries()) {
    const i = d.index ?? pos;
    if (!Number.isInteger(i) || i < 0 || i > 31) throw Error("Invalid tool call index.");
    const c = calls[i] ??= { id: "", type: "function", function: { name: "", arguments: "" } };
    if (d.id && c.id && d.id !== c.id) throw Error("Tool call ID changed.");
    if (d.type && d.type !== "function") throw Error("Unsupported tool call type.");
    if (d.function && ["name", "arguments"].some(k => d.function[k] !== undefined && typeof d.function[k] !== "string")) {
      throw Error("Invalid tool call fragment.");
    }
    if (d.id) c.id = d.id;
    c.function.name += d.function?.name ?? "";
    c.function.arguments += d.function?.arguments ?? "";
    if (c.function.name.length > 64 || c.function.arguments.length > 1048576) throw Error("Tool call is too large.");
  }
  return calls;
}

function checkCalls(calls, offered) {
  const ids = new Set();
  for (const c of calls) {
    if (!c?.id || typeof c.id !== "string" || ids.has(c.id)) throw Error("Incomplete or duplicate tool call.");
    ids.add(c.id);
    if (!offered?.some(t => t.function.name === c.function.name)) throw Error("The model requested a tool that was not offered.");
    const args = JSON.parse(c.function.arguments);
    if (!args || typeof args !== "object" || Array.isArray(args)) throw Error("Expected a JSON object for tool arguments.");
  }
}

// The tools the engine is offered. Nothing is offered that the mode does not allow, so a refusal is a
// setting rather than a surprise in the middle of an answer.
function toolSpecs() {
  const external = [...mcpServers.values()].flatMap(server => server.specs);
  if (!root) return external.length ? external : null;
  const fn = (name, description, properties, required) =>
    ({ type: "function", function: { name, description, parameters: { type: "object", properties, required } } });
  const out = [
    fn("list_files", "List the files and folders inside the workspace folder.",
       { dir: { type: "string", description: "A folder inside the workspace. Leave it out for the top." } }, []),
    fn("read_file", "Read a text file from the workspace folder.",
       { path: { type: "string", description: "The file's path inside the workspace." } }, ["path"]),
  ];
  if (cfg.folderMode !== "read") {
    out.push(fn("write_file", "Write a text file in the workspace folder. The person is asked first unless they have said otherwise.",
      { path: { type: "string" }, content: { type: "string" } }, ["path", "content"]));
  }
  return out.concat(external);
}

async function runTool(name, args, signal) {
  if (name.startsWith("mcp_")) {
    const server = mcpServerFor(name);
    if (!server) throw Error("The requested MCP tool is unavailable.");
    if (!await approveMcp(server, name, args, signal)) return { ok: false, text: "MCP call refused." };
    if (mcpServers.get(server.url) !== server || signal.aborted) throw Error("MCP call cancelled.");
    return server.call(name, args, signal);
  }
  if (!root) return { ok: false, text: "No folder is open. The person has not given this chat one." };
  if (name === "list_files") {
    if (!(await folderAsk("read"))) return { ok: false, text: "The person did not allow reading the folder." };
    let dir = root, where = "";
    if (args.dir) { const w = await walk(args.dir + "/."); dir = await w.dir.getDirectoryHandle(w.name).catch(() => w.dir); where = args.dir; }
    const out = [];
    await listing(dir, where, out, 2);
    return { ok: true, text: out.length ? out.join("\n") + (out.length >= LIST_CAP ? `\n(stopped at ${LIST_CAP} entries)` : "") : "(empty)",
             note: `${out.length} entries` };
  }
  if (name === "read_file") {
    if (!(await folderAsk("read"))) return { ok: false, text: "The person did not allow reading the folder." };
    const w = await walk(args.path);
    const file = await (await w.dir.getFileHandle(w.name)).getFile();
    const text = await file.text();
    const cut = text.length > READ_CHARS;
    return { ok: true, text: cut ? text.slice(0, READ_CHARS) + "\n(cut here: the rest did not fit)" : text,
             note: cut ? `${fmt(READ_CHARS)} of ${fmt(text.length)} characters` : `${fmt(text.length)} characters` };
  }
  if (name === "write_file") {
    if (cfg.folderMode === "read") return { ok: false, text: "This chat is set to read only." };
    const w = await walk(args.path, true);
    if (cfg.folderMode === "ask" && !grants.some((g) => w.rel === g || w.rel.startsWith(g + "/"))) {
      const say = await askWrite(w.rel, String(args.content ?? ""));
      if (!say.allow) return { ok: false, text: "The person refused this write." };
      if (say.scope) grants.push(say.scope);
    }
    if (!(await folderAsk("readwrite"))) return { ok: false, text: "The person did not allow writing to the folder." };
    const h = await w.dir.getFileHandle(w.name, { create: true });
    const stream = await h.createWritable();
    await stream.write(String(args.content ?? ""));
    await stream.close();
    return { ok: true, text: `Written: ${w.rel}`, note: `${fmt(String(args.content ?? "").length)} characters` };
  }
  return { ok: false, text: `There is no tool called ${name}.` };
}

// Asking, with the scope editable before the answer is given: a request for one file can be widened to its
// folder here, which is the difference between one dialog and twenty.
function askWrite(rel, content) {
  return new Promise((done) => {
    const dir = rel.includes("/") ? rel.slice(0, rel.lastIndexOf("/")) : "";
    const box = document.createElement("div");
    box.className = "ask";
    box.innerHTML = `<div class="ask-in" role="dialog" aria-modal="true" aria-label="Write outside what has been allowed">
      <p class="ask-h">The model wants to write a file.</p>
      <label class="ask-f"><span>Where it may write</span><input class="ask-path" type="text" spellcheck="false"></label>
      <p class="ask-n">Widen it to the folder and it will not ask again for the others in there.</p>
      <p class="ask-k">What it would write <span class="ask-c"></span></p>
      <pre class="ask-pre"><code></code></pre>
      <div class="ask-r">
        <label><input type="radio" name="ask-scope" value="once" checked> just this once</label>
        <label><input type="radio" name="ask-scope" value="keep"> and the rest of this conversation</label>
      </div>
      <div class="ask-b"><button class="ask-no" type="button">Refuse</button><button class="ask-yes" type="button">Allow</button></div>
    </div>`;
    const path = box.querySelector(".ask-path");
    path.value = rel;
    box.querySelector(".ask-c").textContent = `${fmt(content.length)} characters`;
    box.querySelector(".ask-pre code").textContent = content.length > 1200 ? content.slice(0, 1200) + "\n…" : content;
    const close = (allow) => {
      const keep = box.querySelector('input[value="keep"]').checked;
      const typed = path.value.trim().replace(/\/+$/, "");
      box.remove();
      document.removeEventListener("keydown", esc);
      done({ allow, scope: allow && keep ? (typed || dir) : null });
    };
    const esc = (ev) => { if (ev.key === "Escape") close(false); };
    box.querySelector(".ask-yes").addEventListener("click", () => close(true));
    box.querySelector(".ask-no").addEventListener("click", () => close(false));
    box.addEventListener("click", (ev) => { if (ev.target === box) close(false); });
    document.addEventListener("keydown", esc);
    document.body.append(box);
    box.querySelector(".ask-yes").focus();
  });
}

// One round of calls, turned into the tool turns the next request carries.
async function runTools(calls, signal) {
  const out = [];
  for (const c of calls) {
    const name = c.function?.name || "";
    const args = JSON.parse(c.function.arguments);
    const server = mcpServerFor(name);
    if (server) c.mcpSource = [server.url, server.tools.get(name)];
    let r;
    try {
      if (signal.aborted) throw Error("Tool call cancelled.");
      r = await runTool(name, args, signal);
    }
    catch (err) { r = { ok: false, text: err.message || String(err) }; }
    out.push({ role: "tool", tool_call_id: c.id, name, content: r.text,
               ok: r.ok, note: r.note, mcpSource: c.mcpSource,
               args: server ? `${server.url} · ${server.tools.get(name)}` : args.path || args.dir || "" });
  }
  return out;
}

// ---------------------------------------------------------------- going in circles
// Two measured failures of the same shape: one take repeated a single line 237 times across 8,155 tokens,
// another deliberated for 3,800 tokens and never closed the block. Turning reasoning off answered the same
// question in four tokens. The page can SEE a line arriving for the twelfth time; it cannot stop the model
// wanting to write it again, so it says so and offers the stop rather than pretending to fix it.
const LOOP_AT = 12;
function loopScan(text, where) {
  if (live.loop) return;
  let i = live.scanAt;
  for (;;) {
    const nl = text.indexOf("\n", i);
    if (nl < 0) break;
    const line = text.slice(i, nl).trim();
    i = nl + 1;
    if (line.length < 12) continue;
    const seen = (live.seen.get(line) || 0) + 1;
    live.seen.set(line, seen);
    if (seen >= LOOP_AT) { live.loop = { line, seen, where }; loopSay(); break; }
  }
  live.scanAt = i;
}
function loopSay() {
  const note = document.createElement("div");
  note.className = "note";
  note.innerHTML = `<b>It is repeating itself.</b> The same line has arrived ${fmt(live.loop.seen)} times`
    + `${live.loop.where === "think" ? " while thinking" : ""}, which usually means this take will not reach an answer. `
    + `Stopping and asking again with less thinking is the fix that works.`
    + `<button class="act" type="button" data-loop-stop="1">Stop this one</button>`;
  live.node.append(note);
  toBottom(false);
}
el.thread.addEventListener("click", (ev) => {
  if (ev.target.closest("[data-loop-stop]") && abort) abort.abort();
});

// ---------------------------------------------------------------- sending
function messages() {
  const out = cfg.system.trim() ? [{ role: "system", content: cfg.system.trim() }] : [];
  for (const t of turns) {
    if (t.role === "tool") { out.push({ role: "tool", tool_call_id: t.tool_call_id, name: t.name, content: t.content }); continue; }
    const content = t.role === "user" && t.images?.length
      ? [...(t.content ? [{ type: "text", text: t.content }] : []),
        ...t.images.map(image => ({ type: "image_url", image_url: { url: image.url } }))]
      : t.content;
    const m = { role: t.role, content };
    if (t.tool_calls) m.tool_calls = t.tool_calls.map((c) => ({ id: c.id, type: "function", function: c.function }));
    out.push(m);
  }
  return out;
}
function body(continuing = null) {
  const req = {
    model: engine.model || "slipstream",
    messages: continuing ? continuationMessages(messages(), continuing) : messages(),
    max_tokens: Math.max(1, Math.round(cfg.max_tokens)),
    temperature: cfg.temp,
    top_p: cfg.top_p,
    top_k: Math.max(0, Math.round(cfg.top_k)),
    stream: true,
    stream_options: { include_usage: true },
  };
  const tools = continuing ? null : toolSpecs();
  if (continuing) req.continue_final_message = true;
  if (tools) req.tools = tools;                                   // ignored by a server that has no tool calling
  Object.assign(req, reasoningFields(engine.info, cfg));
  const seed = String(cfg.seed).trim();
  if (seed !== "" && Number.isFinite(Number(seed))) req.seed = Number(seed);
  return req;
}

async function send(text, round = 0, continuing = null) {
  if (!chatReady || live || (continuing && (text != null || !canContinue(continuing)))) return;
  if (text != null && fileReads) return flash("Wait for the attachments to finish reading.");
  const imageProblem = imageRequestProblem(text != null);
  if (imageProblem) return flash(imageProblem);
  let saved = Promise.resolve();
  if (text != null) {
    const { content, files, images } = composeUser(text);
    turns.push({ role: "user", content, said: files || images.length ? text : undefined,
      files: files || undefined, images: images.length ? images : undefined });
    pending = []; drawFiles();
    saved = saveChat();
  }
  setEmpty();

  const node = document.createElement("article");
  node.className = "turn it live";
  const mistral = isMistral(engine.info);
  const thinking = mistral || cfg.think;
  const priorThought = continuing ? continuationThought(continuing) : "";
  const source = mistral && engine.base === cfg.base && folderReady && !toolSpecs() ? { family: "mistral5", model: engine.model, base: cfg.base } : undefined;
  const thinkBox = thinking ? thinkNode(priorThought, cfg.thinkOpen) : null;
  if (thinkBox) node.append(thinkBox);
  const bodyNode = document.createElement("div");
  bodyNode.className = "body prose";
  bodyNode.innerHTML = '<span class="caret"></span>';          // something is already happening, before any token
  const meter = document.createElement("div");
  meter.className = "meter";
  node.append(bodyNode, meter);
  if (text != null) el.thread.append(drawTurn(turns[turns.length - 1]));
  if (continuing) el.thread.lastElementChild.replaceWith(node);
  else el.thread.append(node);
  toBottom(true);

  const prose = new Prose(bodyNode);
  const thinkBody = thinkBox?.querySelector(".think-body");
  const thinkKey = thinkBox?.querySelector(".think-k");
  const thinkPeek = thinkBox?.querySelector(".think-peek");
  live = { node, answer: "", thought: priorThought, inThink: !!thinking, frames: 0, t0: performance.now(), tFirst: 0, tLast: 0, tThink: 0, usage: null, why: null,
           seen: new Map(), scanAt: priorThought.length, loop: null, calls: null, channel: mistral, sentChars: promptChars(), off: offDefaults() };
  document.body.dataset.live = "1";
  el.send.disabled = false;
  syncContinueControl();

  // One paint per animation frame, however many tokens landed in between.
  let raf = 0;
  const paint = () => {
    raf = 0;
    if (live.inThink) {
      if (thinkBody) thinkBody.textContent = live.thought;
      if (thinkKey) thinkKey.textContent = `Thinking — ${fmt((performance.now() - live.t0) / 1000, 1)} s`;
      // The reasoning stays folded away, but its last words run along the fold, so the wait is never dead air.
      if (thinkPeek) {
        const tail = live.thought.replace(/\s+/g, " ").trimStart();
        thinkPeek.textContent = tail.length > 96 ? "…" + tail.slice(-96) : tail;
      }
    } else {
      prose.write(live.answer);
    }
    ctxDraw();
    const dt = (live.tLast - live.tFirst) / 1000;
    const rate = dt > 0.05 ? (live.frames - 1) / dt : null;
    meter.innerHTML = meterHTML({ rate, ttft: live.tFirst ? live.tFirst - live.t0 : null, tokens: live.frames || null });
    if (!el.stats.hidden) {
      el.statsNow.hidden = false;
      el.statsNow.innerHTML = rate ? `this answer <b>${fmt(rate)}</b> tok/s`
                                   : "this answer, waiting for the first token";
    }
    toBottom(false);
  };
  const touch = () => { if (!raf) raf = requestAnimationFrame(paint); };
  function shutThink(now) {
    live.inThink = false; live.tThink = now;
    live.scanAt = 0; live.seen.clear();                           // a loop while thinking and a loop in the answer are two events
    if (!continuing) live.thought = live.thought.replace(/^\n+/, "").trimEnd();
    if (thinkBody) thinkBody.textContent = live.thought;
    if (thinkBox) thinkBox.open = false;
    if (thinkKey) thinkKey.textContent = live.thought ? `Thought for ${fmt((now - live.t0) / 1000, 1)} s` : "Thought about nothing";
    if (thinkPeek) thinkPeek.textContent = "";
    if (!live.thought && thinkBox) thinkBox.remove();
  }

  const chat = turns, base = cfg.base, folder = root;
  abort = new AbortController();
  const request = body(continuing);
  let streamDone = false;
  let failure = null;
  try {
    await saved;
    const res = await fetch((base || "") + "/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal: abort.signal,
    });
    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      let msg = `The engine answered ${res.status}.`;
      try { msg = JSON.parse(detail)?.error?.message || msg; } catch { /* not JSON: keep the status */ }
      throw Object.assign(new Error(msg), { status: res.status });
    }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf("\n\n")) >= 0) {
        const frame = buf.slice(0, cut).trim();
        buf = buf.slice(cut + 2);
        if (!frame.startsWith("data:")) continue;
        const payload = frame.slice(5).trim();
        if (payload === "[DONE]") { streamDone = true; continue; }
        if (streamDone) throw Error("Unexpected data after stream end.");
        let ev;
        try { ev = JSON.parse(payload); } catch { if (request.tools) throw Error("Invalid tool stream."); continue; }
        if (ev.usage) live.usage = ev.usage;
        const choice = ev.choices?.[0];
        if (!choice) continue;
        if (choice.finish_reason) live.why = choice.finish_reason;
        if (choice.delta?.tool_calls?.length) {
          live.calls = collectCalls(live.calls || [], choice.delta.tool_calls);
          if (live.inThink) shutThink(performance.now());
        }
        // Two servers, two ways of marking the reasoning. serve.cu opens <think> in the prompt and the
        // model closes it in the content; serve_q4.cu puts it on a channel of its own. Reading only the
        // first means the Qwen4 server appears to think in silence.
        const reason = choice.delta?.reasoning_content ?? "";
        const piece = choice.delta?.content ?? choice.text ?? "";
        if (!piece && !reason) continue;
        const now = performance.now();
        if (!live.frames) live.tFirst = now;
        live.frames++; live.tLast = now;
        if (reason) {
          live.channel = true;                                    // a server that says which is which
          live.thought += reason;
        }
        if (piece && live.channel) {
          if (live.inThink) shutThink(now);
          live.answer += piece;
        } else if (piece && live.inThink) {
          live.thought += piece;
          const end = live.thought.indexOf("</think>");
          if (end >= 0) {                                         // the chat prompt opens <think>, the model closes it
            live.answer = live.thought.slice(end + 8).replace(/^\n+/, "");
            live.thought = live.thought.slice(0, end).replace(/^\n+/, "").trimEnd();
            shutThink(now);
          }
        } else {
          live.answer += piece;
        }
        // Only when a line has actually closed, which is a tiny fraction of the tokens.
        if (piece.includes("\n")) loopScan(live.inThink ? live.thought : live.answer, live.inThink ? "think" : "answer");
        touch();
      }
    }
  } catch (err) {
    if (err.name === "AbortError") live.why = "abort";
    else failure = err;
  }

  if (live.calls?.length && !failure) {
    try {
      if (!streamDone || live.why !== "tool_calls" || abort.signal.aborted) throw Error("Incomplete tool call. Nothing ran.");
      if (folder !== root || base !== cfg.base || chat !== turns) throw Error("Workspace or engine changed. Nothing ran.");
      checkCalls(live.calls, request.tools);
    } catch (err) { failure = err; }
  }

  // settle
  const wasPinned = pinned();
  if (raf) cancelAnimationFrame(raf);
  const tokens = live.usage?.completion_tokens ?? live.frames;     // the exact count, when the engine sent it
  const dt = (live.tLast - live.tFirst) / 1000;
  const m = {
    rate: dt > 0.02 && tokens > 1 ? (tokens - 1) / dt : null,
    ttft: live.tFirst ? live.tFirst - live.t0 : null,
    tokens: tokens || null,
    prompt: live.usage?.prompt_tokens ?? null,
    why: live.why === "stop" ? null : live.why,
    off: live.off,
  };
  if (!chatImages().length && live.usage?.prompt_tokens > 0 && live.sentChars > 0) {       // teach the meter this tokenizer
    const r = live.sentChars / live.usage.prompt_tokens;
    if (r >= 2 && r <= 8) perTok = r;                              // outside that, something else is wrong
  }
  const u = live.usage;                                            // present only from an engine that clocks itself
  if (u && u.tokens_per_second > 0) m.engine = { rate: u.tokens_per_second, ttft: u.ttft_ms };
  node.classList.remove("live");
  if (continuing) {
    // Never dispatch tools in a continuation, even if the server unexpectedly sends a tool call.
    if (live.calls?.length) { failure = new Error("The continuation requested a tool, but tools are disabled for continuations."); live.calls = null; }
    if (turns[turns.length - 1] === continuing) {
      const merged = mergeContinuation(continuing, live, m, failure);
      if (merged !== continuing) { turns[turns.length - 1] = merged; saveChat(); }
      const settled = drawTurn(merged, turns.length - 1);
      node.replaceWith(settled);
      if (failure) { const note = document.createElement("div"); note.className = "note bad"; note.textContent = failure.message; settled.append(note); }
    }
    live = null; abort = null; el.statsNow.hidden = true;
    document.body.dataset.live = "0"; el.send.disabled = !canSend();
    statsDraw(); settleHint(); toBottom(wasPinned); setEmpty(); el.input.focus({ preventScroll: true }); ctxDraw(); syncContinueControl();
    return;
  }
  const exhausted = !failure && reasoningExhausted(live);
  if (live.inThink) { live.answer = live.thought; live.thought = ""; if (thinkBox) thinkBox.remove(); }
  bodyNode.innerHTML = blocks(live.answer);
  if (thinkBody) thinkBody.textContent = live.thought;
  if (thinkKey && live.thought) thinkKey.textContent = `Thought for ${fmt(((live.tThink || live.tLast) - live.t0) / 1000, 1)} s`;

  const think_s = live.thought || exhausted ? ((live.tThink || live.tLast) - live.t0) / 1000 : undefined;

  // Keep the turn busy until every tool result is paired with its original call.
  if (live.calls?.length && !failure) {
    const calls = live.calls;
    const said = await runTools(calls, abort.signal);
    const stopped = abort.signal.aborted || base !== cfg.base;
    if (chat === turns) {
      turns.push({ role: "assistant", content: live.answer, think: live.thought || undefined, think_s, tool_calls: calls, meter: m }, ...said);
      saveChat();
    }
    live = null; abort = null;
    el.statsNow.hidden = true;
    document.body.dataset.live = "0";
    redraw(); ctxDraw(); toBottom(wasPinned);
    if (stopped || chat !== turns) { el.send.disabled = !canSend(); return; }
    if (round + 1 < TOOL_ROUNDS) return send(null, round + 1);
    flash(`Stopped after ${TOOL_ROUNDS} rounds of tool calls without an answer.`);
    settleHint();
    el.send.disabled = !canSend();
    return;
  }

  if (live.answer || live.thought) {
    const turn = { role: "assistant", content: live.answer, think: live.thought || undefined, think_s, meter: m, reasoningExhausted: exhausted || undefined,
      reasoningSource: exhausted ? source : undefined };
    turns.push(turn);
    if (exhausted) node.replaceWith(drawTurn(turn, turns.length - 1));
    else meter.innerHTML = meterHTML(m, AGAIN);
    saveChat();
  } else {
    meter.remove();
  }
  if (failure) node.append(failureNode(failure));

  live = null; abort = null;
  el.statsNow.hidden = true;
  statsDraw();
  settleHint();
  toBottom(wasPinned);
  document.body.dataset.live = "0";
  el.send.disabled = !canSend();
  setEmpty();
  el.input.focus({ preventScroll: true });
  ctxDraw();
  syncContinueControl();
}

function failureNode(err) {
  const note = document.createElement("div");
  note.className = "note bad";
  const overflow = /context/i.test(err.message);
  note.innerHTML = `<b>${esc(err.message)}</b>`;
  if (overflow) {
    const roomy = turns.length >= 3;                               // there is an older exchange to give up
    const ctx = engine.info?.context ? ` of ${fmt(engine.info.context)} tokens` : "";
    note.insertAdjacentHTML("beforeend", roomy
      ? `<br>The engine's context${ctx} holds the whole conversation. Dropping the oldest exchange makes room for this one.`
      : `<br>That message alone is longer than the engine's context${ctx}. Shorten it, or start the engine with a larger one (ENGINE_CTX).`);
    const act = document.createElement("button");
    act.className = "act"; act.type = "button";
    act.textContent = roomy ? "Drop the oldest exchange and ask again" : "Take that message back";
    act.addEventListener("click", () => {
      if (roomy) {
        while (turns.length > 1 && turns[0].role !== "user") turns.shift();
        turns.splice(0, 2);
        redraw(); saveChat(); send(null);
      } else {
        const last = turns[turns.length - 1];
        if (last?.role === "user") {
          el.input.value = last.content;
          pending = [...(last.images || []).map(image => ({ ...image, kind: "image", text: "" })), ...pending];
          turns.pop(); grow(); drawFiles();
        }
        redraw(); saveChat(); el.input.focus();
      }
    });
    note.append(act);
  } else if (!engine.up || /fail|load|fetch|network/i.test(err.message)) {
    note.insertAdjacentHTML("beforeend", "<br>The engine stopped answering. Start it again and press <i>again</i>.");
    probe(false);
  }
  return note;
}

// ---------------------------------------------------------------- the panel of numbers
// One answer is one sample. Everything here is read back off the turns this page already recorded as each answer
// settled, so opening the panel measures nothing, asks the engine for nothing, and cannot slow a reply down. The
// only work done while an answer is arriving is one short line of text, written in a frame that was going to be
// painted anyway.
//
// The two rates are kept apart here for the same reason the meter under an answer keeps them apart: what arrived
// at this page includes the socket and the page itself, what the engine clocked does not, and a median over a
// mixture of the two would be a number with no meaning. A panel of statistics is where that temptation is
// strongest, so neither stands in for the other, even when a server sends no clock at all and a column is empty.
const SPARK = 40;                                                 // answers drawn in the run chart, newest last

function stat(values) {
  const order = values.filter((x) => Number.isFinite(x) && x > 0);
  if (!order.length) return null;
  const v = [...order].sort((a, b) => a - b), n = v.length;
  return { n, order, low: v[0], high: v[n - 1], median: n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2 };
}

const stRow = (k, v, unit, d = 0) =>
  `<div class="st-row"><span>${k}</span><span><b>${fmt(v, d)}</b> <span class="st-u">${unit}</span></span></div>`;

// A run chart: one answer per point, in the order they were given, with the median dashed behind them. Drift
// over a conversation is the thing a median hides, and it is the thing worth seeing as the context fills.
function spark(s) {
  const v = s.order.slice(-SPARK);
  if (v.length < 3) return "";
  const hi = Math.max(...v), lo = Math.min(...v), span = hi - lo || 1;
  const W = 100, H = 28, step = W / (v.length - 1);
  const y = (x) => (3 + (1 - (x - lo) / span) * (H - 6)).toFixed(2);
  const mid = y(Math.min(hi, Math.max(lo, s.median)));
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">`
       + `<polyline class="base" vector-effect="non-scaling-stroke" points="0,${mid} ${W},${mid}"/>`
       + `<polyline vector-effect="non-scaling-stroke" points="${v.map((x, i) => `${(i * step).toFixed(2)},${y(x)}`).join(" ")}"/>`
       + `</svg>`;
}

function stSection(title, s, unit, d, none) {
  let body;
  if (!s) body = `<p class="st-none">${none}</p>`;
  else if (s.n === 1) body = stRow("the one answer", s.median, unit, d);
  else body = stRow("median", s.median, unit, d) + stRow("highest", s.high, unit, d) + stRow("lowest", s.low, unit, d)
            + `<div class="st-row dim"><span>over</span><span><b>${fmt(s.n)}</b> <span class="st-u">answers</span></span></div>`
            + spark(s);
  return `<div class="st-sec"><span class="st-k">${title}</span>${body}</div>`;
}

function statsDraw() {
  if (el.stats.hidden) return;                                    // nothing is drawn into a panel nobody opened
  const ms = turns.filter((t) => t.role === "assistant" && t.meter).map((t) => t.meter);
  if (!ms.length) {
    el.statsBody.innerHTML = `<p class="st-none">Nothing measured yet. Ask the engine something, and what every`
      + ` answer in this conversation cost collects here.</p>`;
    return;
  }
  const seen = stat(ms.map((m) => m.rate));
  const eng = stat(ms.map((m) => m.engine?.rate));
  const ttft = stat(ms.map((m) => m.ttft));
  const engTtft = stat(ms.map((m) => m.engine?.ttft));
  const out = ms.reduce((a, m) => a + (m.tokens || 0), 0);
  const last = ms[ms.length - 1].prompt;                          // prompts are not added up: each one carries the
  let decode = 0;                                                 // whole conversation again, so a sum counts the
  for (const m of ms) if (m.rate > 0 && m.tokens > 1) decode += (m.tokens - 1) / m.rate;   // same tokens many times

  let html = `<p class="st-count">${fmt(ms.length)} answer${ms.length === 1 ? "" : "s"} measured</p>`;
  html += stSection("Tokens a second, as they arrived", seen, "tok/s", 0, "Not measured.");
  html += stSection("Tokens a second, by the engine's clock", eng, "tok/s", 0,
    "This server sends no clock of its own, so there is nothing to set the figures above against.");
  html += stSection("To the first token, as it arrived", ttft, "ms", 0, "Not measured.");
  if (engTtft) html += stSection("To the first token, by the engine's clock", engTtft, "ms", 1, "");
  html += `<div class="st-sec"><span class="st-k">In total</span>`
        + stRow("tokens written", out, "tokens")
        + (last != null ? stRow("last prompt", last, "tokens") : "")
        + (decode > 0.05 ? stRow("spent decoding", decode, "s", 1) : "")
        + `</div>`;
  html += `<p class="st-foot">As it arrived is what reached this page, socket and all; by the engine's clock is`
        + ` what the engine did between its own two timestamps. A hidden tab receives tokens in batches, which`
        + ` makes the first of the two read high. Neither is ever folded into the other. Time spent decoding is`
        + ` what each answer's own tokens and rate imply, not a reading of its own.</p>`;
  el.statsBody.innerHTML = html;
}

function statsOpen(on) {
  cfg.stats = !!on; saveCfg();
  el.stats.hidden = !on;
  document.body.dataset.stats = on ? "1" : "0";
  el.statsToggle.setAttribute("aria-expanded", on ? "true" : "false");
  if (on) statsDraw();
}
el.statsToggle.addEventListener("click", () => statsOpen(el.stats.hidden));
$("stats-close").addEventListener("click", () => statsOpen(false));

// ---------------------------------------------------------------- composer
function grow() {
  el.input.style.height = "auto";
  el.input.style.height = el.input.scrollHeight + "px";
}
const canSend = () => chatReady && !fileReads && (!!el.input.value.trim() || pending.length > 0);
el.input.addEventListener("input", () => { grow(); if (!live) el.send.disabled = !canSend(); ctxDraw(); });
el.input.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); el.form.requestSubmit(); }
});
el.form.addEventListener("submit", (ev) => {
  ev.preventDefault();
  if (live) { abort?.abort(); return; }
  const text = el.input.value.trim();
  if (!canSend()) return;
  const imageProblem = imageRequestProblem(true);
  if (imageProblem) return flash(imageProblem);
  el.input.value = ""; grow(); el.send.disabled = true;
  send(text);
});
$("new-chat").addEventListener("click", () => {
  if (!chatReady) return;
  if (live) abort?.abort();
  turns = []; saveChat(); redraw(); drawFiles(); settleHint(); ctxDraw(); el.input.focus();
  flash("A new conversation. The engine keeps nothing of the old one.");
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && live && !document.querySelector(".mcp-dialog")) { abort?.abort(); }
  if (ev.key === "Escape" && !el.sheet.hidden) el.sheetToggle.click();
});

// ---------------------------------------------------------------- start
await restoreChatImages();
redraw(); drawFiles();
toBottom(true);
el.send.disabled = true;
grow();
el.input.focus({ preventScroll: true });
probe(false);
folderRestore();
statsOpen(cfg.stats);
window.addEventListener("online", () => probe(false));
