// Isolated tests of the chat UI's model-specific request fields and saved reasoning-limit presentation.
// No DOM/browser, network, localStorage or server is opened.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '..', 'ui', 'app.js'), 'utf8');
function section(start, end) {
  const a = source.indexOf(start), b = source.indexOf(end, a + start.length);
  assert.ok(a >= 0 && b > a, `Missing test section ${start}`);
  return source.slice(a, b);
}
function element(tag) {
  return { tag, children: [], style: {}, append(...nodes) { this.children.push(...nodes); }, replaceChildren(...nodes) { this.children = nodes; } };
}
const select = element('select'), hint = element('span'), row = element('label'), checkbox = element('input');
const nodes = { 's-effort': select, 's-effort-help': hint, 's-think-row': row, 's-think': checkbox };
const sandbox = {
  document: { createElement: element }, $: id => nodes[id],
  Option: function(label, value) { this.label = label; this.value = value; },
  settingsMistral: false, fieldsFromCfg: () => {},
  blocks: s => s, thinkNode: (text, open, seconds) => ({ tag: 'think', text, open, seconds }),
  meterHTML: () => '', AGAIN: '', DOT: '', CONTINUE: '', cfg: { system: '' }, turns: [],
};
vm.createContext(sandbox);
vm.runInContext(section('function isMistral(', 'const store =') + '\n' +
  section('function configureReasoning(', '\nfieldsFromCfg();') + '\n' +
  section('function reasoningLimitNotice(', 'function thinkNode(') + '\n' +
  section('function messages()', 'async function send(') + '\n' +
  section('const IMAGE_CAP =', 'function kindOf(') + '\n' +
  section('function visionReady()', 'async function readImage(') + '\n' +
  section('function canContinue(', 'function syncContinueControl(') + '\n' +
  section('const NAMES =', '// tools/selfwork.py'), sandbox);
assert.match(sandbox.reasoningLimitNotice(true).textContent, /new request and may change/);
assert.doesNotMatch(sandbox.reasoningLimitNotice(false).textContent, /new request/);
const frameCode = section('        if (reason) {', '        // Only when a line');
const frame = { live: { thought: '', answer: '', inThink: true }, reason: 'thought', piece: 'answer', now: 1, shutThink() { frame.live.inThink = false; } };
vm.runInNewContext(frameCode, frame);
assert.equal(frame.live.answer, 'answer');
assert.equal(frame.live.thought, 'thought');
assert.equal(frame.live.inThink, false);
const mistral = { family: 'mistral5' }, qwen = { hidden: 2048, layers: 40, vocab: 248320 };
const plain = v => JSON.parse(JSON.stringify(v));
assert.equal(vm.runInContext('modelName({family:"mistral5"})', sandbox), 'Mistral 5 Nano');
assert.deepEqual(plain(sandbox.reasoningFields(mistral, { think: false, effort: 'xhigh' })), { reasoning_effort: 'high' });
for (const mode of ['low', 'high', 'max']) {
  assert.deepEqual(plain(sandbox.reasoningFields(mistral, { think: false, mistralEffort: mode })), { reasoning_effort: mode });
}
assert.deepEqual(plain(sandbox.reasoningFields(mistral, { mistralEffort: 'off' })), { reasoning_effort: 'high' });
assert.deepEqual(plain(sandbox.reasoningFields(qwen, { think: false, mistralEffort: 'max' })), { enable_thinking: false });
assert.deepEqual(plain(sandbox.reasoningFields(qwen, { think: true, effort: 'xhigh' })), { reasoning_effort: 'xhigh' });
assert.deepEqual(plain(sandbox.reasoningFields(qwen, { think: true, effort: '' })), {});
sandbox.configureReasoning(mistral);
assert.deepEqual(select.children.map(o => o.value), ['low', 'high', 'max']);
assert.equal(checkbox.disabled, true);
assert.equal(row.style.display, 'none');
sandbox.configureReasoning(qwen);
assert.deepEqual(select.children.map(o => o.value), ['', 'low', 'high', 'xhigh']);
assert.equal(checkbox.disabled, false);
assert.equal(row.style.display, '');
assert.equal(sandbox.reasoningExhausted({ why: 'length', thought: 'reason', answer: '' }), true);
assert.equal(sandbox.reasoningExhausted({ why: 'stop', thought: 'reason', answer: '' }), false);
assert.equal(sandbox.reasoningExhausted({ why: 'length', thought: 'reason', answer: 'answer' }), false);
assert.equal(sandbox.reasoningExhausted({ why: 'length', thought: 'reason', answer: '', calls: [{}] }), false);
// Saved marker is display-only, and the same original content is sent in conversation history.
const saved = { role: 'assistant', content: 'original reasoning', reasoningExhausted: true, meter: { why: 'length' } };
for (const turn of [saved, { role: 'assistant', content: '', think: 'original reasoning', meter: { why: 'length' } }]) {
  const article = sandbox.drawTurn(JSON.parse(JSON.stringify(turn)), null);
  assert.equal(article.children[0].text, 'original reasoning');
  assert.match(article.children[1].children[0].textContent, /reply token budget.*did not produce a visible answer/);
}
sandbox.turns = [saved];
assert.deepEqual(plain(sandbox.messages()), [{ role: 'assistant', content: 'original reasoning' }]);
// Continuation requires a known matching Mistral provenance and replaces the final
// assistant content in the request only. Prior messages and saved history stay unchanged.
const previous = { ...saved, reasoningSource: { family: 'mistral5', model: 'mistral', base: '' } };
assert.equal(sandbox.matchingReasoningSource(previous, mistral, 'mistral', ''), true);
assert.equal(sandbox.matchingReasoningSource(previous, qwen, 'mistral', ''), false);
assert.equal(sandbox.matchingReasoningSource(previous, mistral, 'another', ''), false);
assert.equal(sandbox.matchingReasoningSource(previous, mistral, 'mistral', 'other'), false);
assert.equal(sandbox.matchingReasoningSource(saved, mistral, 'mistral', ''), false);
sandbox.turns = [{ role: 'user', content: 'synthetic question' }, previous];
sandbox.engine = { info: mistral, model: 'mistral', up: true, base: '' };
sandbox.cfg = { base: '', system: '', temp: 0.7, top_p: 0.95, top_k: 0, max_tokens: 96, seed: '', mistralEffort: 'high' };
Object.assign(sandbox, { live: null, sw: { busy: false }, root: null, folderReady: true, mcpServers: new Map() });
assert.equal(sandbox.canContinue(previous), true);
assert.equal(sandbox.canContinue(saved), false);
sandbox.mcpServers.set('demo', {});
assert.equal(sandbox.canContinue(previous), false);
sandbox.mcpServers.clear();
assert.equal(sandbox.canContinue(previous), true);
sandbox.turns[0].images = [{size: 3, url: 'data:image/png;base64,AAAA'}];
assert.equal(sandbox.canContinue(previous), false);
sandbox.engine.info.vision = true;
assert.equal(sandbox.canContinue(previous), true);
delete sandbox.turns[0].images;
delete sandbox.engine.info.vision;
sandbox.root = {};
assert.equal(sandbox.canContinue(previous), false);
sandbox.root = null;
sandbox.folderReady = false;
assert.equal(sandbox.canContinue(previous), false);
sandbox.folderReady = true;
sandbox.live = {};
assert.equal(sandbox.canContinue(previous), false);
sandbox.live = null;
sandbox.engine.base = 'other';
assert.equal(sandbox.canContinue(previous), false);
sandbox.engine.base = '';
sandbox.toolSpecs = () => [{ type: 'function' }];
const normal = plain(sandbox.body());
const continuation = plain(sandbox.body(previous));
assert.equal(continuation.continue_final_message, true);
assert.equal(continuation.max_tokens, normal.max_tokens);
assert.equal(continuation.tools, undefined);
assert.deepEqual(continuation.messages, [{ role: 'user', content: 'synthetic question' },
  { role: 'assistant', content: [{ type: 'thinking', thinking: 'original reasoning', closed: false }] }]);
assert.deepEqual(plain(sandbox.messages()), normal.messages);
assert.equal(previous.content, 'original reasoning');
// No new visible/reasoning data means the old turn is preserved, including on failure/abort.
assert.equal(sandbox.mergeContinuation(previous, { frames: 0, thought: 'original reasoning' }, {}, new Error('test')), previous);
const reply = { frames: 2, thought: 'original reasoning and more', answer: 'visible answer', why: 'stop', t0: 0, tLast: 1000 };
const merged = plain(sandbox.mergeContinuation(previous, reply, { tokens: 2 }, null));
assert.equal(merged.content, 'visible answer');
assert.equal(merged.think, 'original reasoning and more');
assert.equal(merged.reasoningExhausted, undefined);
const limited = plain(sandbox.mergeContinuation(previous, { ...reply, answer: '', why: 'length' }, { why: 'length' }, null));
assert.equal(limited.reasoningExhausted, true);
assert.equal(limited.think, 'original reasoning and more');
assert.deepEqual(limited.reasoningSource, previous.reasoningSource);
const interrupted = plain(sandbox.mergeContinuation(previous, { ...reply, answer: '', why: 'abort' }, { why: 'abort' }, null));
assert.equal(interrupted.reasoningExhausted, undefined);
assert.equal(interrupted.reasoningOnly, true);
console.log('Mistral/Qwen reasoning, saved limit notice, and explicit continuation checks passed');
