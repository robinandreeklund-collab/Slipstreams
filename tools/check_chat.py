"""Check engine/chat_q4.h against the chat template and response template the model ships for transformers.

    python tools/check_chat.py <model dir> <packed dir> <chat_test exe> [cases]

Nothing from the model directory is executed: the reference is transformers rendering tokenizer-compat's Jinja
template (sandboxed) and parsing with its declarative response template. The template gives the rendered text, not
the ids, so the check is in two parts:
  - text: random conversations (system, user, assistant with reasoning and tool calls, tool results in any order,
    content as strings and parts, text that looks like control tokens, every thinking setting) must render to the
    same string, or be refused by both;
  - ids: the engine encodes scaffolding with control tokens matched and data without, each segment on its own
    (the rule of the model's own encoder); the example in the model's README-tokenizer.md is checked id by id, and
    for conversations whose data holds nothing that looks like a control token the ids must decode to the text.
Assistant turns are parsed back and compared with transformers' parse of the same text.
"""
import base64, json, math, os, random, subprocess, sys, tempfile

import tiktoken
from transformers import AutoTokenizer

model, packed, exe = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
hf = AutoTokenizer.from_pretrained(os.path.join(model, "tokenizer-compat"))
ranks = {base64.b64decode(t): int(r) for t, r in (l.split() for l in open(model + "/tiktoken.model", "rb").read().splitlines() if l)}
known = {int(i): t["content"] for i, t in json.load(open(model + "/tokenizer_config.json", encoding="utf-8"))["added_tokens_decoder"].items()}
n_ids = json.load(open(model + "/config.json"))["text_config"]["vocab_size"]
pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
enc = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks, special_tokens={known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), n_ids)})

rnd = random.Random(4)
PLAIN = ["hello", "world", " the", "Stockholm", "är", "日本語", "😀", "x=1", "\n", "\n\n", " ", "  ", "\t", "{", "}", "\"q\"", "75001", "3.14", "true", "null", "[1, 2]", " ", " ", "\r\n", "é", "don't", "<b>", "a<b"]
TRICKY = ["<think>", "</think>", "<|im_end|>", "<|im_start|>", "<tool_call>", "</tool_call>", "<function=f>", "</function>", "<parameter=a>", "</parameter>", "<|endoftext|>", "<|image_pad|>"]
tricky = True
def text(n=8, pad=True):
    words = PLAIN + TRICKY if tricky else PLAIN
    s = "".join(rnd.choice(words) + rnd.choice(["", " ", ""]) for _ in range(rnd.randrange(n)))
    return (rnd.choice(["", " ", "\n", " \n\t", " ", " "]) + s + rnd.choice(["", " ", "\n\n", "　", "\x1f"])) if pad else s
def value(d=0):
    k = rnd.randrange(13 if d < 2 else 11)
    if k == 11: return [value(d + 1) for _ in range(rnd.randrange(3))]
    if k == 12: return {(text(2, False) or "k"): value(d + 1) for _ in range(rnd.randrange(3))}
    return [text(4), rnd.randrange(-50, 5000), rnd.random() * 10 ** rnd.randrange(-8, 20), True, None, 75001, "75001", -0.0, 1e16, 12345678901234567890, 0.1][k]
def content(media=True):
    k = rnd.randrange(10 if media else 8)
    if k < 6: return text()
    if k == 6: return None
    if k == 7: return [{"type": "text", "text": text()} for _ in range(rnd.randrange(3))] + ([text(3)] if rnd.random() < 0.3 else [])
    if k == 8: return [{"type": "text", "text": text(3)}, {"type": rnd.choice(["image", "video_url", "audio"])}, {"type": "text", "text": text(3)}]
    return rnd.choice([42, 1.5, True, {"a": 1}])
def tool_spec():
    fn = {"name": rnd.choice(["get_weather", "bash", "sök", "f"]), "description": text(5), "parameters": {"type": "object", "properties": {(text(1, False) or "p"): {"type": rnd.choice(["string", "integer"]), "x": value(1)}}, "required": []}}
    return rnd.choice([{"type": "function", "function": fn}, {"function": fn}, fn])
def call(i):
    args = {(text(1, False) or "a"): value() for _ in range(rnd.randrange(4))}
    a = rnd.choice([args, args, args, "", "  ", None])
    c = {"function": {"name": rnd.choice(["get_weather", "bash", "f"]), "arguments": a}} if rnd.random() < 0.8 else {"name": "g", "arguments": a}
    if rnd.random() < 0.8: c["id"] = f"call_{i}"
    return c
def conversation():
    msgs = []
    if rnd.random() < 0.4: msgs.append({"role": rnd.choice(["system", "developer"]), "content": content()})
    for turn in range(rnd.randrange(1, 5)):
        msgs.append({"role": "user", "content": content()})
        if turn == 3 or rnd.random() < 0.75:
            a = {"role": "assistant", "content": content()}
            if rnd.random() < 0.5: a[rnd.choice(["reasoning_content", "reasoning"])] = rnd.choice([text(), [{"type": "text", "text": text(3)}, text(2)], ""])
            msgs.append(a)
            if rnd.random() < 0.5:
                a["tool_calls"] = [call(i) for i in range(rnd.randrange(1, 4))]
                res = []
                for c in a["tool_calls"]:
                    t = {"role": "tool", "content": content(media=False)}
                    if not isinstance(t["content"], (str, list, type(None))): t["content"] = text()
                    if "id" in c and rnd.random() < 0.9: t["tool_call_id"] = c["id"]
                    res.append(t)
                rnd.shuffle(res); msgs += res
                if rnd.random() < 0.5: msgs.append({"role": "assistant", "content": text()})
    if rnd.random() < 0.03: msgs.append({"role": "oracle", "content": "x"})
    return msgs

cases = [{"op": "encode", "messages": [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}], "tools": [], "reasoning_effort": "high", "preserve_thinking": True}]
README = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068]
for i in range(N):
    tricky = i % 2 == 0
    c = {"op": "encode", "messages": conversation(), "tricky": tricky}
    if rnd.random() < 0.4: c["tools"] = [tool_spec() for _ in range(rnd.randrange(3))]
    if rnd.random() < 0.5: c["enable_thinking"] = rnd.choice([True, False, None])
    if rnd.random() < 0.5: c["reasoning_effort"] = rnd.choice(["xhigh", "high", "low", "off", None, "medium"])
    if rnd.random() < 0.4: c["preserve_thinking"] = rnd.choice([True, False, None])
    cases.append(c)
tricky = False
parse_ref = []
for _ in range(N // 3):                                      # an assistant turn as the template renders it, to parse back
    a = {"role": "assistant", "content": text(), "reasoning_content": text()}
    if rnd.random() < 0.7: a["tool_calls"] = [{"function": {"name": rnd.choice(["bash", "f", "sök"]), "arguments": {(text(1, False).strip() or "a"): value() for _ in range(rnd.randrange(4))}}} for _ in range(rnd.randrange(1, 3))]
    full = hf.apply_chat_template([{"role": "user", "content": "q"}, a], tokenize=False)
    head = full[: full.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n<think>")]
    body = full[len(head):]
    cases.append({"op": "parse", "prefix": enc.encode("<think>", allowed_special="all"), "gen": enc.encode(body, allowed_special="all")})
    parse_ref.append((head, body, a))

d = tempfile.mkdtemp()
with open(d + "/in.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for c in cases: f.write(json.dumps(c, ensure_ascii=False) + "\n")
subprocess.run([exe, packed + "/tok.bin", d + "/in.jsonl", d + "/out.jsonl"], check=True)
got = []
for l in open(d + "/out.jsonl", "rb").read().decode("utf-8").split("\n")[:-1]:
    try: got.append(json.loads(l))
    except ValueError as ex: print("bad output line", len(got), repr(ex)[:80], ascii(l[:300])); sys.exit(1)
assert len(got) == len(cases), (len(got), len(cases))
print("README example ids:", "match" if got[0].get("ids") == README else f"MISMATCH {got[0]}")
bad = 0 if got[0].get("ids") == README else 1

def same(a, b):
    if isinstance(a, float) and isinstance(b, float): return a == b or (math.isnan(a) and math.isnan(b))
    if type(a) is not type(b): return False
    if isinstance(a, dict): return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b
n_enc = refused = bad_text = bad_ids = n_ids_checked = toks = 0
for c, g in zip(cases[1:], got[1:]):
    if c["op"] != "encode": continue
    n_enc += 1
    try:
        want = hf.apply_chat_template(c["messages"], tools=c.get("tools") or None, add_generation_prompt=True, tokenize=False, **{k: c[k] for k in ("enable_thinking", "reasoning_effort", "preserve_thinking") if k in c})
    except Exception as ex:
        refused += 1
        if "error" not in g:
            bad_text += 1
            if bad_text <= 4: print("MISMATCH: the template refuses", repr(ex)[:160], "\n   ", json.dumps(c, ensure_ascii=True)[:500])
        continue
    if g.get("text") != want:
        bad_text += 1
        if bad_text <= 4:
            t = g.get("text", "")
            k = next((i for i, (x, y) in enumerate(zip(t, want)) if x != y), min(len(t), len(want)))
            print("MISMATCH text at", k, "got", ascii(t[max(0, k - 40):k + 40]) if "text" in g else g, "\n    want", ascii(want[max(0, k - 40):k + 40]), "\n   ", json.dumps(c, ensure_ascii=True)[:500])
        continue
    toks += len(g["ids"])
    if not c["tricky"]:                                      # nothing in the data looks like a control token: the ids spell the text
        n_ids_checked += 1
        if enc.decode(g["ids"]) != want:
            bad_ids += 1
            if bad_ids <= 4: print("MISMATCH ids do not decode to the text\n   ", json.dumps(c, ensure_ascii=True)[:500])
print(f"encode: {n_enc} conversations ({refused} refused by the template), {bad_text} text mismatches, {toks} tokens; ids decode to the text in {n_ids_checked - bad_ids} of {n_ids_checked}")

n_parse = bad_parse = skipped = 0
outs = [g for c, g in zip(cases, got) if c["op"] == "parse"]
for (head, body, a), g in zip(parse_ref, outs):
    n_parse += 1
    try:
        w = hf.parse_response(body, prefix=head)
    except Exception as ex:
        skipped += 1
        if skipped <= 2: print("the reference parser failed:", repr(ex)[:200])
        continue
    calls = w.get("tool_calls") or []
    ok = "error" not in g and (g["reasoning"] or "") == (w.get("reasoning_content") or "") and (g["content"] or "") == (w.get("content") or "") and len(g["calls"]) == len(calls)
    if ok:
        for mine, theirs in zip(g["calls"], calls):
            fn = theirs.get("function", theirs)
            args = fn.get("arguments") or {}
            def typed(v):
                if not isinstance(v, str): return v
                try: return json.loads(v)
                except ValueError: return v
            ok = ok and mine["name"] == fn.get("name") and same(mine["arguments"], {k: typed(v) for k, v in args.items()})
    if not ok:
        bad_parse += 1
        if bad_parse <= 4: print("MISMATCH parse got", json.dumps(g, ensure_ascii=True)[:400], "\n    want", json.dumps(w, ensure_ascii=True, default=str)[:400], "\n   ", ascii(body)[:300])
print(f"parse: {n_parse} assistant turns ({skipped} the reference could not parse), {bad_parse} mismatches")
sys.exit(1 if bad + bad_text + bad_ids + bad_parse else 0)
