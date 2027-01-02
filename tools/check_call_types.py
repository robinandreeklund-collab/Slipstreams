"""Check how engine/chat_q4.h types the arguments of a tool call by the tool's schema.

    python tools/check_call_types.py <packed dir> <chat_test exe>
"""
import json, os, random, subprocess, sys, tempfile

packed, exe = sys.argv[1:3]
P = {"s": {"type": "string"}, "e": {"type": "string", "enum": ["1", "2"]}, "i": {"type": "integer"}, "f": {"type": "number"}, "b": {"type": "boolean"}, "a": {"type": "array", "items": {"type": "string"}},
     "o": {"type": "object"}, "ns": {"type": ["string", "null"]}, "an": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "si": {"type": ["string", "integer"]}, "any": {"description": "says nothing"}}
T = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": P}}}]
CASES = [("s", "12345", "12345"), ("s", "true", "true"), ("s", "null", "null"), ("s", "[1, 2]", "[1, 2]"), ("s", '{"a": 1}', '{"a": 1}'), ("s", '"q"', '"q"'), ("s", " pad ", " pad "), ("s", "", ""),
         ("s", "two\nlines", "two\nlines"), ("e", "1", "1"), ("i", "5", 5), ("i", "5.0", 5), ("i", "-3", -3), ("i", "x", "x"), ("f", "5", 5), ("f", "2.50", 2.5), ("f", "1e3", 1000.0), ("b", "true", True), ("b", "True", True),
         ("b", "False", False), ("b", "yes", "yes"), ("a", '["a", "1"]', ["a", "1"]), ("a", "[a]", "[a]"), ("o", '{"k": [1]}', {"k": [1]}), ("o", '{"k": True, "n": None, "s": "True"}', {"k": True, "n": None, "s": "True"}), ("a", '["None", False]', ["None", False]), ("s", "True", "True"), ("any", "True", "True"), ("ns", "null", None), ("ns", "7", "7"), ("an", "None", None), ("an", "12", "12"),
         ("si", "12", 12), ("si", "x", "x"), ("any", "12", 12), ("any", "true", True), ("any", "text", "text"), ("missing", "12", 12)]
body = lambda k, v: f"\n<function=f>\n<parameter={k}>\n{v}\n</parameter>\n</function>\n"
lines = [{"op": "call", "text": body(k, v), "tools": T} for k, v, _ in CASES] + [{"op": "call", "text": body("s", "12")}]
one = lambda v: "<tool_call>" + body("s", v) + "</tool_call>"; BROKEN = "<tool_call>\n<function=f>\n</tool_call>"; CUT = "<tool_call>\n<function=f>\n<parameter=s>\n9"
REPLIES = [(one("1") + one("2"), ["1", "2"]), (one("1") + BROKEN + one("2"), ["1", "2"]), (one("1") + CUT, ["1"]), (BROKEN, []), ("<tool_call>" + one("1") + one("2"), ["1", "2"]), ("<tool_call>\n" + one("1"), ["1"])]
lines += [{"op": "reply", "text": x, "tools": T} for x, _ in REPLIES]
# the same calls as a stream, cut into pieces at random (characters of several bytes too), against the whole
rnd = random.Random(7); WORDS = ["a", " ", "\n", "\r\n", "<", "</", "</parameter", "</parameter>", "å", "日本", "😀", "\"", "\\", "True", "12", "{", "}", "[1]", "<parameter=s>", ">\n", "</function>\n", "\t"]
def made_up():                                  # a value that holds its own end mark is ambiguous in the markup itself: not asked
    while True:
        v = "".join(rnd.choice(WORDS) for _ in range(rnd.randrange(9)))
        if "\n</parameter>" not in v and not v.startswith("</parameter>"): return v
def cut(s):
    out = []
    while s: n = rnd.choice([1, 1, 2, 3, 7, 30]); out.append(s[:n]); s = s[n:]
    return out
STREAMS = [body(k, v) for k, v, _ in CASES]
for _ in range(3000):
    ks = rnd.sample(list(P) + ["missing"], rnd.randrange(5))
    STREAMS.append("\n<function=f>\n" + "".join(f"<parameter={k}>\n" + made_up() + "\n</parameter>\n" for k in ks) + "</function>\n")
lines += [x for s in STREAMS for x in ({"op": "call", "text": s, "tools": T}, {"op": "stream", "pieces": cut(s), "tools": T})]
want = [{k: w} for k, _, w in CASES] + [{"s": 12}]
with tempfile.TemporaryDirectory() as d:
    open(d + "/in", "w", encoding="utf-8", newline="\n").write("\n".join(json.dumps(x) for x in lines) + "\n")
    subprocess.run([os.path.abspath(exe), packed + "/tok.bin", d + "/in", d + "/out"], check=True)
    got = [json.loads(x) for x in open(d + "/out", encoding="utf-8")]
calls, pairs, got = got[len(want):len(want) + len(REPLIES)], got[len(want) + len(REPLIES):], got[:len(want)]; assert len(pairs) == 2 * len(STREAMS) and len(calls) == len(REPLIES)
kept = sum([c["s"] for c in g] == w for g, (_, w) in zip(calls, REPLIES)); print(f"{kept} of {len(REPLIES)} replies keep their whole calls beside a broken one")
off = [(STREAMS[i], a, b) for i, (a, b) in enumerate(zip(pairs[::2], pairs[1::2])) if not a or not b or a["name"] != b["name"] or json.dumps(a["arguments"]) != json.dumps(b["arguments"])]
for x in off[:5]: print("STREAMED OTHERWISE", ascii(x))
print(f"{len(STREAMS) - len(off)} of {len(STREAMS)} calls streamed in pieces are the whole call")
bad = [(l["text"], g, w) for l, g, w in zip(lines, got, want) if not g or g["arguments"] != w or any(type(a) is not type(b) for a, b in zip(g["arguments"].values(), w.values()))]
for b in bad: print("WRONG", b)
print(f"{len(want) - len(bad)} of {len(want)} typed as the schema says"); sys.exit(bool(bad) or bool(off) or kept != len(REPLIES) or len(got) != len(want))
