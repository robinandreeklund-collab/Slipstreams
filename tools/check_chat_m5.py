"""Check engine/chat_m5.h against the model's own library, mistral_common, id by id.

    python -I tools/check_chat_m5.py <tekken.json> <packed dir> [cases] [chat_m5_test exe]

Needs mistral_common in this Python and, when no driver is given, the MSVC build tools (the driver is built into a
temporary directory). Processor only. The tokenizer file is read as data by the library; nothing in it is executed.

  encode   random conversations (seeded): system or not, several turns, consecutive messages of one role, text that
           looks like control tokens, unicode, empty and white-space contents, content as parts, thinking parts and the
           reasoning field, tools with nested schemas, one or several tool calls with their results in any order, a
           reply to continue, every reasoning effort and none, response formats. A good share of them is then broken on
           purpose. The reference is ChatCompletionRequest.from_openai and MistralTokenizer.encode_chat_completion in
           its default validation mode: the ids must be the same, and what one refuses the other must refuse.
  parse    every assistant turn of the accepted conversations, as the reference encodes it, is read back and compared
           with the reference's own reading (mistral_common.experimental, as its detokenize endpoint does it) and with
           the message itself; then the same turn one id at a time; then replies that are not well formed.
Prints "N conversations, T tokens, M mismatches"; exit code 1 on any mismatch.
"""
import copy, glob, json, math, os, random, re, shutil, subprocess, sys, tempfile, warnings

warnings.simplefilter("ignore")
from mistral_common.experimental.think import _split_content_and_think_chunks
from mistral_common.experimental.tools import _decode_tool_calls, _split_content_and_tool_calls
from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

if len(sys.argv) < 3:
    sys.exit(__doc__)
here = os.path.dirname(os.path.abspath(__file__))
tekken, packed = sys.argv[1:3]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
exe = sys.argv[4] if len(sys.argv) > 4 else None
d = tempfile.mkdtemp(prefix="check_chat_m5_")


def environment():
    if shutil.which("cl"):
        return dict(os.environ)
    for v in glob.glob(r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"):
        out = subprocess.run(f'"{v}" >nul 2>&1 && set', shell=True, capture_output=True, text=True, errors="replace").stdout
        env = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
        if env:
            return env
    sys.exit("cl.exe not found: run vcvars64.bat first")


if exe is None:
    env = environment()
    cl = shutil.which("cl", path=env.get("PATH") or env.get("Path"))
    exe = os.path.join(d, "chat_m5_test.exe")
    r = subprocess.run([cl, "/nologo", "/O2", "/EHsc", "/std:c++17", "/utf-8", os.path.join(here, "chat_m5_test.cpp"), "/Fe:" + exe, "/Fo:" + os.path.join(d, "chat_m5_test.obj")],
                       env=env, capture_output=True, text=True, errors="replace")
    if r.returncode:
        sys.exit("build failed\n" + r.stdout + r.stderr)

mt = MistralTokenizer.from_file(tekken)
tk = mt.instruct_tokenizer.tokenizer
EOS, CALLS, ARGS, THINK, THINK_E, INST = (tk.eos_id, *(tk.get_special_token(s) for s in ("[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", "[INST]")))

rnd = random.Random(5)
PLAIN = ["hello", "world", " the", "Stockholm", "är", "日本語", "😀", "x=1", "\n", "\n\n", " ", "  ", "\t", "{", "}", "\"q\"", "75001", "3.14", "true", "null", "[1, 2]", " ", " ", "\r\n", "é", "e\u0301",
         "don't", "<b>", "a<b", "12345678", "ÅNGSTRÖM", "naïve café", "\\", "/", "מה", "नमस्ते", "\u200b", "\x1f", "1,000,000", "__init__", "snake_case", "CamelCase",
         "\ud83dx", "\ude00"]                               # surrogates on their own: U+FFFD in the ids (the first is never followed by the second: JSON would make one character of the two)
TRICKY = ["[INST]", "[/INST]", "<s>", "</s>", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
          "[/TOOL_RESULTS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "<unk>", "<pad>", "[IMG]", "[CALL_ID]", "[TOOL_CONTENT]", "<SPECIAL_20>", "[INST", "INST]", "</s"]
NAMES = ["get_weather", "bash", "f", "search-web", "A_b-9", "x" * 64]


def text(n=8, pad=True):
    words = PLAIN + TRICKY if rnd.random() < 0.6 else PLAIN
    s = "".join(rnd.choice(words) + rnd.choice(["", " ", ""]) for _ in range(rnd.randrange(n)))
    return (rnd.choice(["", " ", "\n", " \n\t", " ", " "]) + s + rnd.choice(["", " ", "  ", "\n\n", "　", "\x1f"])) if pad else s


def solid(n=6):
    return text(n) + rnd.choice(["ok", "Yes.", "42", "å"])


def value(depth=0):
    k = rnd.randrange(13 if depth < 2 else 11)
    if k == 11: return [value(depth + 1) for _ in range(rnd.randrange(3))]
    if k == 12: return {(text(2, False) or "k"): value(depth + 1) for _ in range(rnd.randrange(3))}
    return [text(4), rnd.randrange(-50, 5000), rnd.random() * 10 ** rnd.randrange(-8, 20), True, None, 75001, "75001", -0.0, 1e16, 12345678901234567890, 0.1][k]


def schema(depth=0):
    k = rnd.randrange(9 if depth < 3 else 5)
    if k == 0: s = {"type": "string"}
    elif k == 1: s = {"type": "string", "enum": [text(2, False) for _ in range(rnd.randrange(1, 4))], "description": text(4)}
    elif k == 2: s = {"type": "integer", "minimum": rnd.randrange(-5, 5), "maximum": 1e3, "default": rnd.choice([None, 3])}
    elif k == 3: s = {"type": ["number", "null"], "multipleOf": 0.5, "title": text(2)}
    elif k == 4: s = rnd.choice([{"type": "boolean"}, {}, {"$ref": "#/definitions/thing"}, {"const": value()}, {"type": "string", "pattern": "^[a-z]+$", "minLength": 1, "maxLength": 9.0, "format": "date"}])
    elif k == 5: s = {"type": "array", "items": schema(depth + 1), "minItems": 0, "uniqueItems": rnd.random() < 0.5}
    elif k == 6: s = {rnd.choice(["anyOf", "oneOf", "allOf"]): [schema(depth + 1) for _ in range(rnd.randrange(1, 3))]}
    elif k == 7: s = {"type": "array", "items": [schema(depth + 1), True], "additionalItems": False}
    else:
        props = {(text(1, False).strip() or "p") + str(i): schema(depth + 1) for i in range(rnd.randrange(4))}
        s = {"type": "object", "properties": props, "required": [p for p in props if rnd.random() < 0.5]}
        if rnd.random() < 0.4: s["additionalProperties"] = rnd.choice([False, True, {"type": "string"}])
        if rnd.random() < 0.2: s["definitions"] = {"thing": schema(depth + 1)}
        if rnd.random() < 0.1: s["dependencies"] = {"a": ["b", "c"], "d": schema(depth + 1)}
    return s


BAD_SCHEMAS = [{"type": "nope"}, {"type": "object", "properties": 5}, {"type": "object", "properties": {"a": 5}}, {"type": "object", "required": "a"}, {"type": "object", "required": ["a", "a"]},
               {"type": "object", "required": [1]}, {"type": []}, {"type": ["string", "string"]}, {"type": "array", "items": []}, {"type": "array", "items": [5]}, {"anyOf": []}, {"anyOf": {}},
               {"minLength": -1}, {"minLength": 1.5}, {"maxItems": True}, {"multipleOf": 0}, {"multipleOf": -2}, {"minimum": "1"}, {"enum": "a"}, {"title": 5}, {"description": None}, {"$ref": 5},
               {"uniqueItems": 1}, {"not": 5}, {"additionalProperties": "no"}, {"dependencies": {"a": [1]}}, {"definitions": []}, {"properties": {"a": {"properties": {"b": {"type": "x"}}}}},
               {"type": "object", "properties": {"a": {"type": "integer", "minimum": None}}}, {"examples": {}}, {"pattern": 5}, {"if": 1}, {"patternProperties": {"^a": 3}}, {"readOnly": "yes"}]
OK_SCHEMAS = [{"minLength": 2.0}, {"maxLength": 0}, {"multipleOf": 1e-9}, {"type": ["string"]}, {"items": True}, {"required": []}, {"enum": []}, {"default": {"type": 5}}, {"const": None}, {"unknown": 5},
              {"properties": {"a": True, "b": False}}, {"dependencies": {"a": []}}, {"minimum": 1e400}, {"minItems": 12345678901234567890123}, {"x-thing": {"type": "nope"}}, {"examples": [1, {"type": 5}]}]


def tool():
    fn = {"name": rnd.choice(NAMES), "description": text(5), "parameters": schema(3) if rnd.random() < 0.15 else {"type": "object", "properties": {(text(1, False).strip() or "p") + str(i): schema() for i in range(rnd.randrange(4))}}}
    k = rnd.random()
    if k < 0.08: del fn["description"]
    elif k < 0.12: fn["description"] = None
    elif k < 0.18: del fn["parameters"]
    elif k < 0.22: fn["parameters"] = None
    elif k < 0.3: fn["strict"] = rnd.choice([True, False, None, "yes", 0])
    elif k < 0.34: fn["extra"] = value()
    elif k < 0.4: fn["parameters"] = rnd.choice(OK_SCHEMAS)
    t = {"type": "function", "function": fn}
    if rnd.random() < 0.1: del t["type"]
    if rnd.random() < 0.05: t["id"] = "x"
    return t


def parts(think):
    out = []
    for _ in range(rnd.randrange(4)):
        if think and rnd.random() < 0.3:
            p = {"type": "thinking", "thinking": text(5)}
            if rnd.random() < 0.4: p["closed"] = rnd.random() < 0.6
            out.append(p)
        else:
            out.append({"type": "text", "text": rnd.choice([text(), text(), "", " ", solid(3)])})
            if rnd.random() < 0.05: out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


def content(think=False):
    k = rnd.randrange(10)
    if k < 6: return text()
    if k == 6: return rnd.choice(["", " ", "\n", "  \n"])
    return parts(think)


def call_id():
    return rnd.choice(["".join(rnd.choice("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(9)), f"call_{rnd.randrange(10 ** 6)}", "é" + str(rnd.randrange(10 ** 6)), "id " + str(rnd.randrange(10 ** 6))])


def arguments():
    args = {(text(1, False) or "a"): value() for _ in range(rnd.randrange(4))}
    k = rnd.random()
    if k < 0.55: return args
    if k < 0.7: return json.dumps(args, ensure_ascii=rnd.random() < 0.5, separators=rnd.choice([(",", ":"), (", ", ": "), (" , ", " : ")]), indent=rnd.choice([None, None, 2]))
    return rnd.choice(["", None, "  ", "not json", "{'a': 1}", "5", "[1, 2]", "\"str\"", "{\"a\": 1e2, \"b\":  [1.50, -0, 1E+2, 0.1e-6]}", " {} ", "{\"a\": NaN, \"b\": -Infinity}", "{\"a\": \"\\u00e9\\ud83d\\ude00\\/\"}",
                       "{\"a\": 1, \"a\": 2, \"b\": 3}", "{\"a\": 01}", "{\"a\": 1.}", "{\"a\":\t\"x\"}", "{\"a\": \"\tx\"}", "null", "true", "{\"k\": " + "9" * 400 + "}", "[" * 20 + "]" * 20])


def assistant(calls):
    a = {"role": "assistant"}
    k = rnd.random()
    if k < 0.5: a["content"] = solid()
    elif k < 0.8: a["content"] = parts(True) + [{"type": "text", "text": solid(3)}]
    elif k < 0.9: a["content"] = content(True)
    elif k < 0.95: a["content"] = None
    if not calls and k >= 0.8 and rnd.random() < 0.8: a["content"] = solid()
    if rnd.random() < 0.3:
        r = rnd.choice([text(), text(), solid(), "", None])
        for key in rnd.choice([["reasoning"], ["reasoning_content"], ["reasoning", "reasoning_content"]]): a[key] = r
        if isinstance(a.get("content"), list) and r: a["content"] = [p for p in a["content"] if p["type"] != "thinking"]
    if calls:
        a["tool_calls"] = []
        for i in range(rnd.choice([1, 1, 2, 3])):
            c = {"id": call_id(), "type": "function", "function": {"name": rnd.choice(NAMES), "arguments": arguments()}}
            if rnd.random() < 0.2: del c["type"]
            if rnd.random() < 0.1: c["index"] = i
            a["tool_calls"].append(c)
    return a


def system():
    return {"role": rnd.choice(["system", "system", "developer"]), "content": rnd.choice([text(), text(), solid(), "", [{"type": "text", "text": text(3)} for _ in range(rnd.randrange(3))]])}


def conversation():
    msgs = [system() for _ in range(rnd.choice([0, 0, 0, 1, 1, 2]))]
    if rnd.random() < 0.03: return msgs + [system()] + [assistant(False) for _ in range(rnd.randrange(2))]   # no user message at all
    turns = rnd.randrange(1, 5)
    for t in range(turns):
        for _ in range(rnd.choice([1, 1, 1, 1, 2, 3])): msgs.append({"role": "user", "content": content()})
        if rnd.random() < 0.12: msgs.append(system())
        last = t == turns - 1
        if last and rnd.random() < 0.55: break
        rounds = 0
        while True:
            a = assistant(rnd.random() < 0.45 and rounds < 3)
            msgs.append(a)
            if rnd.random() < 0.1: msgs.append(assistant(False))
            if "tool_calls" not in a: break
            res = []
            for c in a["tool_calls"]:
                m = {"role": "tool", "tool_call_id": c["id"], "content": rnd.choice([text(), solid(), "", json.dumps(value(), ensure_ascii=False), [{"type": "text", "text": text(3)} for _ in range(rnd.randrange(3))]])}
                if rnd.random() < 0.15: m["name"] = c["function"]["name"]
                res.append(m)
            if rnd.random() < 0.4: rnd.shuffle(res)
            msgs += res
            rounds += 1
            if last and rnd.random() < 0.4: break
    return msgs


def breaks(c):
    """One change that the reference may refuse."""
    m = c["messages"]
    def pick(role=None):
        l = [x for x in m if isinstance(x, dict) and (role is None or x.get("role") == role)]
        return rnd.choice(l) if l else None
    def a_call():
        l = [t for x in m if isinstance(x, dict) and isinstance(x.get("tool_calls"), list) for t in x["tool_calls"]]
        return rnd.choice(l) if l else None
    k = rnd.randrange(34)
    if k == 0 and m: del m[rnd.randrange(len(m))]
    elif k == 1 and len(m) > 1: i = rnd.randrange(len(m) - 1); m[i], m[i + 1] = m[i + 1], m[i]
    elif k == 2 and m: i = rnd.randrange(len(m)); m.insert(i, copy.deepcopy(m[i]))
    elif k == 3 and m: pick()["role"] = rnd.choice(["function", "developer", "system", "user", "assistant", "tool", "", None, 5])
    elif k == 4 and m: pick().pop("content", None)
    elif k == 5 and m: pick()["content"] = rnd.choice([None, 5, [], ["x"], [{"type": "text"}], [{"text": "x"}], [{"type": "thinking", "thinking": "t"}], [{"type": "bogus", "text": "x"}], [{"type": "text", "text": 5}], {"type": "text", "text": "x"},
                                                       [{"type": None, "text": "x"}], [{"type": "text", "text": "a", "more": 1}], [{"type": "thinking", "thinking": 5}], [{"type": "thinking"}], True, 1.5, [5]])
    elif k == 6 and a_call(): a_call()["id"] = rnd.choice(["null", "", None, 7, "a", " "])
    elif k == 7 and a_call(): del a_call()["id"]
    elif k == 8 and pick("assistant") and len(pick("assistant").get("tool_calls") or []) > 1: t = pick("assistant")["tool_calls"]; t[0]["id"] = t[1]["id"] if isinstance(t, list) and len(t) > 1 else "x"
    elif k == 9 and pick("tool"): pick("tool")["tool_call_id"] = rnd.choice(["wrong", None, "null", "", 5])
    elif k == 10 and pick("tool"): del pick("tool")["tool_call_id"]
    elif k == 11 and a_call(): a_call()["function"]["name"] = rnd.choice(["bad name", "", "x" * 65, "ok\n", "x" * 64 + "\n", "ok\n\n", "\nok", "é", "a.b", None, 5, "ok\r"])
    elif k == 12 and a_call(): a_call()["type"] = rnd.choice(["other", None, "function", 5])
    elif k == 13 and a_call(): t = a_call(); rnd.choice([lambda: t.pop("function"), lambda: t["function"].pop("arguments"), lambda: t["function"].update(arguments=rnd.choice([5, [1], True, 1.5])), lambda: t["function"].pop("name"), lambda: t.update(function="f"), lambda: t["function"].update(extra=1)])()
    elif k == 14 and pick("assistant"): pick("assistant")["tool_calls"] = rnd.choice([[], "x", None, {}, [5], ["x"]])
    elif k == 15 and pick("assistant"): a = pick("assistant"); a["reasoning"], a["reasoning_content"] = rnd.choice([("a", "b"), (5, None), (0, None), ([], None), ("", 0), (None, 0), (0, False), (1, True), ("x", "x"), ({}, []), (None, ["x"]), (1.0, 1), ("", "")])
    elif k == 16 and pick("assistant"): a = pick("assistant"); a["reasoning"] = "r"; a["content"] = [{"type": "thinking", "thinking": "t"}, {"type": "text", "text": "x"}]
    elif k == 17 and pick("assistant"): pick("assistant")["content"] = [{"type": "thinking", "thinking": text(3), "closed": rnd.choice([False, "false", "no", 0, None, "maybe", "TRUE", " true", 2, 1.0, 0.5, "Off", []])}, {"type": "text", "text": solid(2)}]
    elif k == 18: c["tools"] = [{"type": "function", "function": {"name": "f", "parameters": rnd.choice(BAD_SCHEMAS + OK_SCHEMAS)}}]
    elif k == 19: c["tools"] = rnd.choice(["x", [5], ["x"], [{}], [{"type": "function"}], [{"type": "function", "function": {}}], [{"type": "function", "function": None}], [{"type": "other", "function": {"name": "f"}}],
                                           [{"type": None, "function": {"name": "f"}}], [{"type": "function", "function": {"name": "bad name"}}], [{"type": "function", "function": {"name": "f", "parameters": []}}],
                                           [{"type": "function", "function": {"name": "f", "description": 5}}], [{"type": "function", "function": {"name": "f", "strict": rnd.choice(["TRUE", " true", 2, "Y", 1.0, [], "maybe"])}}],
                                           [{"type": "function", "function": {"name": "f\n"}}], [{"type": "function", "function": "f"}], [{"type": "function", "function": {"name": 5}}], None, [], {}])
    elif k == 20: c["continue_final_message"] = rnd.choice([True, True, False, "yes", "maybe", 1, 2, None, "False", 0.0])
    elif k == 21: c["reasoning_effort"] = rnd.choice(["medium", "none", "bogus", 5, "minimal", "xhigh", "HIGH", "", True])
    elif k == 22: c["response_format"] = rnd.choice([{"type": "json_object"}, {"type": "text"}, None, {}, {"type": "json_schema", "json_schema": {"name": "n", "schema": schema()}}, {"type": "json_schema", "json_schema": {"name": "n", "schema": rnd.choice(BAD_SCHEMAS + OK_SCHEMAS)}},
                                                     {"type": "json_schema"}, {"type": "json_schema", "json_schema": {"schema": {}}}, {"type": None}, {"type": "bogus"}, {"type": "text", "json_schema": {"name": "n", "schema": {"type": "nope"}}}, "json",
                                                     {"type": "json_schema", "json_schema": {"name": "n", "schema": schema(), "strict": rnd.choice([None, True, "no", 5]), "description": rnd.choice([None, "d", 5])}}, {"type": "json_object", "json_schema": None},
                                                     {"type": "text", "json_schema": {"name": "n", "schema": {"a": [1.0, None]}}}, {"type": "json_schema", "json_schema": {"name": "n", "schema": {"a": [1.0, None, "é"]}, "extra": 1}}, {"type": "json_schema", "json_schema": {"name": 5, "schema": {}}},
                                                     {"type": "json_schema", "json_schema": {"name": "n", "schema": []}}, {"type": "json_schema", "json_schema": []}])
    elif k == 23: c["messages"] = rnd.choice([[], [m[0]] if m else [], m[:1] + [{"role": "tool", "tool_call_id": "abc", "content": "x"}], [{"role": "tool", "tool_call_id": "abc", "content": "x"}] + m, ["x"] + m, m + [5]])
    elif k == 24: m.append(system())
    elif k == 25: m.append(assistant(rnd.random() < 0.5))
    elif k == 26 and pick("tool"): pick("tool")["name"] = rnd.choice(["bad name", "ok", "ok\n", None, 5, "", "x" * 65])
    elif k == 27 and pick("tool"): pick("tool")["content"] = rnd.choice([None, 5, [{"type": "thinking", "thinking": "t"}], [], [{"type": "text", "text": ""}]])
    elif k == 28 and m: m.insert(rnd.randrange(len(m) + 1), system())
    elif k == 29 and m: m.insert(rnd.randrange(len(m) + 1), {"role": "user", "content": text()})
    elif k == 30 and pick("tool"): m.insert(rnd.randrange(len(m) + 1), copy.deepcopy(pick("tool")))
    elif k == 31 and pick("assistant"): a = pick("assistant"); a.pop("tool_calls", None); a["content"] = rnd.choice(["", None, [], [{"type": "text", "text": ""}], [{"type": "thinking", "thinking": ""}], " "])
    elif k == 32 and pick("assistant"): pick("assistant")["prefix"] = True
    elif k == 33 and pick("system"): pick("system")["content"] = rnd.choice([None, [{"type": "thinking", "thinking": "t"}], [], 5, ""])


cases = []
for i in range(N):
    c = {"op": "encode", "messages": conversation()}
    if rnd.random() < 0.45: c["tools"] = [tool() for _ in range(rnd.randrange(4))]
    if rnd.random() < 0.6: c["reasoning_effort"] = rnd.choice(["low", "high", "max", None])
    if rnd.random() < 0.1: c["response_format"] = rnd.choice([{"type": "json_object"}, {"type": "text"}, {"type": "json_schema", "json_schema": {"name": "n", "schema": schema(), "strict": True}}])
    if c["messages"][-1]["role"] == "assistant" and rnd.random() < 0.9: c["continue_final_message"] = True
    for _ in range(rnd.choice([0, 0, 0, 0, 0, 1, 1, 2])):
        try: breaks(c)
        except (AttributeError, KeyError, TypeError, IndexError): pass       # a change on top of another that left nothing to change
    cases.append(c)
n_enc = len(cases)


def encode_ref(c):
    kw = {k: copy.deepcopy(c[k]) for k in ("reasoning_effort", "response_format", "continue_final_message") if k in c}
    req = ChatCompletionRequest.from_openai(copy.deepcopy(c["messages"]), copy.deepcopy(c.get("tools")), **kw)
    return req, mt.encode_chat_completion(req).tokens


def parse_ref(tokens):
    """The reply as the library's detokenize endpoint reads it: (chunks, calls, ended)."""
    content_tokens, calls_tokens = _split_content_and_tool_calls(tokens, CALLS)
    chunks = [(think, tk.decode(ch, special_token_policy=SpecialTokenPolicy.IGNORE), bool(think) and ch[-1] == THINK_E)
              for ch, think in _split_content_and_think_chunks(content_tokens, THINK, THINK_E) if ch != [EOS]]
    calls = [(t.function.name, t.function.arguments) for t in _decode_tool_calls(calls_tokens, tk)] if calls_tokens else []
    return chunks, calls, tokens[-1] == EOS


def expected(m):
    """What reading an assistant message's ids back must give, from the message itself; None when it cannot be read back."""
    fffd = lambda s: re.sub("[\ud800-\udfff]", "\ufffd", s)  # what the ids hold of a surrogate on its own
    chunks = []
    content = m.content or []
    if isinstance(content, str):
        content = [TextChunk(text=content.rstrip(" ") if m.prefix else content)]
    for ch in content:
        open_think = bool(chunks) and chunks[-1][0] and not chunks[-1][2]
        if isinstance(ch, ThinkChunk):
            if open_think: return None
            chunks.append((True, fffd(ch.thinking), ch.closed))
        elif open_think: chunks[-1] = (True, chunks[-1][1] + fffd(ch.text), False)
        elif ch.text: chunks.append((False, fffd(ch.text), False))
    calls = []
    for t in m.tool_calls or []:
        try: v = json.loads(fffd(t.function.arguments))
        except (ValueError, RecursionError): v = fffd(t.function.arguments)
        if v is None: v = {}                                  # null reads as no arguments
        if not isinstance(v, (dict, str)): return None
        calls.append((t.function.name, v))
    return chunks, calls, not m.prefix


want, turns = [], []
for c in cases[:n_enc]:
    try:
        req, ids = encode_ref(c)
    except Exception as ex:
        want.append(("refused", repr(ex)))
        continue
    want.append(("ids", ids))
    for m in mt._instruct_request_normalizer.from_chat_completion_request(req).messages:
        if isinstance(m, AssistantMessage):
            turns.append((mt.instruct_tokenizer.encode_assistant_message(m, False), m))
for ids, m in turns:
    cases.append({"op": "parse", "gen": ids})
for ids, m in turns:
    cases.append({"op": "stream", "gen": ids})

# Replies that are not well formed: think blocks that nest or never open, calls without arguments or with two, bytes that are no text.
SOME = [tk.encode(s, bos=False, eos=False) for s in ["Hello", " world", "{\"a\": 1}", "{\"city\": \"Paris\", \"n\": [1, 2]}", "get_weather", "f", "é😀", "\n\n", "{\"a\": ", "\"str\"", "5", "[1]", "{}", " {\"x\": null} ", "{'a': 1}", "[INST]"]]
noise = []
for _ in range(max(200, N // 3)):
    ids = []
    for _ in range(rnd.randrange(1, 12)):
        k = rnd.random()
        if k < 0.4: ids += rnd.choice(SOME)
        elif k < 0.5: ids += [1000 + rnd.randrange(256) for _ in range(rnd.randrange(1, 4))]
        elif k < 0.6: b = rnd.choice(["é", "日", "😀", "\u07ff", "\ud7ff", "\U0010ffff"]).encode(); ids += [1000 + x for x in b[:rnd.randrange(1, len(b) + 1)]]
        else: ids.append(rnd.choice([THINK, THINK_E, CALLS, ARGS, CALLS, ARGS, INST, 20]))
    if rnd.random() < 0.6: ids.append(EOS)
    noise.append(ids)
    cases.append({"op": "parse", "gen": ids})
for ids in noise:
    cases.append({"op": "stream", "gen": ids})
MEDIA = [[{"role": "user", "content": [{"type": "text", "text": "what is this"}, {"type": t, t: {"url": "data:image/png;base64,AAAA"}}]}] for t in ("image_url", "audio_url")] + \
        [[{"role": "user", "content": [{"type": "image", "image": "AAAA"}]}], [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]]
for m in MEDIA:
    cases.append({"op": "encode", "messages": m})

with open(d + "/in.jsonl", "wb") as f:
    for c in cases:
        try: f.write(json.dumps(c, ensure_ascii=False).encode("utf-8") + b"\n")
        except UnicodeEncodeError: f.write(json.dumps(c).encode("ascii") + b"\n")   # a surrogate on its own can only be written as an escape
subprocess.run([exe, packed + "/tok.bin", d + "/in.jsonl", d + "/out.jsonl"], check=True)
got = []
for l in open(d + "/out.jsonl", "rb").read().decode("utf-8").split("\n")[:-1]:
    try: got.append(json.loads(l))
    except ValueError as ex: print("bad output line", len(got), repr(ex)[:80], ascii(l[:300])); sys.exit(1)
assert len(got) == len(cases), (len(got), len(cases))


def same(a, b):
    if isinstance(a, float) and isinstance(b, float): return a == b or (math.isnan(a) and math.isnan(b))
    if type(a) is not type(b): return False
    if isinstance(a, dict): return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


shown = {}
def report(kind, *what):
    shown[kind] = shown.get(kind, 0) + 1
    if shown[kind] <= 4: print("MISMATCH", kind, *what)


# ---- encode ----
toks = refused = bad_enc = 0
for i, (c, (kind, w), g) in enumerate(zip(cases, want, got)):
    if kind == "refused":
        refused += 1
        if "error" not in g: bad_enc += 1; report("the reference refuses, the engine does not:", w[:200], "\n   ", json.dumps(c, ensure_ascii=True)[:700])
        continue
    toks += len(w)
    if "error" in g: bad_enc += 1; report("the engine refuses, the reference does not:", g["error"], "\n   ", json.dumps(c, ensure_ascii=True)[:700])
    elif g["ids"] != w:
        bad_enc += 1
        k = next((j for j, (x, y) in enumerate(zip(g["ids"], w)) if x != y), min(len(g["ids"]), len(w)))
        report("ids at", k, "of", len(w), "\n    got ", ascii(tk.decode(g["ids"][max(0, k - 8):k + 8], special_token_policy=SpecialTokenPolicy.KEEP)), "\n    want", ascii(tk.decode(w[max(0, k - 8):k + 8], special_token_policy=SpecialTokenPolicy.KEEP)), "\n   ", json.dumps(c, ensure_ascii=True)[:700])
print(f"encode: {n_enc} conversations, {refused} refused by the reference, {toks} tokens, {bad_enc} mismatches")


# ---- parse ----
def calls_same(mine, theirs):
    if len(mine) != len(theirs): return False
    for a, (name, args) in zip(mine, theirs):
        if a["name"] != name: return False
        if a["object"]:
            if not isinstance(args, dict):
                try: args = json.loads(args)
                except ValueError: return False
            if not same(json.loads(a["arguments"]), args): return False
        elif a["arguments"] != args: return False
    return True


def check_parse(ids, g, kind):
    try:
        chunks, calls, ended = parse_ref(ids) if ids else ([], [], False)   # a reply to continue that is only spaces has no ids
    except Exception as ex:
        if "error" not in g: report(kind + ": the reference cannot read it, the engine can:", repr(ex)[:120], ids[:60], json.dumps(g, ensure_ascii=True)[:300]); return False
        return True
    ok = "error" not in g and [(x["think"], x["text"], x["think"] and x["closed"]) for x in g["chunks"]] == chunks and calls_same(g["calls"], calls) and g["finished"] == ended
    if ok:
        flat = "".join(t for think, t, _ in chunks if not think), "\n".join(t for think, t, _ in chunks if think) if any(think for think, _, _ in chunks) else None
        ok = (g["content"], g["reasoning"]) == flat
    if not ok: report(kind + " got", json.dumps(g, ensure_ascii=True)[:500], "\n    want", ascii((chunks, calls, ended))[:500], "\n   ", ids[:80])
    return ok


def check_stream(g, s, kind, ids):
    """The pieces of a reply read one id at a time against the same reply read whole."""
    if "error" in g:
        return True                                           # what is not well formed is told by parse; the pieces of it are not held to anything
    ok = not s["broken"] and s["content"] == g["content"] and s["reasoning"] == (g["reasoning"] or "") and s["finished"] == g["finished"] and len(s["calls"]) == len(g["calls"])
    for a, b in zip(s["calls"], g["calls"]) if ok else []:
        v = json.loads(a["arguments"])
        if v is None: v = {}                                  # the pieces are the model's own text, where null is no arguments
        ok = ok and a["name"] == b["name"] and (same(v, json.loads(b["arguments"])) if b["object"] else v == b["arguments"])
    if not ok: report(kind + " got", json.dumps(s, ensure_ascii=True)[:500], "\n    whole", json.dumps(g, ensure_ascii=True)[:500], "\n   ", ids[:80])
    return ok


at = n_enc
bad_parse = bad_msg = unreadable = bad_stream = 0
for k, (ids, m) in enumerate(turns):
    g, s = got[at + k], got[at + len(turns) + k]
    bad_parse += not check_parse(ids, g, "parse")
    e = expected(m)
    if e is None:
        unreadable += 1
        if "error" not in g: bad_msg += 1; report("parse: the message cannot come back, the engine reads it:", json.dumps(g, ensure_ascii=True)[:300], ascii(m)[:300])
    elif "error" in g or [(x["think"], x["text"], x["think"] and x["closed"]) for x in g["chunks"]] != e[0] or not calls_same(g["calls"], e[1]) or g["finished"] != e[2]:
        bad_msg += 1; report("parse: not the message. got", json.dumps(g, ensure_ascii=True)[:500], "\n    message", ascii(m)[:500])
    bad_stream += not check_stream(g, s, "stream", ids)
at += 2 * len(turns)
print(f"parse: {len(turns)} assistant turns ({unreadable} that cannot be read back: a think block in an open one, arguments that are no object), {bad_parse} mismatches with the reference's reading, {bad_msg} with the message, {bad_stream} read one id at a time")
bad_noise = bad_noise_stream = refused_noise = 0
for k, ids in enumerate(noise):
    g, s = got[at + k], got[at + len(noise) + k]
    refused_noise += "error" in g
    bad_noise += not check_parse(ids, g, "malformed reply")
    bad_noise_stream += not check_stream(g, s, "malformed reply, stream", ids)
at += 2 * len(noise)
print(f"malformed replies: {len(noise)} ({refused_noise} refused), {bad_noise} mismatches with the reference's reading, {bad_noise_stream} read one id at a time")
media = sum("error" in g and "not supported" in g["error"] for g in got[at:])
print(f"images and audio: {media} of {len(MEDIA)} refused by the engine (not compared: the engine does not take them yet)")

bad = bad_enc + bad_parse + bad_msg + bad_stream + bad_noise + bad_noise_stream + (len(MEDIA) - media)
print(f"{n_enc} conversations, {toks} tokens, {bad} mismatches")
shutil.rmtree(d, ignore_errors=True)
sys.exit(1 if bad else 0)
