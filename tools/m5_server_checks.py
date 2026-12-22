"""Checks of a running Mistral 5 Nano server (serve-m5) before it goes anywhere: python -I tools/m5_server_checks.py <mode> ...

  same <port> <out>             3 chats one at a time, then 8 at once (queued by the server); greedy, 200 tokens; md5
                                of each reply. Writes the line to <out>; run it against two servers and compare the lines.
                                Inside one server the first three of the eight must equal the three asked alone.
  record <port> <file.json>     4 chats of 3 turns, each turn continued from the replies before it (the client sends the
                                whole conversation with each reply's reasoning and content, as clients do); greedy,
                                reasoning effort low, 1,000 tokens; every request and reply kept. A reply with no content
                                (its tokens all spent reasoning) ends its chat, since the protocol wants content.
  replay <port> <file.json>     every turn of the recorded chats sent again, as a cold request to a server started
                                afresh, the last turns first; each reply set beside the recorded one.
  load <port> <n> <out> <k> <ids>..  the memory check: a prompt of n ids (the texts given, repeated) with 512 tokens to
                                write, and at the same time k requests of 1,200 tokens of the first text; every reply must
                                come back whole. The card's memory is logged by the caller.

Exit status 1 when a reply is missing or, for same and replay, when a reply differs.
"""
import sys, json, hashlib, http.client, threading


def post(port, path, body, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); raw = r.read(); c.close()
    if r.status != 200: raise RuntimeError("HTTP %d: %s" % (r.status, raw[:300].decode("utf-8", "replace")))
    return json.loads(raw)


def chat(port, messages, max_tokens, effort=None):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0}
    if effort: body["reasoning_effort"] = effort
    j = post(port, "/v1/chat/completions", body)
    m = j["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or "",
            "finish_reason": j["choices"][0].get("finish_reason"), "tokens": j.get("usage", {}).get("completion_tokens")}


def md5(rep): return hashlib.md5(json.dumps([rep["reasoning_content"], rep["content"]]).encode()).hexdigest()[:8]


Q = ["Write a Python function that merges two sorted lists, with tests.", "Explain in five paragraphs why the sky is blue.",
     "Write a fairy tale about a fox.", "Write quicksort in C with comments.",
     "Make a table of the planets with mass, radius and number of moons.", "Summarize the causes of the first world war.",
     "Implement an LRU cache in C++ and explain it.", "Compare TCP and UDP."]
CHATS = [["What is a hash table?", "How does it handle collisions?", "Show a small one in Python."],
         ["Plan a three-day trip to Rome.", "Make day two cheaper.", "Put the whole plan in a table."],
         ["Explain recursion to a child.", "Now give an example with stairs.", "Write it as a short poem."],
         ["What causes inflation?", "What can a central bank do about it?", "Summarize both answers in three bullets."]]


def same(port, out):
    one = [md5(chat(port, [{"role": "user", "content": q}], 200)) for q in Q[:3]]
    res = [None] * 8
    def go(i): res[i] = md5(chat(port, [{"role": "user", "content": Q[i]}], 200))
    th = [threading.Thread(target=go, args=(i,)) for i in range(8)]; [t.start() for t in th]; [t.join() for t in th]
    if None in res: print("same: A REPLY IS MISSING"); return 1
    line = "one at a time " + " ".join(one) + " | eight at once " + " ".join(res)
    open(out, "w").write(line + "\n"); print("same:", line)
    if one != res[:3]: print("same: THE FIRST THREE DIFFER ALONE AND QUEUED"); return 1
    print("same: the first three equal alone and queued"); return 0


def record(port, path):
    rec = []
    for c in CHATS:
        msgs = []
        for q in c:
            msgs.append({"role": "user", "content": q}); req = [dict(m) for m in msgs]
            rep = chat(port, req, 1000, "low"); rec.append({"messages": req, "reply": rep})
            if not rep["content"]: print("record: a reply without content ends its chat"); break
            a = {"role": "assistant", "content": rep["content"]}
            if rep["reasoning_content"]: a["reasoning_content"] = rep["reasoning_content"]
            msgs.append(a)
    json.dump(rec, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("record: %d turns, %s tokens" % (len(rec), [r["reply"]["tokens"] for r in rec])); return 0


def replay(port, path):
    rec = json.load(open(path, encoding="utf-8")); bad = 0
    for k in reversed(range(len(rec))):
        r = rec[k]; rep = chat(port, r["messages"], 1000, "low"); a, b = r["reply"], rep
        eq = a["content"] == b["content"] and a["reasoning_content"] == b["reasoning_content"]
        if not eq:
            bad += 1; x, y = a["reasoning_content"] + a["content"], b["reasoning_content"] + b["content"]
            at = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
            print("replay: request %d: DIFFERS from character %d of %d/%d: %r | %r" % (k, at, len(x), len(y), x[at:at + 40], y[at:at + 40]))
    print("replay: %d of %d turns the same as continued" % (len(rec) - bad, len(rec))); return 1 if bad else 0


def load(port, n, out, k, files):
    txt = [[int(t) for t in open(f).read().split(",") if t.strip()] for f in files]
    long_ids = []
    while len(long_ids) < n:
        for t in txt: long_ids += t
    long_ids = long_ids[:n]; got = {}
    def go(name, ids, mt):
        try:
            j = post(port, "/v1/completions", {"prompt": ids, "max_tokens": mt, "temperature": 0})
            got[name] = (j.get("usage", {}).get("prompt_tokens"), j.get("usage", {}).get("completion_tokens"), j["choices"][0].get("finish_reason"))
        except Exception as e: got[name] = ("ERROR", str(e)[:200], None)
    jobs = [("long", long_ids, 512)] + [("short%d" % i, txt[0], 1200) for i in range(k)]
    th = [threading.Thread(target=go, args=j) for j in jobs]; [t.start() for t in th]; [t.join() for t in th]
    open(out, "w").write(json.dumps(got) + "\n")
    ok = True
    for name, _, mt in jobs:
        g = got.get(name); print("load: %s: prompt %s, written %s, %s" % ((name,) + tuple(g) if g else (name, None, None, None)))
        if not g or g[0] == "ERROR" or not g[1]: ok = False
    print("load: every reply whole" if ok else "load: A REPLY IS MISSING"); return 0 if ok else 1


if __name__ == "__main__":
    m, port = sys.argv[1], int(sys.argv[2])
    if m == "same": sys.exit(same(port, sys.argv[3]))
    if m == "record": sys.exit(record(port, sys.argv[3]))
    if m == "replay": sys.exit(replay(port, sys.argv[3]))
    if m == "load": sys.exit(load(port, int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6:]))
    sys.exit("modes: same, record, replay, load")
