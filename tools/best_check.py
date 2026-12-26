"""best_check.py <serve-q4 exe> <q4 exe> <packed dir> <drafter dir> [tag]: a served reply is the model's own best word, every time.

Twelve greedy requests, four of them with tools, are served one at a time and then all at once, with the drafter and all of the server's
shortcuts. Every prompt with its reply is then read by the engine in plain steps of one token (q4 --logits), and each token of the reply
has to be the one with the highest logit after what stands before it; a reply that ended by itself has to end where the model would.
A token that is not is printed with how far below the best it lies. Exit 1 if there is one. The logits take 1 MB a token, in the
folder for temporary files: the replies are read in groups of at most 400 tokens (or one longer reply), each group's file deleted after it."""
import http.client, json, os, subprocess, sys, tempfile, threading, time
import numpy as np
exe, q4, pack, draft = map(os.path.abspath, sys.argv[1:5]); tag = sys.argv[5] if len(sys.argv) > 5 else "s4"; PORT = 8299; MOST = 160; EOS = (248044, 248046)
TALK = ["Explain in one paragraph how a lock on a canal lifts a boat.", "Write a Python function that merges two sorted lists, with a docstring.", "List five things to check before a long bicycle tour, each with a reason.",
        "A train leaves at 14:20 and arrives at 17:05. It stops for 25 minutes in all. How long does it move? Show the steps.", "Write a short story about a lighthouse keeper who finds a letter.",
        "Translate to French and to German: The library closes at six, but the garden stays open.", "Give a JSON object with the name, height and first ascent of three mountains.", "Why is the sky dark at night? Answer for a curious ten-year-old."]
CALLS = ["What is the weather in Oslo and in Lima right now?", "Book a table for four at Harbour House on 3 May at 19:30, by the window.", "Convert 250 euros to yen, then tell me the weather in Osaka.", "Which tools do you have, and when would you use each?"]
fn = lambda name, text, **p: {"type": "function", "function": {"name": name, "description": text, "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in p.items()}, "required": list(p)[:2]}}}
TOOLS = [fn("get_weather", "The weather in a city now", city="string", unit="string"), fn("book_table", "Books a table at a restaurant", restaurant="string", date="string", time="string", guests="integer", wish="string"),
         fn("convert_money", "Converts an amount between currencies", amount="number", source="string", target="string")]
jobs = [{"messages": [{"role": "user", "content": t}]} for t in TALK] + [{"messages": [{"role": "user", "content": t}], "tools": TOOLS} for t in CALLS]

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    ids, docs, rows = (os.path.join(tmp, n) for n in ("ids.txt", "docs.txt", "logits.bin"))
    env = dict(os.environ, PATH=os.path.join(os.environ.get("CUDA_PATH", ""), "bin", "x64") + os.pathsep + os.environ["PATH"])
    with open(os.path.join(tmp, "serve.log"), "w") as log:
        p = subprocess.Popen([exe, pack, tag, "16", str(PORT)], env=dict(env, ENGINE_CTX="2048", ENGINE_DRAFTER=draft, ENGINE_IDLOG=ids), stdout=log, stderr=log)
        try:
            for _ in range(240):
                if p.poll() is not None: sys.exit("the server stopped at its start")
                try: c = http.client.HTTPConnection("127.0.0.1", PORT); c.request("GET", "/health"); c.getresponse().read(); break
                except OSError: time.sleep(1)
            else: sys.exit("the server did not start")
            bad = []
            def ask(j):
                c = http.client.HTTPConnection("127.0.0.1", PORT); c.request("POST", "/v1/chat/completions", json.dumps(dict(j, max_tokens=MOST, temperature=0, enable_thinking=False)), {"Content-Type": "application/json"})
                r = c.getresponse(); t = r.read()
                if r.status != 200: bad.append(t[:200])
            for j in jobs: ask(j)
            T = [threading.Thread(target=ask, args=(j,)) for j in jobs]
            for t in T: t.start()
            for t in T: t.join()
            if bad: sys.exit(f"{len(bad)} requests failed, the first with {bad[0]}")
        finally: p.terminate(); p.wait()
    time.sleep(3); served = [tuple(list(map(int, s.split())) for s in l.split("|")) for l in open(ids)]
    if len(served) != 2 * len(jobs): sys.exit(f"{len(served)} replies in the log, not {2 * len(jobs)}")
    uniq = sorted({(tuple(a), tuple(b)) for a, b in served}); groups = [[]]; seen = wrong = ends = 0
    for a, b in uniq:
        if groups[-1] and sum(len(x) + len(y) for x, y in groups[-1]) + len(a) + len(b) > 400: groups.append([])
        groups[-1].append((a, b))
    for group in groups:
        with open(docs, "w") as f: f.writelines(" ".join(map(str, a + b)) + "\n" for a, b in group)
        r = subprocess.run([q4, pack, tag, "--docs", docs, "--logits", rows, "--ctx", "2048"], env=env, capture_output=True, text=True, errors="replace")
        n = sum(len(a) + len(b) for a, b in group); size = os.path.getsize(rows) if os.path.exists(rows) else 0
        if r.returncode or not size or size % (4 * n): sys.exit("q4 --logits failed: " + (r.stderr or r.stdout)[-400:])
        L = np.memmap(rows, np.float32, "r", shape=(n, size // (4 * n))); at = 0
        for a, b in group:
            for i in range(len(a) - 1, len(a) + len(b)):
                row = np.asarray(L[at + i]); best = int(row.argmax())
                if i < len(a) + len(b) - 1:
                    t = (a + b)[i + 1]; seen += 1; ends += t in EOS
                    if t != best and row[t] < row[best]: wrong += 1; print(f"token {i + 1 - len(a)} of a reply of {len(b)}: {t} served, {best} is best, {row[best] - row[t]:.4f} above it")
                elif len(b) < MOST and b[-1] not in EOS:
                    ends += 1
                    if best not in EOS: wrong += 1; print(f"a reply ended after {len(b)} tokens, and the model would go on with {best}")
            at += len(a) + len(b)
        del L, row; os.remove(rows)
print(f"{len(served)} replies, {len(uniq)} different; {wrong} of {seen} tokens are not the model's best; {ends} replies ended by themselves")
sys.exit(1 if wrong else 0)
