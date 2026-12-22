"""burst_pair.py <old exe> <new exe> <packed dir> <drafter dir> <requests> [bursts a turn, 20] [turns, 4]: two servers on the same bursts of requests, paired.

<requests> is a folder of chat requests, a JSON body a file (*.json), or of recorded HTTP requests (*-req.bin, the last 13): the first is sent
alone, the next 4 at once, the next 8 at once, as truetok's last suite does. One burst takes a second or less and differs by some 3 % from the
next, so one is no measure: every burst is sent many times, each time with a new tag first in the prompt (nothing kept of it can be used), the
same tags to both servers, which take turns. Prints all tokens over the wall time, the paired difference with its 95 % interval, and whether
the replies are the same. Run it on a card that does nothing else; a turn waits until under 2,000 MB of it are taken."""
import glob, hashlib, http.client, json, math, os, re, statistics as st, subprocess, sys, threading, time
old, new, pack, draft, folder = map(os.path.abspath, sys.argv[1:6]); reps = int(sys.argv[6]) if len(sys.argv) > 6 else 20; turns = int(sys.argv[7]) if len(sys.argv) > 7 else 4; PORT = 8297
raw = sorted(glob.glob(os.path.join(folder, "*.json"))); read = lambda f: open(f, "rb").read()
jobs = [json.loads(read(f)) for f in raw[:13]] if raw else [json.loads(read(f).split(b"\r\n\r\n", 1)[1]) for f in sorted(glob.glob(os.path.join(folder, "*-req.bin")))[-13:]]
if len(jobs) != 13: sys.exit(f"{len(jobs)} requests, not 13")
for j in jobs: j.update(stream=True, stream_options={"include_usage": True}, temperature=0)
LEVELS = {1: jobs[:1], 4: jobs[1:5], 8: jobs[5:]}
def body(j, key):
    tag = hashlib.sha256(key.encode()).hexdigest()[:12]; m = [dict(x) for x in j["messages"]]; u = next(x for x in m if x["role"] == "user")
    if not isinstance(u["content"], str): sys.exit("a request's first user message is not plain text")
    s, n = re.subn(r"(cold-run:)[0-9a-f]{12}", lambda k: k[1] + tag, u["content"]); u["content"] = s if n else f"[run {tag}]\n\n" + s
    return json.dumps(dict(j, messages=m))
def ask(b, out, i):
    c = http.client.HTTPConnection("127.0.0.1", PORT); c.request("POST", "/v1/chat/completions", b, {"Content-Type": "application/json"}); r = c.getresponse(); n = 0; text = []
    if r.status != 200: out[i] = (0, f"error {r.status}"); return
    for line in r:
        if line.startswith(b"data: {"):
            d = json.loads(line[6:]); n = (d.get("usage") or {}).get("completion_tokens", n); text += [json.dumps(x.get("delta", {}), sort_keys=True) for x in d.get("choices", []) if x.get("delta")]
    out[i] = (n, "".join(re.findall(r'"(?:content|reasoning_content|arguments|name)": "((?:[^"\\]|\\.)*)"', "\n".join(text))))
def burst(bodies):
    out = [(0, "no reply")] * len(bodies); T = [threading.Thread(target=ask, args=(b, out, i)) for i, b in enumerate(bodies)]; t = time.perf_counter()
    for x in T: x.start()
    for x in T: x.join()
    t = time.perf_counter() - t; n = sum(a for a, _ in out)
    if not all(a for a, _ in out): sys.exit(f"a request failed: {[b[:80] for a, b in out if not a][0]}")
    return n / t, [b for _, b in out], n
taken = lambda: int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
env = dict(os.environ, ENGINE_CTX="8192", ENGINE_DRAFTER=draft, PATH=os.path.join(os.environ.get("CUDA_PATH", ""), "bin", "x64") + os.pathsep + os.environ["PATH"]); R = {}
for t in range(turns):
    for who in ("old", "new") if t % 2 == 0 else ("new", "old"):
        for _ in range(60):
            if taken() < 2000: break
            time.sleep(5)
        else: sys.exit("the card's memory is taken by something else")
        p = subprocess.Popen([old if who == "old" else new, pack, "s4", "8", str(PORT)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                if p.poll() is not None: sys.exit("the server stopped at its start")
                try: c = http.client.HTTPConnection("127.0.0.1", PORT); c.request("GET", "/health"); c.getresponse().read(); break
                except OSError: time.sleep(0.5)
            else: sys.exit("the server did not start")
            for k, L in LEVELS.items(): burst([body(j, f"first {t} {i}") for i, j in enumerate(L)])
            for r in range(reps):
                for k, L in LEVELS.items(): R[who, k, t * reps + r] = burst([body(j, f"{t} {r} {k} {i}") for i, j in enumerate(L)]); time.sleep(0.05)
        finally: p.terminate(); p.wait(); time.sleep(2)
n = turns * reps; differ = 0
for k in LEVELS:
    a, b = ([R[w, k, i] for i in range(n)] for w in ("old", "new")); d = [100 * (y[0] / x[0] - 1) for x, y in zip(a, b)]; same = sum(x[1] == y[1] for x, y in zip(a, b)); differ += n - same
    print(f"{k} at once: {st.mean(x[0] for x in a):,.0f} -> {st.mean(x[0] for x in b):,.0f} tok/s, {st.mean(d):+.2f} ± {1.96 * st.stdev(d) / math.sqrt(n):.2f} %; one burst's standard deviation {st.stdev(x[0] for x in a):.0f}; by turn {' '.join(f'{st.mean(d[t * reps:(t + 1) * reps]):+.1f}' for t in range(turns))}; the same replies in {same} of {n}")
sys.exit(1 if differ else 0)
