"""Many requests at once on a server with 32 slots: sampled bursts of 17, 28 and 32 have to be answered, and after them 32 greedy replies have to
be the same one at a time and all at once. The graphs of sampled launches are made when first needed, so a burst reaches what greedy runs do not.

    python tools/burst_check.py <server exe> <packed dir> <drafter dir>     exit code 0: all held
"""
import sys, os, subprocess, time, json, http.client, threading
exe = os.path.abspath(sys.argv[1]); PACKED, DRAFTER = sys.argv[2], sys.argv[3]; PORT = 8298
env = {**os.environ, "ENGINE_CTX": "1536", "ENGINE_DRAFTER": DRAFTER}; env["PATH"] = os.path.join(os.environ["CUDA_PATH"], "bin", "x64") + ";" + env["PATH"]
THINGS = "a lighthouse;sorting a list;the tides;a rainy market;binary search;an old violin;soil;a chess opening;glass;a night train;prime numbers;bread;a desert town;queues;volcanoes;a lost key".split(";")
KINDS = ["Write a short story about {}.", "Explain {} in three paragraphs.", "Write Python code that has to do with {}.", "Make a table about {}."]
Q = [KINDS[(i + i // 16) % 4].format(THINGS[i % 16]) for i in range(32)]
def ask(i, temp, out):
    try:
        c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": Q[i]}], "max_tokens": 200, "temperature": temp, "seed": i}), {"Content-Type": "application/json"})
        m = json.loads(c.getresponse().read())["choices"][0]["message"]; out[i] = json.dumps([m.get("content"), m.get("reasoning_content")])
    except (OSError, http.client.HTTPException, ValueError, KeyError): out[i] = None
def burst(n, temp):
    out = [None] * n; th = [threading.Thread(target=ask, args=(i, temp, out)) for i in range(n)]; [t.start() for t in th]; [t.join() for t in th]; return out
log = open(exe + ".burst.log", "w"); p = subprocess.Popen([exe, PACKED, "s4", "32", str(PORT)], env=env, stdout=log, stderr=log); good = True
try:
    while True:
        if p.poll() is not None: print("ended before it answered"); sys.exit(1)
        try: c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3); c.request("GET", "/health"); c.getresponse().read(); break
        except OSError: time.sleep(0.5)
    for n in (17, 28, 32):
        k = sum(o is not None for o in burst(n, 0.9)); good &= k == n; print(f"{n} sampled at once: {k} answered", "" if p.poll() is None else "(the server ended)")
    one = [None] * 32; [ask(i, 0, one) for i in range(32)]; many = burst(32, 0)
    same = sum(a is not None and a == b for a, b in zip(one, many)); good &= same == 32; print(f"32 greedy, one at a time and all at once: {same} of 32 the same")
finally: p.kill(); p.wait()
sys.exit(0 if good else 1)
