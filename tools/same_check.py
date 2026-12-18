"""The same replies from two servers: 3 prompts one at a time, then 8 at once; greedy, 200 tokens; md5 of each reply's text.

    python tools/same_check.py <server exe> <packed dir> <drafter dir>     run it for each server and compare the lines
"""
import sys, os, subprocess, time, json, http.client, hashlib, threading
exe = os.path.abspath(sys.argv[1]); PACKED, DRAFTER = sys.argv[2], sys.argv[3]; PORT = 8298
env = {**os.environ, "ENGINE_CTX": "8192", "ENGINE_DRAFTER": DRAFTER}; env["PATH"] = os.path.join(os.environ["CUDA_PATH"], "bin", "x64") + ";" + env["PATH"]
Q = ["Write a Python function that merges two sorted lists, with tests.", "Explain in five paragraphs why the sky is blue.", "Write a fairy tale about a fox.",
     "Write quicksort in C with comments.", "Make a table of the planets with mass, radius and number of moons.", "Summarize the causes of the first world war.",
     "Implement an LRU cache in C++ and explain it.", "Compare TCP and UDP."]
log = open(exe + ".same.log", "w"); p = subprocess.Popen([exe, PACKED, "s4", "8", str(PORT)], env=env, stdout=log, stderr=log)
def ask(q):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0}), {"Content-Type": "application/json"})
    return json.loads(c.getresponse().read())["choices"][0]["message"]["content"]
try:
    while True:
        if p.poll() is not None: print("ended"); sys.exit(1)
        try: c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3); c.request("GET", "/health"); c.getresponse().read(); break
        except OSError: time.sleep(0.5)
    one = [hashlib.md5(ask(q).encode()).hexdigest()[:8] for q in Q[:3]]
    res = [None] * 8; th = [threading.Thread(target=lambda i=i: res.__setitem__(i, hashlib.md5(ask(Q[i]).encode()).hexdigest()[:8])) for i in range(8)]
    [t.start() for t in th]; [t.join() for t in th]
    print("one at a time", " ".join(one), "| eight at once", " ".join(res))
finally: p.kill(); p.wait()
