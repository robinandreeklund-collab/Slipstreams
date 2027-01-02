"""ahead_check.py <serve-q4 exe> <packed dir> <drafter dir> [tag]: a next turn that comes while the reply before it is read ahead.

Eight conversations of four turns, with several pauses between a reply and the next request, so that the request comes before the
reading ahead, in the middle of it and after it; every second turn another conversation comes in between. The replies have to be
those of a server that reads nothing ahead (ENGINE_AHEAD=0), word for word. Exit 1 if one is not, or if nothing was read ahead."""
import http.client, json, os, subprocess, sys, tempfile, time
exe, pack, draft = map(os.path.abspath, sys.argv[1:4]); tag = sys.argv[4] if len(sys.argv) > 4 else "s4"; PORT = 8299; PAUSES = (0, 12, 17, 24, 32, 45, 120)
TOPICS = ["a tide table", "a bread oven", "a bicycle gear", "a water mill", "a street map", "a pendulum clock", "a seed bank", "a letter press"]
TURNS = ["Explain how {} works, in about {} words.", "Now as a numbered list of its parts.", "Which part fails first, and why? Two sentences.", "Write a short Python function that has to do with it."]

def run(ahead):
    log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace"); out = []
    env = dict(os.environ, ENGINE_AHEAD=ahead, ENGINE_AHEADMIN="16", ENGINE_CTX="8192", ENGINE_DRAFTER=draft)
    p = subprocess.Popen([exe, pack, tag, "8", str(PORT)], env=env, stdout=log, stderr=log)
    try:
        for _ in range(240):
            if p.poll() is not None: sys.exit("the server stopped at its start")
            try: c = http.client.HTTPConnection("127.0.0.1", PORT); c.request("GET", "/health"); c.getresponse().read(); break
            except OSError: time.sleep(1)
        else: sys.exit("the server did not start")
        def ask(m, n):
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": m, "max_tokens": n, "temperature": 0, "enable_thinking": False}), {"Content-Type": "application/json"})
            return json.loads(c.getresponse().read())["choices"][0]["message"]["content"] or ""
        def wait(ms):
            e = time.perf_counter() + ms / 1e3
            while time.perf_counter() < e: pass
        for pause in PAUSES:
            for i, t in enumerate(TOPICS):
                m = []
                for k, q in enumerate(TURNS):
                    m.append({"role": "user", "content": (f"[{pause}] " if not k else "") + q.format(t, 60 + 90 * i)})
                    x = ask(m, 1000); out.append(x); m.append({"role": "assistant", "content": x}); wait(pause)
                    if (i + k) % 2: out.append(ask([{"role": "user", "content": f"[{pause} {i} {k}] Name three things found near {t}."}], 60)); wait(pause)
    finally: p.kill(); p.wait()
    log.seek(0); n = [int(l.split(" replies read ahead")[0].split()[-1]) for l in log if " replies read ahead" in l]
    return out, n[-1] if n else 0

a, none = run("0"); b, n = run("1"); same = sum(x == y for x, y in zip(a, b))
print(f"{same} of {len(a)} replies the same as without reading ahead; {n} replies read ahead to their end")
sys.exit(0 if same == len(a) == len(b) and n and not none else 1)
