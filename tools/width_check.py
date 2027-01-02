"""width_check.py <serve-q4 exe> <packed dir> <drafter dir> [tag]: the same reply whichever launches read the prompt.

Prompts around the widths of the prompt launches, each read in every way there is: launches of at most 128, 384, 512, 640, 768 and 1024
columns (ENGINE_WIDE), the narrowest width that takes it all (ENGINE_SPLIT=0), and what the server does by itself. The text and the
token count of every reply have to be the same in all of them. Exit 1 if one is not."""
import http.client, json, os, random, subprocess, sys, tempfile, time
exe, pack, draft = map(os.path.abspath, sys.argv[1:4]); tag = sys.argv[4] if len(sys.argv) > 4 else "s4"; PORT = 8299
LENGTHS = (120, 190, 250, 300, 380, 500, 515, 630, 700, 760, 1000, 1030, 1250, 1500, 1650, 2080, 2600, 3500)
WAYS = [("by itself", {})] + [(f"at most {w}", {"ENGINE_WIDE": str(w)}) for w in (128, 384, 512, 640, 768, 1024)] + [("narrowest", {"ENGINE_SPLIT": "0"})]
NOUNS = "river stone window letter garden winter market engine paper silver mountain story bridge candle forest number harbour teacher music planet copper village".split()
ASKS = ["Write a short story with five of these words.", "Which of these words name something you can hold? Explain.", "Sort the first ten of these words and say why each one is where it is."]

def run(env):
    log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace"); out = []; rng = random.Random(11)
    p = subprocess.Popen([exe, pack, tag, "8", str(PORT)], env=dict(os.environ, ENGINE_CTX="8192", ENGINE_AHEAD="0", ENGINE_DRAFTER=draft, **env), stdout=log, stderr=log)
    try:
        for _ in range(240):
            if p.poll() is not None: break
            try: c = http.client.HTTPConnection("127.0.0.1", PORT); c.request("GET", "/health"); c.getresponse().read(); break
            except OSError: time.sleep(1)
        if p.poll() is not None: log.seek(0); sys.exit("the server did not start: " + log.read()[-400:])
        for k, n in enumerate(LENGTHS):
            text = " ".join(rng.choice(NOUNS) for _ in range(n)) + ". " + ASKS[k % len(ASKS)]
            c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}), {"Content-Type": "application/json"})
            d = json.loads(c.getresponse().read()); out.append((d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"], d["choices"][0]["message"]["content"]))
    finally:
        p.terminate(); p.wait()
    return out

base, bad = None, 0
for name, env in WAYS:
    got = run(env); base = base or got; off = [b[0] for a, b in zip(got, base) if a != b]; bad += len(off)
    print(f"{name:12s} {len(got)} replies, {sum(g[1] for g in got)} tokens" + (f": NOT THE SAME at prompts of {off} tokens" if off else ", the same"), flush=True)
if len({b[2] for b in base}) < len(base) // 2: sys.exit("the replies are too alike to show anything")
print("every way gives the same replies" if not bad else f"{bad} replies differ"); sys.exit(1 if bad else 0)
