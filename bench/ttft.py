# Time to first token against prompt length, through HTTP (streaming), for a server already running.
#   python bench/ttft.py <port> <json with prompt_ids/ref_ids to cut prompts from> [background streams]
# Prompts are token-id arrays of the given lengths; each is sent 5 times, the median is reported. With background
# streams, that many long generations run while the timed requests arrive (what a prompt costs the others shows as
# their tokens per second).
import json, sys, time, threading, http.client, statistics
port, ref = int(sys.argv[1]), sys.argv[2]; bg = int(sys.argv[3]) if len(sys.argv) > 3 else 0
gold = json.load(open(ref, encoding="utf-8")); ids = [t for g in gold for t in g["prompt_ids"] + g["ref_ids"]]
while len(ids) < 1100: ids += ids
def ask(prompt, max_tokens, on_first=None):
    c = http.client.HTTPConnection("127.0.0.1", port); t0 = time.perf_counter()
    c.request("POST", "/v1/completions", json.dumps({"model": "slipstream", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True}), {"Content-Type": "application/json"})
    r = c.getresponse(); first = None; n = 0
    while True:
        line = r.readline()
        if not line: break
        if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
            n += 1
            if first is None: first = time.perf_counter() - t0
    c.close(); return first, n, time.perf_counter() - t0
stop = False; bg_tok = [0] * bg
def background(i):
    while not stop: bg_tok[i] += ask(ids[i:i + 8], 900)[1]
th = [threading.Thread(target=background, args=(i,), daemon=True) for i in range(bg)]
for t in th: t.start()
if bg: time.sleep(1.0)
ask(ids[:40], 4)
for n in (8, 32, 64, 128, 256, 512, 900):
    a = time.perf_counter(); b0 = sum(bg_tok)
    v = [ask(ids[k:k + n], 4)[0] * 1e3 for k in range(5)]
    print(f"prompt {n:4d} tokens: TTFT median {statistics.median(v):7.1f} ms (min {min(v):.1f})" + (f", {bg} background streams" if bg else ""))
stop = True
