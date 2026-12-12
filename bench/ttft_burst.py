# Time to first token when many requests arrive at once, through HTTP (streaming), for a server already running.
#   python bench/ttft_burst.py <port> <json with prompt_ids/ref_ids> <requests> <prompt tokens> [rounds]
# All requests of a round are sent together (each with its own prompt of that length); per round the median and the
# worst time to first token and the time until every request has its first token. The best round is reported.
import json, sys, time, threading, http.client, statistics
port, ref, nreq, plen = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 5
gold = json.load(open(ref, encoding="utf-8")); ids = [t for g in gold for t in g["prompt_ids"] + g["ref_ids"]]
while len(ids) < plen + nreq + 8: ids += ids
def ask(prompt, max_tokens, res, i, gate):
    c = http.client.HTTPConnection("127.0.0.1", port); c.connect()
    body = json.dumps({"model": "slipstream", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": True})
    gate.wait(); t0 = time.perf_counter()
    c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse(); first = None
    while True:
        line = r.readline()
        if not line: break
        if first is None and line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"): first = time.perf_counter() - t0
    c.close(); res[i] = first
best = None
for rnd in range(rounds + 1):                              # the first round warms up
    res = [None] * nreq; gate = threading.Event()
    th = [threading.Thread(target=ask, args=(ids[i:i + plen], 8, res, i, gate)) for i in range(nreq)]
    for t in th: t.start()
    time.sleep(0.3); gate.set()
    for t in th: t.join()
    v = sorted(x * 1e3 for x in res if x is not None)
    if rnd and len(v) == nreq and (best is None or v[-1] < best[-1]): best = v
    time.sleep(0.2)
print(f"{nreq} requests at once, {plen} prompt tokens each: TTFT median {statistics.median(best):.1f} ms, worst {best[-1]:.1f} ms" if best else "failed")
