#!/usr/bin/env python3
"""One stream over HTTP: tokens a second, best of N, and what was answered.

    python bench/one_stream.py --port 8231 --max-tokens 512 --runs 4 [--prompt "..."] [--chat]

A request is streamed; the rate is completion tokens over the time from sending it to its last byte (so the prompt
and the first token are in it, as they are for whoever waits for the reply). The reply's text is hashed, so two
servers - or one server with and without its drafter - can be compared for the same answer."""
import argparse, hashlib, http.client, json, time

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--runs", type=int, default=4)
ap.add_argument("--prompt", default="Write a short story about a lighthouse keeper who finds a message in a bottle.")
ap.add_argument("--chat", action="store_true")
ap.add_argument("--think", action="store_true", help="leave the model's reasoning on (chat)")
ap.add_argument("--show", type=int, default=0, help="print this many characters of the reply")
a = ap.parse_args()

best = None; seen = set()
for run in range(a.runs):
    body = {"model": "x", "max_tokens": a.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    if a.chat:
        body["messages"] = [{"role": "user", "content": a.prompt}]
        if not a.think: body["enable_thinking"] = False
    else:
        body["prompt"] = a.prompt
    c = http.client.HTTPConnection("127.0.0.1", a.port); c.connect()   # before the clock, and no timeout: with one, Python on Windows takes 17 ms to connect
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions" if a.chat else "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); text = []; first = None; n = None; buf = b""
    while True:
        chunk = r.read1(65536)
        if not chunk: break
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            if not ev.startswith(b"data: ") or ev[6:] == b"[DONE]": continue
            j = json.loads(ev[6:])
            if j.get("usage"): n = j["usage"]["completion_tokens"]
            for ch in j.get("choices", []):
                d = ch.get("delta", ch)
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("text") or "")
                if piece:
                    if first is None: first = time.perf_counter()
                    text.append(piece)
    t1 = time.perf_counter(); c.close()
    s = "".join(text); h = hashlib.sha256(s.encode()).hexdigest()[:12]
    rate = n / (t1 - t0) if n else 0.0
    print("  run %d: %4s tokens in %7.1f ms = %6.1f tok/s (first text after %6.1f ms), reply %s" %
          (run, n, (t1 - t0) * 1e3, rate, ((first or t1) - t0) * 1e3, h))
    if best is None or rate > best[0]: best = (rate, n, h)
    seen.add(h)
    if a.show and run == 0: print("  " + s[:a.show].replace("\n", "\\n"))
# The same request must give the same reply every run: a server that answers a repeated prompt differently has lost
# state between requests (it happened: a prompt seen before was dropped), and one hash would not show it.
print("best of %d: %.1f tok/s, %s tokens, reply %s%s" % (a.runs, best[0], best[1], best[2], "" if len(seen) == 1 else "  THE REPLIES DIFFER BETWEEN RUNS: " + " ".join(sorted(seen))))
