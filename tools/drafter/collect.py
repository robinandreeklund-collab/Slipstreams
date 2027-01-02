"""collect.py <port> <prompts.jsonl> <at once> <tokens>: sends every prompt to the engine, greedy. The replies are what ENGINE_IDLOG keeps."""
import json, sys, threading, urllib.request, queue, time
port, inp, n_par, mt = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
items = [json.loads(l) for l in open(inp, encoding='utf-8')]
q = queue.Queue(); [q.put(x) for x in items]; done = [0]; toks = [0]; t0 = time.time(); lock = threading.Lock()
def work():
    while True:
        try: it = q.get_nowait()
        except queue.Empty: return
        body = json.dumps({"messages": [{"role": "user", "content": it["p"]}], "max_tokens": mt, "temperature": 0,
                           "chat_template_kwargs": {"enable_thinking": it["think"]}}).encode()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600))
            with lock:
                done[0] += 1; toks[0] += r["usage"]["completion_tokens"]
                if done[0] % 50 == 0: print(f"{done[0]}/{len(items)} {toks[0]} tokens {toks[0]/(time.time()-t0):.0f} tok/s", flush=True)
        except Exception as e: print("error", e, flush=True)
ts = [threading.Thread(target=work) for _ in range(n_par)]; [t.start() for t in ts]; [t.join() for t in ts]
print("done", done[0], toks[0], f"{time.time()-t0:.0f} s")
