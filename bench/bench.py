"""Neutral benchmark client for OpenAI-compatible engines (streamed /v1/chat/completions).

Measures at the client, with the same definition as TensorFold's community benchmark:
  decode tok/s = (completion_tokens - 1) / (last non-empty delivery - first non-empty delivery)
  TTFT         = first non-empty delivery - start of the request
Aggregate at N streams = sum of completion_tokens / wall time from the first start to the last delivery.

Standard library only. Line-by-line reads so that nothing is buffered between deliveries.
"""
import argparse
import http.client
import json
import statistics
import subprocess
import threading
import time

PROMPTS = {
    "code": "Write a complete Python implementation of a binary search tree with insert, delete, "
           "search and in-order traversal. Include type hints and docstrings.",
    "chat": "Explain in detail how a transformer language model generates text one token at a time, "
             "and why the key-value cache makes this faster.",
}


def one_request(host, port, model, prompt, max_tokens, temperature, out, idx, barrier):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    conn = http.client.HTTPConnection(host, port, timeout=600)
    conn.connect()
    barrier.wait()
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", body=body,
                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    resp = conn.getresponse()
    first = last = None
    deliveries = 0
    usage_tokens = None
    text = []
    if resp.status != 200:
        out[idx] = {"error": f"HTTP {resp.status}: {resp.read()[:300]!r}"}
        return
    while True:
        line = resp.readline()
        if not line:
            break
        now = time.perf_counter()
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        try:
            ev = json.loads(data)
        except ValueError:
            continue
        if ev.get("usage"):
            usage_tokens = ev["usage"].get("completion_tokens", usage_tokens)
        for ch in ev.get("choices") or []:
            delta = ch.get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece:
                if first is None:
                    first = now
                last = now
                deliveries += 1
                text.append(piece)
    conn.close()
    out[idx] = {"t0": t0, "first": first, "last": last, "deliveries": deliveries,
                "tokens": usage_tokens, "text": "".join(text)}


def run_round(args, prompt, streams):
    out = [None] * streams
    barrier = threading.Barrier(streams)
    threads = [threading.Thread(target=one_request,
                                args=(args.host, args.port, args.model, prompt, args.max_tokens,
                                      args.temperature, out, i, barrier)) for i in range(streams)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    errs = [o["error"] for o in out if o and "error" in o]
    if errs:
        raise RuntimeError(errs[0])
    per_tps, ttfts, total = [], [], 0
    for o in out:
        n = o["tokens"] if o["tokens"] else o["deliveries"]
        total += n
        ttfts.append((o["first"] - o["t0"]) * 1e3)
        if n > 1 and o["last"] > o["first"]:
            per_tps.append((n - 1) / (o["last"] - o["first"]))
    wall = max(o["last"] for o in out) - min(o["t0"] for o in out)
    decode_wall = max(o["last"] for o in out) - min(o["first"] for o in out)
    return {
        "tokens_total": total,
        "per_stream_tps_median": statistics.median(per_tps) if per_tps else None,
        "aggregate_tps_decode": (total - streams) / decode_wall if decode_wall > 0 else None,
        "aggregate_tps_wall": total / wall,
        "ttft_ms_median": statistics.median(ttfts),
        "ttft_ms_max": max(ttfts),
        "token_count_source": "usage" if out[0]["tokens"] else "deliveries",
        "first_text": out[0]["text"][:80],
    }


def gpu_state():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--streams", default="1,8,32")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    result = {"label": args.label, "model": args.model, "max_tokens": args.max_tokens,
              "temperature": args.temperature, "repeats": args.repeats,
              "gpu_before": gpu_state(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cells": []}
    for name, prompt in PROMPTS.items():
        for streams in [int(s) for s in args.streams.split(",")]:
            run_round(args, prompt, streams)  # warm-up, not counted
            rounds = [run_round(args, prompt, streams) for _ in range(args.repeats)]

            def med(key):
                vals = [r[key] for r in rounds if r[key] is not None]
                return round(statistics.median(vals), 2) if vals else None

            cell = {"prompt": name, "streams": streams,
                    "per_stream_tps": med("per_stream_tps_median"),
                    "aggregate_tps_decode": med("aggregate_tps_decode"),
                    "aggregate_tps_wall": med("aggregate_tps_wall"),
                    "ttft_ms": med("ttft_ms_median"), "ttft_ms_max": med("ttft_ms_max"),
                    "tokens_per_round": rounds[0]["tokens_total"],
                    "token_count_source": rounds[0]["token_count_source"],
                    "rounds": rounds}
            result["cells"].append(cell)
            print(f"{name:6s} streams={streams:3d}  per stream {cell['per_stream_tps']} tok/s  "
                  f"total {cell['aggregate_tps_decode']} tok/s  TTFT {cell['ttft_ms']} ms  "
                  f"({cell['tokens_per_round']} tokens, {cell['token_count_source']})", flush=True)
    result["gpu_after"] = gpu_state()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
