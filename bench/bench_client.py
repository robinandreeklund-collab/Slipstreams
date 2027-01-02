#!/usr/bin/env python3
"""Concurrent throughput / TTFT benchmark against an OpenAI-compatible /v1/completions server.

For each concurrency level N: send N requests at once (a different short prompt per
request), greedy decoding, exactly MAX_TOKENS new tokens (EOS ignored), streaming.
Measures
  - total generated tokens per second = sum(completion tokens) / wall time of the batch
  - time to first token per request (request sent -> first non-empty text chunk)
Each level is run RUNS times after one untimed warmup; the median run is reported.
Writes one JSON file per concurrency level.
"""
import argparse
import asyncio
import json
import statistics
import subprocess
import time

import httpx

SUBJECTS = [
    "France", "Germany", "Japan", "Brazil", "Canada", "Egypt", "India", "Italy",
    "Spain", "Sweden", "Norway", "Finland", "Poland", "Greece", "Turkey", "Mexico",
    "Peru", "Chile", "Argentina", "Kenya", "Nigeria", "Morocco", "Thailand", "Vietnam",
    "Australia", "Portugal", "Ireland", "Austria", "Hungary", "Denmark", "Iceland", "Cuba",
]
TEMPLATES = [
    "The capital of {} is",
    "The most famous dish from {} is",
]
# 64 distinct prompts
PROMPTS = [t.format(s) for t in TEMPLATES for s in SUBJECTS]


def gpu_state():
    """Return (utilization %, memory used MiB) of GPU 0, or (None, None) if nvidia-smi fails."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=20)
        util, mem = out.strip().splitlines()[0].split(",")
        return int(util), int(mem)
    except Exception:
        return None, None


async def wait_gpu_idle(threshold=10, retries=5, wait_s=60):
    """Before a timed run: GPU should be idle (another process runs short timings now and then)."""
    util, mem = gpu_state()
    for _ in range(retries):
        if util is None or util <= threshold:
            break
        print(f"[bench] GPU utilization {util}% before run, waiting {wait_s}s", flush=True)
        await asyncio.sleep(wait_s)
        util, mem = gpu_state()
    return util, mem


async def one_request(client, url, model, prompt, max_tokens, extra):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body.update(extra)
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    usage_tokens = None
    text_parts = []
    async with client.stream("POST", url, json=body) as resp:
        if resp.status_code != 200:
            detail = (await resp.aread()).decode("utf-8", "replace")[:500]
            raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage_tokens = obj["usage"].get("completion_tokens", usage_tokens)
            for ch in obj.get("choices") or []:
                txt = ch.get("text") or ""
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    text_parts.append(txt)
    t1 = time.perf_counter()
    return {
        "prompt": prompt,
        "ttft_s": ttft,
        "latency_s": t1 - t0,
        "completion_tokens": usage_tokens,
        "stream_chunks": chunks,
        "text_head": "".join(text_parts)[:80],
    }


async def run_batch(client, url, model, n, max_tokens, extra):
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n)]
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[one_request(client, url, model, p, max_tokens, extra) for p in prompts]
    )
    wall = time.perf_counter() - t0
    # Prefer server-reported usage; fall back to chunk count (one chunk ~ one token).
    tokens = [r["completion_tokens"] if r["completion_tokens"] is not None else r["stream_chunks"]
              for r in results]
    ttfts = [r["ttft_s"] for r in results if r["ttft_s"] is not None]
    return {
        "wall_s": wall,
        "total_completion_tokens": sum(tokens),
        "tokens_per_s": sum(tokens) / wall,
        "ttft_median_s": statistics.median(ttfts) if ttfts else None,
        "ttft_mean_s": statistics.fmean(ttfts) if ttfts else None,
        "ttft_max_s": max(ttfts) if ttfts else None,
        "min_tokens_per_request": min(tokens),
        "max_tokens_per_request": max(tokens),
        "token_count_source": "usage" if all(r["completion_tokens"] is not None for r in results)
                              else "stream_chunks",
        "sample_output": results[0]["text_head"],
    }


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8211/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--concurrency", default="1,8,32,64")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="engine")
    ap.add_argument("--meta", default="{}", help="JSON string stored verbatim in the result files")
    ap.add_argument("--extra-body", default='{"ignore_eos": true}',
                    help="JSON merged into every request (engine specific sampling fields)")
    args = ap.parse_args()

    url = args.base_url.rstrip("/") + "/completions"
    extra = json.loads(args.extra_body)
    meta = json.loads(args.meta)
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=256)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0), limits=limits) as client:
        for n in [int(x) for x in args.concurrency.split(",")]:
            await run_batch(client, url, args.model, n, args.max_tokens, extra)  # warmup
            runs = []
            for _ in range(args.runs):
                await asyncio.sleep(1.0)  # let utilization settle after the previous batch
                util, mem = await wait_gpu_idle()
                r = await run_batch(client, url, args.model, n, args.max_tokens, extra)
                r["gpu_util_before_pct"] = util
                r["gpu_mem_used_before_mib"] = mem
                runs.append(r)
            out = {
                "engine": args.tag,
                "meta": meta,
                "concurrency": n,
                "max_new_tokens": args.max_tokens,
                "decoding": "greedy (temperature=0), EOS ignored",
                "runs": runs,
                "median_tokens_per_s": statistics.median(r["tokens_per_s"] for r in runs),
                "median_ttft_s": statistics.median(r["ttft_median_s"] for r in runs
                                                   if r["ttft_median_s"] is not None),
                "median_wall_s": statistics.median(r["wall_s"] for r in runs),
            }
            path = f"{args.out_dir}/{args.tag}_c{n}.json"
            with open(path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"[bench] gpu util before runs: {[r['gpu_util_before_pct'] for r in runs]} %, "
                  f"vram used: {runs[-1]['gpu_mem_used_before_mib']} MiB", flush=True)
            print(f"[bench] c={n}: {out['median_tokens_per_s']:.1f} tok/s, "
                  f"TTFT {out['median_ttft_s'] * 1000:.0f} ms "
                  f"(tokens/request {runs[0]['min_tokens_per_request']}-"
                  f"{runs[0]['max_tokens_per_request']}) -> {path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
