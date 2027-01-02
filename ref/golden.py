"""Golden traces: fetches greedy continuations from TensorFold (/v1/completions, raw prompt) and
compares them token by token with the numpy reference.

  python ref/golden.py fetch    --port 8090 --model qwen2b --out ref/golden.json
  python ref/golden.py compare  --model-dir <dir> --golden ref/golden.json
"""
import argparse
import http.client
import json
import os
import sys
import time

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Once upon a time, in a small village by the sea, there lived",
    "The three laws of thermodynamics state that",
    "import numpy as np\n\ndef softmax(x):\n",
    "Stockholm är huvudstad i Sverige och ligger",
]

# Wider set (--set wide): prose, code in several languages, structured text, dialogue, several natural languages.
PROMPTS_WIDE = PROMPTS + [
    "The history of the Roman Empire begins with",
    "In machine learning, a transformer is a neural network architecture that",
    "Dear Mr. Johnson,\n\nThank you for your letter of",
    "Q: What is the speed of light in a vacuum?\nA:",
    "The recipe calls for two cups of flour, one egg, and",
    "Breaking news: scientists announced today that",
    "# Installation\n\nTo install the package, run",
    "class LinkedList:\n    def __init__(self):\n",
    "function fetchData(url) {\n  return fetch(url)\n",
    "SELECT name, email FROM users WHERE",
    "#include <stdio.h>\n\nint main(void) {\n",
    "fn main() {\n    let numbers = vec![1, 2, 3];\n",
    "<!DOCTYPE html>\n<html>\n<head>\n<title>",
    '{"name": "Alice", "age": 30, "address": {',
    "1. Preheat the oven to 200 degrees.\n2.",
    "Der schnelle braune Fuchs springt über",
    "La capitale de la France est Paris, une ville",
    "Jag heter Anna och jag bor i en liten stad som",
    "El aprendizaje automático es una rama de",
    "User: Can you explain what a hash table is?\nAssistant:",
    "The patient presented with a persistent cough and",
    "Theorem. Every bounded monotone sequence of real numbers",
    "Chapter 1\n\nIt was a bright cold day in April, and",
    "Summary of quarterly results: revenue increased by",
]


def fetch(args):
    out = []
    for p in (PROMPTS_WIDE if args.set == "wide" else PROMPTS):
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=300)
        body = json.dumps({"model": args.model, "prompt": p, "max_tokens": args.max_tokens,
                           "temperature": 0, "stream": False})
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        d = json.loads(r.read())
        if r.status != 200:
            sys.exit(f"HTTP {r.status}: {d}")
        ch = d["choices"][0]
        out.append({"prompt": p, "text": ch["text"], "finish": ch.get("finish_reason"), "usage": d.get("usage")})
        print(repr(p[:40]), "->", repr(ch["text"][:70]), d.get("usage"))
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def compare(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tokenizers import Tokenizer
    from qwen35_ref import Model
    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    t0 = time.time()
    m = Model(args.model_dir)
    print(f"reference loaded in {time.time() - t0:.1f} s")
    gold = json.load(open(args.golden, encoding="utf-8"))
    total = same = 0
    report = []
    for g in gold:
        ids = tok.encode(g["prompt"], add_special_tokens=False).ids
        want = tok.encode(g["text"], add_special_tokens=False).ids
        n_prompt = (g.get("usage") or {}).get("prompt_tokens")
        t0 = time.time()
        got, margins = m.generate(ids, len(want))
        dt = time.time() - t0
        n = 0
        while n < min(len(got), len(want)) and got[n] == want[n]:
            n += 1
        total += len(want)
        same += n
        row = {"prompt": g["prompt"], "prompt_tokens_ref": len(ids), "prompt_tokens_tf": n_prompt,
               "tokens": len(want), "matching_prefix": n,
               "min_margin_in_prefix": round(min(margins[:max(n, 1)]), 4),
               "margin_at_divergence": round(margins[n], 4) if n < len(margins) else None,
               "ref_text": tok.decode(got), "tf_text": g["text"], "ref_ids": got, "tf_ids": want,
               "ref_margins": [round(float(v), 4) for v in margins]}
        report.append(row)
        print(f"{n:3d}/{len(want):3d} match  prompt tokens ref/tf {len(ids)}/{n_prompt}  "
              f"margin at divergence {row['margin_at_divergence']}  {dt / max(len(ids) + len(got), 1) * 1e3:.0f} ms/token  "
              f"{g['prompt'][:32]!r}", flush=True)
    print(f"TOTAL: {same}/{total} tokens match as a prefix")
    json.dump(report, open(args.report, "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fetch", "compare"])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--model", default="qwen2b")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--set", choices=["small", "wide"], default="small")
    ap.add_argument("--out", default="ref/golden.json")
    ap.add_argument("--golden", default="ref/golden.json")
    ap.add_argument("--model-dir")
    ap.add_argument("--report", default="ref/comparison.json")
    a = ap.parse_args()
    fetch(a) if a.mode == "fetch" else compare(a)
