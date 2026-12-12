"""Feasibility of a speculative LM head: compute exact logits for a "hot" subset of the vocabulary first, continue
with its argmax, and let the full head verify in the background. Measures how often the true argmax of unseen
prompts lies inside hot sets of different sizes, chosen from training-prompt statistics only.

  python tools/hot_vocab_analysis.py <model.safetensors> <states-train.bin> <states-test.bin>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from qwen35_ref import Checkpoint, bf16  # noqa: E402

H = 2048
ck = Checkpoint(sys.argv[1])
W = ck.linear("embed_tokens").astype(np.float32)
wn = ck.raw("norm.weight").astype(np.float64)


def head_inputs(path):
    d = np.fromfile(path, dtype=np.float32).reshape(-1, 2, H)
    v = bf16(d[:, 0].astype(np.float64) + d[:, 1]).astype(np.float64)
    inv = 1.0 / np.sqrt((v * v).mean(axis=1, keepdims=True) + 1e-6)
    return bf16(wn * (v * inv)).astype(np.float32)


xtr, xte = head_inputs(sys.argv[2]), head_inputs(sys.argv[3])
ltr = xtr @ W.T                                            # [states, V]
lte = xte @ W.T
truth = lte.argmax(axis=1)
print(f"train {len(xtr)} states, test {len(xte)} states, distinct argmax tokens in test: {len(set(truth.tolist()))}")

scores = {
    "mean logit": ltr.mean(axis=0),
    "max logit": ltr.max(axis=0),
    "mean of top-decile logits": np.sort(ltr, axis=0)[-len(ltr) // 10:].mean(axis=0),
}
for name, sc in scores.items():
    order = np.argsort(-sc)
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    r = rank[truth]
    line = ", ".join(f"{n // 1000}k: {100 * (r < n).mean():6.2f} %" for n in (4000, 8000, 16000, 32000, 64000, 128000))
    print(f"hot set by {name:28s} -> test argmax inside: {line}")
