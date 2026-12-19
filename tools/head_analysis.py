"""Feasibility of an exact two-stage LM head.

Stage 1 computes coarse logits from the first r coordinates of a rotated basis; stage 2 rescores, exactly, every
row whose coarse logit could still win. A row n can be dropped only if
    coarse_n + bound_n < max_m (coarse_m - bound_m),
where bound_n >= |w_n,rest . x_rest| is rigorous (Cauchy-Schwarz over one or several bands of the remaining
coordinates). The rotation is the PCA basis of head inputs from the training prompts; the test prompts are
different. Reports how many rows survive stage 1.

  python tools/head_analysis.py <model.safetensors> <states-train.bin> <states-test.bin>
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from qwen35_ref import Checkpoint, bf16  # noqa: E402

H = 2048
ck = Checkpoint(sys.argv[1])
W = ck.linear("embed_tokens").astype(np.float32)          # [V, H], dequantized, not rounded (as the engine)
wn = ck.raw("norm.weight").astype(np.float64)


def head_inputs(path):
    d = np.fromfile(path, dtype=np.float32).reshape(-1, 2, H)
    v = bf16(d[:, 0].astype(np.float64) + d[:, 1]).astype(np.float64)
    inv = 1.0 / np.sqrt((v * v).mean(axis=1, keepdims=True) + 1e-6)
    return bf16(wn * (v * inv)).astype(np.float32)


xtr, xte = head_inputs(sys.argv[2]), head_inputs(sys.argv[3])
print(f"train {xtr.shape[0]} states, test {xte.shape[0]} states, |x| mean {np.linalg.norm(xte, axis=1).mean():.1f}")

# PCA basis without centering (the bound needs a plain rotation).
t0 = time.time()
ev, Q = np.linalg.eigh((xtr.astype(np.float64).T @ xtr.astype(np.float64)) / len(xtr))
Q = Q[:, ::-1].astype(np.float32)                         # columns sorted by decreasing energy
xr = xte @ Q
energy = np.cumsum(xr.astype(np.float64) ** 2, axis=1) / (xr.astype(np.float64) ** 2).sum(axis=1, keepdims=True)
for r in (32, 64, 128, 256, 512, 1024):
    print(f"  energy of test inputs outside the top {r:4d} directions: mean {100 * (1 - energy[:, r - 1]).mean():5.2f} %, "
          f"worst {100 * (1 - energy[:, r - 1]).max():5.2f} %")
Wr = W @ Q                                                # [V, H] rotated head
print(f"rotation done in {time.time() - t0:.0f} s")

logits = xte[::8] @ W.T                                   # exact logits for a subset of test states
xs = xr[::8]
top = logits.max(axis=1)
gap = top - np.partition(logits, -2, axis=1)[:, -2]
print(f"exact logits: top mean {top.mean():.1f}, top-2 gap median {np.median(gap):.2f}, "
      f"99.9th percentile of all logits below top by {np.median(top - np.percentile(logits, 99.9, axis=1)):.1f}")

for r in (64, 128, 256, 512):
    coarse = xs[:, :r] @ Wr[:, :r].T
    for bands in (1, 4, 16):
        edges = np.linspace(r, H, bands + 1).astype(int)
        bound = np.zeros_like(coarse)
        for a, b in zip(edges[:-1], edges[1:]):
            bound += np.linalg.norm(xs[:, a:b], axis=1)[:, None] * np.linalg.norm(Wr[:, a:b], axis=1)[None, :]
        assert (np.abs(logits - coarse) <= bound * (1 + 1e-4) + 1e-3).all()
        thresh = (coarse - bound).max(axis=1, keepdims=True)
        cand = ((coarse + bound) >= thresh).sum(axis=1)
        print(f"  r {r:4d}, {bands:2d} bound band(s): candidates median {int(np.median(cand)):7d}, "
              f"90th pct {int(np.percentile(cand, 90)):7d}, max {cand.max():7d}  (of {W.shape[0]})")

