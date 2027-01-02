"""Two-stage output layer: a coarse pass over every row at 1-3 bits per weight, then the exact rows of the best
candidates only.

The output layer is the largest matrix read in full at every step (27 % of the bytes of a step at 4.5 bits). Here
stage 1 computes coarse logits for all V rows from a low-rate copy of the matrix; stage 2 recomputes the k best rows
(by coarse logit) from the full-precision rows, which are read sparsely (k rows of H bytes). The final logits are
exact for the k candidates and coarse for the rest. Nothing is guaranteed (tools/head_analysis.py showed rigorous
bounds keep every row); this measures how often and how much the result differs from the full exact head.

Coarse copies (after a Hadamard rotation of the columns with random signs, one scale per row):
  sign1   1 bit: sign, scale = mean |w|                    lm<n>   n Lloyd-Max levels (lm3 = 1.58 bits, lm4 = 2, lm8 = 3)
Reported per coarse copy over the test states (head inputs of prompts not used for anything else):
  rank    position of the exact best token in the coarse order (0 = coarse pass alone already picks it)
  per k   share of states where the two-stage arg max is the exact one, KL(exact || two-stage) in nats, and the exact
          probability mass that lies outside the k candidates
  MB      bytes read per step: coarse copy + k rows of H bytes (8-bit rows), against the 4.5-bit head of today

  python tools/stream_head2.py <model.safetensors> <states-test.bin> [states] [variants]
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
import fmt_quality as fq  # noqa: E402
from qwen35_ref import Checkpoint, bf16  # noqa: E402

KS = (16, 64, 256, 1024, 4096)
TAUS = (6.0, 9.0, 12.0)


def head_inputs(path, wn, h):
    d = np.fromfile(path, dtype=np.float32).reshape(-1, 2, h)
    v = bf16(d[:, 0].astype(np.float64) + d[:, 1]).astype(np.float64)
    inv = 1.0 / np.sqrt((v * v).mean(axis=1, keepdims=True) + 1e-6)
    return bf16(wn * (v * inv)).astype(np.float32)


def lloyd(z, n, iters=40):
    sub = np.sort(z.reshape(-1)[:: max(1, z.size // 400000)].astype(np.float64))
    lv = np.quantile(sub, (np.arange(n) + 0.5) / n)
    for _ in range(iters):
        idx = np.searchsorted((lv[1:] + lv[:-1]) / 2, sub)
        lv = np.array([sub[idx == i].mean() if (idx == i).any() else lv[i] for i in range(n)])
    return lv.astype(np.float32)


def coarse(wt, variant):
    """Rotated matrix -> its low-rate reconstruction (rotated), bits per weight."""
    if variant == "sign1":
        return np.sign(wt) * np.abs(wt).mean(axis=1, keepdims=True), 1.0
    n = int(variant[2:])
    s = fq.row_scale(wt)
    s = np.where(s == 0, np.float32(1e-6), s)
    out = np.empty_like(wt)
    lv = lloyd(wt[::64] / s[::64], n)
    for r0 in range(0, len(wt), 8192):
        out[r0:r0 + 8192] = fq.nearest(wt[r0:r0 + 8192] / s[r0:r0 + 8192], lv) * s[r0:r0 + 8192]
    return out, float(np.log2(n))


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def main():
    ck = Checkpoint(sys.argv[1])
    w = ck.linear("embed_tokens").astype(np.float32)
    v, h = w.shape
    x = head_inputs(sys.argv[2], ck.raw("norm.weight").astype(np.float64), h)
    if len(sys.argv) > 3:
        x = x[:: max(1, len(x) // int(sys.argv[3]))]
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 else ["sign1", "lm3", "lm4", "lm8"]
    now = v * h * 4.5 / 8 / 1e6
    print(f"head [{v} x {h}], {len(x)} test states; head of today: {now:.1f} MB per step")
    rot = fq.Rotation(v, h, 99, rot_out=False)
    wt = rot.fwd(w)
    xt = fq.fwht(x * rot.si[None, :], rot.bi, 1)                               # orthonormal: W x = W~ x~
    exact = []
    for a in range(0, len(x), 100):
        exact.append(x[a:a + 100] @ w.T)
    chk = float(np.abs(xt[:4] @ wt.T - exact[0][:4]).max())
    print(f"rotation check: largest logit difference {chk:.4f}")
    del w
    for variant in variants:
        t0 = time.time()
        wc, bits = coarse(wt, variant)
        err = fq.rel(wc[::16], wt[::16])
        rank = []
        stat = {k: [[], [], []] for k in KS}                                   # same arg max, KL, mass outside
        adapt = {}
        for ci, a in enumerate(range(0, len(x), 100)):
            le = exact[ci]
            lc = xt[a:a + 100] @ wc.T
            n = len(le)
            top = le.argmax(axis=1)
            rank += list((lc > lc[np.arange(n), top][:, None]).sum(axis=1))
            lpe = log_softmax(le)
            pe = np.exp(lpe)
            part = np.argpartition(lc, -KS[-1], axis=1)[:, -KS[-1]:]
            order = np.argsort(np.take_along_axis(lc, part, axis=1), axis=1)[:, ::-1]
            cand = np.take_along_axis(part, order, axis=1)                     # best first
            for k in KS:
                idx = cand[:, :k]
                hy = lc.copy()
                np.put_along_axis(hy, idx, np.take_along_axis(le, idx, axis=1), axis=1)
                stat[k][0] += list(hy.argmax(axis=1) == top)
                stat[k][1] += list((pe * (lpe - log_softmax(hy))).sum(axis=1))
                stat[k][2] += list(1.0 - np.take_along_axis(pe, idx, axis=1).sum(axis=1))
            for tau in TAUS:                                                   # adaptive: every row within tau of the coarse best
                mask = lc >= lc.max(axis=1, keepdims=True) - tau
                hy = np.where(mask, le, lc)
                ad = adapt.setdefault(tau, [[], [], []])
                ad[0] += list(hy.argmax(axis=1) == top)
                ad[1] += list((pe * (lpe - log_softmax(hy))).sum(axis=1))
                ad[2] += list(mask.sum(axis=1))
        rank = np.array(rank)
        cmb = v * h * bits / 8 / 1e6
        print(f"\n{variant}: {bits:.2f} bits, weight error {100 * err:.2f} %, coarse copy {cmb:.1f} MB   ({time.time() - t0:.0f} s)")
        print(f"  rank of the exact best token in the coarse order: 0 in {100 * (rank == 0).mean():.2f} %, "
              f"median {int(np.median(rank))}, 99th pct {int(np.percentile(rank, 99))}, max {rank.max()}")
        for k in KS:
            same, kl, out = (np.array(s, np.float64) for s in stat[k])
            mb = cmb + k * h / 1e6
            print(f"  k {k:5d}: arg max exact {100 * same.mean():7.3f} %  KL mean {kl.mean():.6f}  p99 {np.percentile(kl, 99):.5f}  "
                  f"max {kl.max():.4f}  mass outside mean {out.mean():.5f} max {out.max():.4f}   {mb:6.1f} MB = {100 * mb / now:.0f} % of today",
                  flush=True)
        for tau in TAUS:
            same, kl, cnt = (np.array(s, np.float64) for s in adapt[tau])
            mb = cmb + cnt.mean() * h / 1e6
            print(f"  within {tau:4.1f} of the coarse best: rows mean {cnt.mean():7.0f} median {int(np.median(cnt)):6d} max {int(cnt.max()):6d}  "
                  f"arg max exact {100 * same.mean():7.3f} %  KL mean {kl.mean():.6f}  p99 {np.percentile(kl, 99):.5f}  max {kl.max():.4f}   "
                  f"{mb:6.1f} MB = {100 * mb / now:.0f} % of today", flush=True)
        del wc


if __name__ == "__main__":
    main()
