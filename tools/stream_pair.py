"""Paired comparison of packed variants on the positions of tools/q_eval.py.

The KL means of two variants are measured on the same positions, so the difference is far less noisy than
either mean. This prints, for each variant against a base variant, the mean difference in KL per position,
its standard error, and how many positions got better and worse.

Positions come from a few continuations, so they are not independent; the standard error is a lower bound.

  python tools/stream_pair.py <q_eval out dir> <base variant> <variant>...
"""
import os
import sys

import numpy as np


def kl_of(out_dir, lp, v):
    x = np.load(os.path.join(out_dir, f"logits-{v}.npy")).astype(np.float64)
    lq = x - x.max(axis=1, keepdims=True)
    lq -= np.log(np.exp(lq).sum(axis=1, keepdims=True))
    return (np.exp(lp) * (lp - lq)).sum(axis=1)


def main(out_dir, base, variants):
    ref = np.load(os.path.join(out_dir, "logits-float.npy")).astype(np.float64)
    lp = ref - ref.max(axis=1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
    kb = kl_of(out_dir, lp, base)
    n = len(kb)
    print(f"{n} positions; base {base}: KL mean {kb.mean():.4f} +- {kb.std(ddof=1) / np.sqrt(n):.4f}")
    print(f"{'variant':<8}{'KL mean':>10}{'difference':>12}{'std error':>11}{'in std err':>12}{'better':>8}{'worse':>7}")
    for v in variants:
        k = kl_of(out_dir, lp, v)
        d = k - kb
        se = d.std(ddof=1) / np.sqrt(n)
        print(f"{v:<8}{k.mean():>10.4f}{d.mean():>+12.4f}{se:>11.4f}{d.mean() / se:>+12.1f}{int((d < 0).sum()):>8}{int((d > 0).sum()):>7}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
