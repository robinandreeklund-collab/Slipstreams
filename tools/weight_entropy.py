"""How few bytes per step could an exact engine read? Offline analysis of the packed weights.

For every matrix class: bytes read per step, and the entropy of the 4-bit codes (per nibble, per byte = two
nibbles, and per nibble given the scale group), which bounds what any lossless recoding of the same model can save.
Usage: python tools/weight_entropy.py <packed dir>
"""
import sys
from collections import defaultdict

import numpy as np


def entropy(counts):
    p = counts[counts > 0].astype(np.float64)
    p /= p.sum()
    return float(-(p * np.log2(p)).sum())


def main():
    d = sys.argv[1]
    off = {}
    with open(f"{d}/manifest.txt") as f:
        for line in f:
            name, o, sz = line.split()
            off[name] = (int(o), int(sz))
    data = np.memmap(f"{d}/weights.bin", dtype=np.uint8, mode="r")
    cls = defaultdict(lambda: {"w": 0, "sb": 0, "nib": np.zeros(16, np.int64), "byte": np.zeros(256, np.int64), "n": 0, "cond": 0.0, "condw": 0})
    for name, (o, sz) in off.items():
        if not name.endswith(".W"):
            continue
        base = name[:-2]
        kind = base.split(".")[-1] if "." in base else base
        c = cls[kind]
        c["n"] += 1
        c["w"] += sz
        c["sb"] += off[base + ".S"][1] + off[base + ".B"][1]
        raw = np.asarray(data[o:o + sz])
        c["byte"] += np.bincount(raw, minlength=256)
        lo, hi = raw & 15, raw >> 4
        c["nib"] += np.bincount(lo, minlength=16) + np.bincount(hi, minlength=16)
        # Entropy given the group (64 weights of one row share a scale): sample of rows, exact per-group histograms.
        # W is [K/8][N] uint32; group g of row n = words g*8 .. g*8+7 of column n.
        words = raw.view(np.uint32)
        kw = off[base + ".S"][1] // 2  # K/64 * N entries
        # N from S size is not known alone; derive from the known shapes via the word count: words = K/8 * N, S = K/64 * N
        # => words / S entries = 8, so take N from a table of K.
        for K in (2048, 6144):
            if (sz // 4) % (K // 8) == 0 and kw % (K // 64) == 0 and (sz // 4) // (K // 8) == kw // (K // 64):
                N = (sz // 4) // (K // 8)
                break
        w2 = words.reshape(K // 8, N)
        rows = np.linspace(0, N - 1, 256).astype(np.int64)
        sub = w2[:, rows].reshape(K // 64, 8, len(rows))       # [group][word][row]
        nibs = np.stack([(sub >> (4 * i)) & 15 for i in range(8)], axis=1).reshape(K // 64, 64, len(rows))
        h = 0.0
        for r in range(len(rows)):
            g = nibs[:, :, r]
            cnt = np.zeros((g.shape[0], 16), np.int64)
            for v in range(16):
                cnt[:, v] = (g == v).sum(axis=1)
            p = cnt / 64.0
            with np.errstate(divide="ignore", invalid="ignore"):
                h += float(-(np.where(p > 0, p * np.log2(p), 0)).sum(axis=1).mean())
        c["cond"] += h / len(rows) * sz
        c["condw"] += sz
    total = sum(c["w"] + c["sb"] for c in cls.values())
    print(f"{'matrix':<8} {'count':>5} {'codes MB':>9} {'scale+bias MB':>14} {'share':>6}  {'bits/nibble':>11} {'bits/byte/2':>11} {'given group':>11}")
    best = 0.0
    for kind, c in sorted(cls.items(), key=lambda kv: -kv[1]["w"]):
        hn, hb, hc = entropy(c["nib"]), entropy(c["byte"]) / 2, c["cond"] / c["condw"]
        print(f"{kind:<8} {c['n']:>5} {c['w'] / 1e6:>9.1f} {c['sb'] / 1e6:>14.1f} {(c['w'] + c['sb']) / total * 100:>5.1f}%  {hn:>11.3f} {hb:>11.3f} {hc:>11.3f}")
        best += c["w"] * hn / 4 + c["sb"]
    print(f"total read per step: {total / 1e6:.1f} MB; with ideal order-0 entropy coding of the codes: {best / 1e6:.1f} MB ({best / total * 100:.1f} %)")
    print("'given group' is the empirical entropy inside one 64-weight group (64 samples, so it is biased low); it shows")
    print("how much a per-group code table could gain at most, before paying for the table itself.")


if __name__ == "__main__":
    main()
