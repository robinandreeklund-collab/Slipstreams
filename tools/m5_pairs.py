"""Every pair of several runs over the same forced text: share of equal first choices and KL divergence.

    python -I tools/m5_pairs.py [--save dir] [--against N] label=dir[,dir...] label=dir[,dir...] ...

A run is one dump directory with a logits.npy of (positions, vocabulary), or several (texts read one after another),
taken together. With --against N only the pairs of the first N runs with the later ones are printed, and for each
later run the mean over the first N: a build against a set of reference runs.
With --save every pair's numbers per position are kept as dir/<first>-<second>.npz (same: equal first choices, kld),
small files from which the table can be made again without the logits.
KLD is KL(first || second) of the softmax of the logits, in nats, per position."""
import itertools
import sys

import numpy as np


def logsoftmax(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return (x - np.log(np.exp(x).sum(axis=-1, keepdims=True))).astype(np.float32)


def load(dirs):
    return [np.stack([logsoftmax(np.asarray(r)) for r in np.load(d + "/logits.npy", mmap_mode="r")]) for d in dirs.split(",")]


def pair(a, b):
    same, kl = [], []
    for x, y in zip(a, b):
        x64 = x.astype(np.float64)
        same.append(x.argmax(1) == y.argmax(1))
        kl.append((np.exp(x64) * (x64 - y)).sum(1))
    return np.concatenate(same), np.concatenate(kl)


def main():
    args = sys.argv[1:]
    against, save = 0, None
    if args and args[0] == "--save":
        save, args = args[1], args[2:]
    if args and args[0] == "--against":
        against, args = int(args[1]), args[2:]
    if len(args) < 2:
        sys.exit(__doc__)
    runs = [(a.split("=", 1)[0], load(a.split("=", 1)[1])) for a in args]
    pairs = [(i, j) for i, j in itertools.combinations(range(len(runs)), 2) if not against or (i < against <= j)]
    mean = {}
    for i, j in pairs:
        s, k = pair(runs[i][1], runs[j][1])
        if save:
            import os
            os.makedirs(save, exist_ok=True)
            np.savez_compressed(os.path.join(save, "%s-%s.npz" % (runs[i][0], runs[j][0])), same=s, kld=k.astype(np.float32))
        print("%-10s %-10s %5d positions: top-1 equal at %5d (%.2f %%), KLD mean %.5f median %.5f max %.3f" % (runs[i][0], runs[j][0], len(s), s.sum(), 100 * s.mean(), k.mean(), np.median(k), k.max()))
        mean.setdefault(j, []).append((100 * s.mean(), k.mean()))
    if against:
        for j, v in mean.items():
            print("%-10s mean over %d: top-1 %.2f %% (%.2f to %.2f), KLD mean %.5f (%.5f to %.5f)" % (runs[j][0], len(v), np.mean([a for a, _ in v]), min(a for a, _ in v), max(a for a, _ in v),
                                                                                                   np.mean([b for _, b in v]), min(b for _, b in v), max(b for _, b in v)))


main()
