"""How alike two runs of Mistral 5 Nano are over a forced text: python -I tools/measure_m5.py <dump a> <dump b> [--skip n]

Both dumps come from the same token ids with --all-logits (tools/m5_ref.py or engine/m5.exe), so position t of each
holds the logits after the same t + 1 tokens: one early difference cannot spoil what follows. With the model's rounding
on, two correct implementations do not give the same bits (MISTRAL5.md), so this is the measure for that case:

  top-1     share of positions where both choose the same token
  KLD       mean and median of KL(a || b) in nats, a being the reference
  margins   at every position where the choices differ: a's margin between its first and second choice, and how far
            down b's choice stands in a

Run it between the reference and itself with another order of summation (--threads 1 against 8) for the floor that the
rounding alone gives; the engine is to be read against that floor. --skip leaves out the first n positions.
"""
import sys
import numpy as np


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    skip = int(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 0
    if "--skip" in sys.argv:
        args = [a for a in args if a != sys.argv[sys.argv.index("--skip") + 1]] if len(args) > 2 else args
    if len(args) < 2:
        sys.exit(__doc__)
    a = np.load(args[0] + "/logits.npy", mmap_mode="r")
    b = np.load(args[1] + "/logits.npy", mmap_mode="r")
    if a.shape != b.shape or a.ndim != 2:
        sys.exit(f"shapes {a.shape} and {b.shape}: both runs need --all-logits over the same ids")
    same, kld, diffs = 0, [], []
    for t in range(skip, a.shape[0]):
        la, lb = log_softmax(np.asarray(a[t])), log_softmax(np.asarray(b[t]))
        kld.append(float((np.exp(la) * (la - lb)).sum()))
        ia, ib = int(la.argmax()), int(lb.argmax())
        if ia == ib:
            same += 1
            continue
        order = np.argsort(-np.asarray(a[t]))
        diffs.append((t, ia, ib, float(a[t][order[0]] - a[t][order[1]]), int(np.where(order == ib)[0][0]) + 1))
    n = a.shape[0] - skip
    print(f"{n} positions: top-1 equal at {same} ({100.0 * same / n:.2f} %), KLD mean {np.mean(kld):.5f} median {np.median(kld):.5f} max {np.max(kld):.4f}")
    for t, ia, ib, m, rank in diffs[:40]:
        print(f"  position {t}: {ia} against {ib}; the first run's margin {m:.3f}, the other's choice is its number {rank}")
    if len(diffs) > 40:
        print(f"  ... and {len(diffs) - 40} more")
    if diffs:
        ms = np.array([d[3] for d in diffs])
        print(f"  margins where they differ: median {np.median(ms):.3f}, largest {ms.max():.3f}")


if __name__ == "__main__":
    main()
