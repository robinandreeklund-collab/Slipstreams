"""How unevenly Mistral 5 Nano uses its routed experts, from a run's dump:
python -I tools/m5_experts.py <dump with sub*_moe_topk_ids.npy> [name:from:to,...]

The card holds about 45 % of the routed experts beside everything else; an expert that is chosen and not there has to
come from host memory (3,342,336 bytes each). This counts, for a share of experts kept on the card, how many of a
token's choices (10 a layer) are not there: with the kept set chosen by use in the same text (the answer is in the
question), chosen on the first half and tried on the second, chosen on every other kind of text, and with the most
recently used kept. Optional ranges of positions name the kinds of text.
"""
import glob
import sys
import numpy as np

EXPERT_BYTES = 3342336
GB_S = 20.0            # assumed: page-locked host memory to the card, bytes a second / 1e9
OTHER_MS = (5.0, 8.0)  # estimated: everything but bringing experts, after a rebuild


def misses(a, kept):
    """Per token, how many of its choices are not in `kept` (a: tokens x 10)."""
    return (~np.isin(a, kept)).sum(axis=1)


def most_used(a, k):
    return np.argsort(-np.bincount(a.ravel(), minlength=512), kind="stable")[:k]


def recent(a, cap):
    """Per token, the choices not among the `cap` most recently used."""
    last, out = {}, np.zeros(a.shape[0], dtype=np.int64)
    for t in range(a.shape[0]):
        for x in a[t]:
            x = int(x)
            out[t] += x not in last
            last[x] = t
        if len(last) > cap:
            for key in sorted(last, key=last.get)[:len(last) - cap]:
                del last[key]
    return out


def line(name, m, n_layers):
    per = 10 * n_layers
    mean, p90 = m.mean(), np.percentile(m, 90)
    ms = lambda x: x * EXPERT_BYTES / (GB_S * 1e9) * 1e3
    print("  %-34s %6.1f of %d a token (%4.1f %%), p90 %5.1f; %5.2f ms, p90 %5.2f ms; with the rest %3.0f to %3.0f tokens/s"
          % (name, mean, per, 100 * mean / per, p90, ms(mean), ms(p90), 1e3 / (OTHER_MS[1] + ms(mean)), 1e3 / (OTHER_MS[0] + ms(mean))))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    layers = [np.load(f) for f in sorted(glob.glob(sys.argv[1] + "/sub*_moe_topk_ids.npy"))]
    T, L = layers[0].shape[0], len(layers)
    kinds = [(n, int(a), int(b)) for n, a, b in (s.split(":") for s in sys.argv[2].split(","))] if len(sys.argv) > 2 else []
    print("%d layers, %d tokens, %d choices a token" % (L, T, 10 * L))
    print("share of the choices that the most used experts take, by layer (smallest, median, largest):")
    for share in (0.20, 0.30, 0.45, 0.60):
        k = int(512 * share)
        cov = [np.isin(a, most_used(a, k)).mean() for a in layers]
        print("  the %3d most used of 512 (%2.0f %%): %5.1f %%  %5.1f %%  %5.1f %%" % (k, 100 * share, 100 * min(cov), 100 * np.median(cov), 100 * max(cov)))
    never = [int((np.bincount(a.ravel(), minlength=512) == 0).sum()) for a in layers]
    print("  experts never chosen in this text, by layer: %d to %d of 512" % (min(never), max(never)))
    half = T // 2
    for share in (0.30, 0.45, 0.60):
        k = int(512 * share)
        print("kept on the card: %d of 512 a layer (%.0f %%)" % (k, 100 * share))
        line("chosen on this same text", sum(misses(a, most_used(a, k)) for a in layers), L)
        line("chosen on the first half, tried on the second", sum(misses(a[half:], most_used(a[:half], k)) for a in layers), L)
        line("most recently used, second half", sum(recent(a, k)[half:] for a in layers), L)
        for n, s, e in kinds:
            rest = lambda a: np.concatenate([a[:s], a[e:]])
            line(n + ": chosen on the other kinds", sum(misses(a[s:e], most_used(rest(a), k)) for a in layers), L)
        if kinds:
            r = sum(recent(a, k) for a in layers)
            for n, s, e in kinds:
                line(n + ": most recently used", r[s:e], L)
    print("assumed %.0f GB/s from page-locked memory to the card, %d bytes an expert, %g to %g ms a token for the rest (an estimate)" % (GB_S, EXPERT_BYTES, *OTHER_MS))


if __name__ == "__main__":
    main()
