"""Puts two dumps of a Mistral 5 Nano forward pass side by side: the reference's (tools/m5_ref.py --dump) and the
engine's (engine/m5.cu --dump). Runs nothing itself.

    python -I tools/compare_m5.py <reference dump dir> <engine dump dir> [--tol 1e-5] [--quiet]

Every tensor of the reference dump, in the order the forward pass makes them (the greedy steps gen000/, gen001/, ...
after the prompt's), one line each:

  shape     of the reference's tensor
  max abs   largest |engine - reference|
  rel       max abs / largest |reference|: the figure the threshold is put on
  differ    how many values are not the same float32
  bf16      when both tensors lie on the BF16 grid (every tensor the model holds in BF16 does, unless --no-bf16):
            the largest distance in BF16 steps. 0 = the same codes, 1 = a value fell on the other side of a rounding
  fp8 codes for the inputs of FP8 linears (sub*_attn_in, sub*_ffn_in, sub*_moe_in): how many E4M3 codes or block
            scales differ after the MXFP8 activation quantisation the linear applies (tools/m5_ref.py mxfp8_dynamic).
            0 = the quantised linear sees exactly the same input, whatever the float distance before it

What to expect. With --no-bf16 --no-act-quant --no-kv-quant on both sides nothing is rounded to a grid and the two
differ by float32 rounding of sums and functions only: rel around 1e-6, and --tol 1e-5 is the test. With the
rounding on, a value either lands on the same code (distance 0) or on the neighbouring one (rel up to 2^-8 for that
value), so the line to read is "differ" and "bf16"; use a --tol that fits (0 to demand identical values).

Integer tensors (the routed experts' ids) must be equal; when they are not, the line says whether the same experts
were chosen in another order. -inf (positions a token cannot see) must be in the same places.

The last line names the first tensor over the threshold. Exit code 1 if any is, or if a tensor is missing or has
another shape.
"""
import argparse
import os
import re
import sys

import numpy as np

PART_ORDER = ["in", "indexer_logits", "moe_router_logits", "moe_topk_ids", "moe_topk_weights", "moe_routed", "moe_shared", "out", "streams"]
SUB = re.compile(r"^sub(\d+)_(gdp|attn|ffn|moe|indexer)_(.+)$")


def forward_key(name):
    """Sorts tensor names into the order of the forward pass."""
    if name == "emb":
        return (-1, 0, name)
    if name == "final_normed":
        return (10 ** 6, 0, name)
    if name == "logits":
        return (10 ** 6, 1, name)
    m = SUB.match(name)
    if not m:
        return (10 ** 6, 2, name)
    kind, rest = m.group(2), m.group(3)
    part = "indexer_logits" if kind == "indexer" else ("moe_" + rest if kind == "moe" and rest not in ("in", "out", "streams") else rest)
    return (int(m.group(1)), PART_ORDER.index(part) if part in PART_ORDER else len(PART_ORDER), name)


def e4m3_round(x):
    """Nearest E4M3 value, ties to even, saturating at +-448 (the reference's function in numpy)."""
    x = np.clip(x, -448.0, 448.0).astype(np.float32)
    _, e = np.frexp(np.abs(x))
    step = np.ldexp(np.float32(1.0), np.maximum(e - 4, -9)).astype(np.float32)
    return (np.round(x / step) * step).astype(np.float32)


def mxfp8_codes(x):
    """The MXFP8 activation quantisation of rows of x: (E4M3 values [.., blocks, 32], scale exponents [.., blocks])."""
    b = np.ascontiguousarray(x, np.float32).reshape(-1, x.shape[-1] // 32, 32)
    amax = np.abs(b).max(-1, keepdims=True)
    m, e = np.frexp((amax * np.float32(1.0 / 448.0)).astype(np.float32))
    ex = np.clip(np.where(m > 0.5, e, e - 1), -127, 127)
    scale = np.ldexp(np.float32(1.0), ex).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(amax > 0, e4m3_round(b / scale), np.float32(0))
    return q, np.where(amax > 0, ex, -200)[..., 0]


def bf16_steps(a, b):
    """Largest distance in BF16 steps between two float32 arrays that both lie on the BF16 grid, or None."""
    ua, ub = a.view(np.uint32), b.view(np.uint32)
    if ((ua | ub) & np.uint32(0xFFFF)).any():
        return None
    def ordinal(u):                                          # sign-magnitude -> a number line
        h = (u >> np.uint32(16)).astype(np.int64)
        return np.where(h & 0x8000, -(h & 0x7FFF), h)
    d = np.abs(ordinal(ua) - ordinal(ub))
    return int(d.max()) if d.size else 0


def compare(name, ref, eng, tol):
    """One line of the table and whether the tensor is over the threshold."""
    shape = "x".join(str(s) for s in ref.shape)
    if ref.shape != eng.shape:
        return "%-32s %-12s SHAPE: the engine has %s" % (name, shape, "x".join(str(s) for s in eng.shape)), True
    if ref.dtype.kind in "iu" or eng.dtype.kind in "iu":
        r, e = ref.astype(np.int64), eng.astype(np.int64)
        n = int((r != e).sum())
        if n == 0:
            return "%-32s %-12s integers equal" % (name, shape), False
        same_sets = bool((np.sort(r.reshape(r.shape[0], -1), -1) == np.sort(e.reshape(e.shape[0], -1), -1)).all())
        return "%-32s %-12s INTEGERS DIFFER in %d places (%s)" % (name, shape, n, "the same sets per row, another order" if same_sets else "other choices"), True
    r, e = np.ascontiguousarray(ref, np.float32), np.ascontiguousarray(eng, np.float32)
    fin = np.isfinite(r) & np.isfinite(e)
    bad_inf = int(((~fin) & ~((r == e) & ~np.isnan(r))).sum())   # a non-finite value that is not the same on both sides
    with np.errstate(invalid="ignore"):                      # inf - inf where both are -inf: masked out below
        d = np.abs(np.where(fin, r.astype(np.float64) - e.astype(np.float64), 0.0))
    amax = float(d.max()) if d.size else 0.0
    scale = float(np.abs(np.where(fin, r, 0)).max()) if d.size else 0.0
    rel = amax / scale if scale > 0 else (0.0 if amax == 0 else float("inf"))
    differ = int((fin & (r != e)).sum()) + bad_inf
    line = "%-32s %-12s %10.3e %10.3e %9d" % (name, shape, amax, rel, differ)
    steps = bf16_steps(np.where(fin, r, np.float32(0)), np.where(fin, e, np.float32(0)))
    line += "  %5s" % ("-" if steps is None else str(steps))
    if re.search(r"_(attn|ffn|moe)_in$", name) and ref.shape[-1] % 32 == 0:
        (qr, sr), (qe, se) = mxfp8_codes(r), mxfp8_codes(e)
        line += "  %d" % int(((qr != qe) | (sr != se)[..., None]).sum())
    over = rel > tol or bad_inf > 0
    if bad_inf:
        line += "  NON-FINITE VALUES DIFFER in %d places" % bad_inf
    return line + ("   <-- over" if over else ""), over


def dirs_of(root):
    """The prompt's directory and then the greedy steps', as (label, path)."""
    out = [("", root)]
    for d in sorted(os.listdir(root)):
        if re.match(r"^gen\d+$", d) and os.path.isdir(os.path.join(root, d)):
            out.append((d + "/", os.path.join(root, d)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ref", help="the reference's dump directory")
    ap.add_argument("eng", help="the engine's dump directory")
    ap.add_argument("--tol", type=float, default=1e-5, help="threshold on rel (default 1e-5)")
    ap.add_argument("--quiet", action="store_true", help="print only the tensors over the threshold and the summary")
    a = ap.parse_args()
    first, n_over, n_all, missing, extra = None, 0, 0, [], []
    print("%-32s %-12s %10s %10s %9s  %5s  %s" % ("tensor", "shape", "max abs", "rel", "differ", "bf16", "fp8 codes"))
    for label, rdir in dirs_of(a.ref):
        edir = os.path.join(a.eng, label.rstrip("/")) if label else a.eng
        names = sorted((f[:-4] for f in os.listdir(rdir) if f.endswith(".npy")), key=forward_key)
        have = set(f[:-4] for f in os.listdir(edir) if f.endswith(".npy")) if os.path.isdir(edir) else set()
        extra += [label + n for n in sorted(have - set(names))]
        for n in names:
            n_all += 1
            if n not in have:
                missing.append(label + n)
                if first is None:
                    first = label + n
                continue
            line, over = compare(label + n, np.load(os.path.join(rdir, n + ".npy")), np.load(os.path.join(edir, n + ".npy")), a.tol)
            if over:
                n_over += 1
                if first is None:
                    first = label + n
            if over or not a.quiet:
                print(line)
    if missing:
        print("missing in the engine's dump: %d tensors, e.g. %s" % (len(missing), ", ".join(missing[:5])))
    if extra:
        print("only in the engine's dump: %d tensors, e.g. %s" % (len(extra), ", ".join(extra[:5])))
    if first is None:
        print("%d tensors, all within rel %g" % (n_all, a.tol))
        return 0
    print("%d of %d tensors over rel %g or missing; the first is %s" % (n_over + len(missing), n_all, a.tol, first))
    return 1


if __name__ == "__main__":
    sys.exit(main())
