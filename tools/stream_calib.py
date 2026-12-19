"""Calibration-aware coding: round the weights so that the layer's OUTPUT is right, not the weights.

A matrix sees inputs x with second moment H = E[x x^T]; the output error of a rounding error E is tr(E H E^T), not
|E|^2. With H known, the error made on one block of columns can be compensated by shifting the not yet rounded
columns (error feedback; GPTQ / LDLQ in the literature). How much that buys depends on how many columns are rounded
jointly before feedback is possible, i.e. on the width of a decoding tile: that is a property of OUR container, so it
is measured here as a function of the block width.

  python tools/stream_calib.py collect <mlx model dir> <float model dir or -> <corpus.jsonl.gz> <out dir> [docs] [tokens]
      runs the numpy reference over calibration text (documents spread over the corpus, <tokens> tokens each) and
      writes H per input site: <out dir>/L<i>.<site>.npy (float32 [K, K], sum of x x^T) and count.txt
  python tools/stream_calib.py study <mlx model dir> <float model dir or -> <H dir> <bits> <matrix> [<matrix> ...]
      per matrix (e.g. 12.gate, 3.down, 0.qkv): output error (percent of tr(W H W^T)) of plain rounding and of
      rounding with feedback at block widths 1, 16, 128, 512, with a Lloyd-Max scalar quantizer of <bits> bits in
      the rotated basis (stand-in for the trellis code: the feedback is the same, only the rounding differs)
  python tools/stream_calib.py logits <mlx model dir> <float model dir> <H dir> <cache dir> <prompts> <tokens> <variant> ...
      teacher-forced logits against the FLOAT model over the golden continuations. Variants: mlx (today's file),
      lm<bits> (plain rounding of every layer matrix), lm<bits>f<block> (with feedback at that block width);
      the head and the embedding stay float in all lm variants, so only the layers differ.
"""
import copy
import glob
import gzip
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
import fmt_quality as fq  # noqa: E402
from qwen35_ref import HEAD_PRE, PRE, Model  # noqa: E402

FPRE = "model.language_model."
SITE = {"qkv": "attn_in", "z": "attn_in", "a": "attn_in", "b": "attn_in", "q": "attn_in", "k": "attn_in", "v": "attn_in",
        "out": "attn_out", "o": "attn_out", "gate": "mlp_in", "up": "mlp_in", "down": "mlp_out"}
MATS = ["gate", "up", "down", "qkv", "z", "out", "q", "k", "v", "o"]


class Float:
    """The float original (bf16 / fp32 safetensors) as a weight provider of the reference model."""

    def __init__(self, path):
        self.h, self.where = {}, {}
        for fn in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            f = open(fn, "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            for k in h:
                self.where[k] = (f, 8 + n)
            self.h.update(h)

    def __call__(self, name, pre):
        key = ("lm_head" if pre == HEAD_PRE else FPRE + name) + ".weight"
        if key not in self.h:
            return None
        e = self.h[key]
        f, base = self.where[key]
        a, b = e["data_offsets"]
        f.seek(base + a)
        buf = f.read(b - a)
        if e["dtype"] == "BF16":
            return (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(e["shape"])
        return np.frombuffer(buf, {"F32": np.float32, "F16": np.float16}[e["dtype"]]).reshape(e["shape"]).astype(np.float32)


def load(mlx_dir, float_dir):
    return Model(os.path.join(mlx_dir, "model.safetensors"), None if float_dir == "-" else Float(float_dir))


# ---------------------------------------------------------------- collect
def collect(mlx_dir, float_dir, corpus, out_dir, ndocs=48, ntok=160):
    from tokenizers import Tokenizer
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(mlx_dir, "tokenizer.json"))
    rows = [json.loads(l) for l in gzip.open(corpus, "rt", encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // ndocs)][:ndocs]
    m = load(mlx_dir, float_dir)
    site_of = {}
    for i, L in enumerate(m.layers):
        for key in MATS:
            if key in L:
                site_of[id(L[key])] = (f"L{i}.{SITE[key]}", key in ("qkv", "q", "out", "o", "gate", "down"))
    taps = {}

    def proj(W, x):
        s = site_of.get(id(W))
        if s and s[1]:
            taps.setdefault(s[0], []).append(np.asarray(x, np.float32).copy())
        return Model.proj(W, x)
    m.proj = proj
    H, count, t0, done = {}, 0, time.time(), 0
    prog = os.path.join(out_dir, "count.txt")
    if os.path.exists(prog):                                  # resume: count.txt = tokens, documents done
        count, done = (int(v) for v in open(prog).read().split())
        H = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(os.path.join(out_dir, "L*.npy"))}
    for di, r in enumerate(rows):
        if di < done:
            continue
        text = r["text"] if "text" in r else "\n\n".join(str(msg.get("content") or "") for msg in r["messages"])
        ids = tok.encode(text, add_special_tokens=False).ids[:ntok]
        st = m.new_state()
        for t in ids:
            m.step(st, t)
        for name, xs in taps.items():
            X = np.stack(xs)                                  # float32 sums: 7 significant digits are plenty for H
            if name in H:
                H[name] += X.T @ X
            else:
                H[name] = X.T @ X
        taps.clear()
        count += len(ids)
        print(f"document {di + 1} / {len(rows)} ({r.get('category')}): {count} tokens, {time.time() - t0:.0f} s", flush=True)
        if (di + 1) % 6 == 0 or di + 1 == len(rows):          # checkpoint
            for name, h in H.items():
                np.save(os.path.join(out_dir, name + ".npy"), h)
            open(prog, "w").write(f"{count} {di + 1}\n")


# ---------------------------------------------------------------- rounding with feedback
def lloyd_round(wt, s, lv):
    return fq.nearest(wt / s, lv) * s


def feedback_round(wt, s, lv, Ht, block, damp=0.01):
    """Round the rotated matrix wt [N, K] in blocks of `block` columns with error feedback under the rotated H."""
    k = wt.shape[1]
    Hd = Ht.astype(np.float64) + damp * np.mean(np.diag(Ht)) * np.eye(k)
    U = np.linalg.cholesky(np.linalg.inv(Hd)).T                         # inverse H = U^T U, U upper triangular
    w = wt.astype(np.float64).copy()
    out = np.empty_like(wt)
    for a in range(0, k, block):
        b = min(a + block, k)
        q = lloyd_round(w[:, a:b].astype(np.float32), s, lv)
        out[:, a:b] = q
        if b < k:
            e = np.linalg.solve(U[a:b, a:b].T, (w[:, a:b] - q).T).T     # error in units of the block's U
            w[:, b:] -= e @ U[a:b, b:]
    return out


def out_err(d, Ht, ref):
    d = d.astype(np.float64)
    return float(np.einsum("ij,jk,ik->", d, Ht, d) / ref)


def rotated(w, H, seed):
    rot = fq.Rotation(*w.shape, seed, rot_out=False)
    wt = rot.fwd(w)
    Ht = fq.fwht(fq.fwht(H * rot.si[None, :] * rot.si[:, None], rot.bi, 1), rot.bi, 0).astype(np.float64)
    s = fq.row_scale(wt)
    return rot, wt, Ht, np.where(s == 0, np.float32(1e-6), s)


def study(mlx_dir, float_dir, hdir, bits, names):
    m = load(mlx_dir, float_dir)
    n_tok = int(open(os.path.join(hdir, "count.txt")).read().split()[0])
    blocks = [1, 16, 128, 512]
    print(f"output error in percent of tr(W H W^T); Lloyd-Max {bits} bits in the rotated basis; H from {n_tok} tokens")
    print(f"{'matrix':<12}{'shape':>14}{'weight err':>12}{'plain':>9}" + "".join(f"{'fb ' + str(b):>9}" for b in blocks) + "   weight err with fb 16")
    for name in names:
        i, key = name.split(".")
        w = m.layers[int(i)][key]
        H = np.load(os.path.join(hdir, f"L{i}.{SITE[key]}.npy")).astype(np.float64) / n_tok
        rot, wt, Ht, s = rotated(w, H, 7)
        lv = fq.lloyd_levels(wt / s, bits)
        ref = float(np.einsum("ij,jk,ik->", wt.astype(np.float64), Ht, wt.astype(np.float64)))
        plain = lloyd_round(wt, s, lv)
        row = [fq.rel(plain, wt), out_err(plain - wt, Ht, ref)]
        w16 = None
        for b in blocks:
            r = feedback_round(wt, s, lv, Ht, b)
            row.append(out_err(r - wt, Ht, ref))
            if b == 16:
                w16 = fq.rel(r, wt)
        print(f"{name:<12}{str(w.shape):>14}" + "".join(f"{100 * v:>{12 if j == 0 else 9}.3f}" for j, v in enumerate(row)) + f"   {100 * w16:.3f}", flush=True)


# ---------------------------------------------------------------- logits against the float model
def variant_model(base, mlx_dir, hdir, variant):
    if variant == "mlx":
        return Model(os.path.join(mlx_dir, "model.safetensors"))
    bits, _, blk = variant[2:].partition("f")
    bits, blk = int(bits), int(blk) if blk else 0
    n_tok = int(open(os.path.join(hdir, "count.txt")).read().split()[0])
    m = copy.copy(base)
    m.layers = [dict(L) for L in base.layers]
    for i, L in enumerate(m.layers):
        Hs = {}
        for key in MATS:
            if key not in L:
                continue
            w = L[key]
            if SITE[key] not in Hs:
                Hs[SITE[key]] = np.load(os.path.join(hdir, f"L{i}.{SITE[key]}.npy")).astype(np.float64) / n_tok
            rot, wt, Ht, s = rotated(w, Hs[SITE[key]], 1000 * i + MATS.index(key))
            lv = fq.lloyd_levels(wt / s, bits)
            r = feedback_round(wt, s, lv, Ht, blk) if blk else lloyd_round(wt, s, lv)
            L[key] = rot.inv(np.ascontiguousarray(r, np.float32))
    return m


def logits(mlx_dir, float_dir, hdir, cache, nprompts, ntok, variants):
    import fmt_logits as fl
    from tokenizers import Tokenizer
    nprompts, ntok = int(nprompts), int(ntok)
    tok = Tokenizer.from_file(os.path.join(mlx_dir, "tokenizer.json"))
    gold = json.load(open(os.path.join(HERE, "..", "ref", "comparison-wide.json"), encoding="utf-8"))[:nprompts]
    seqs = [(tok.encode(g["prompt"], add_special_tokens=False).ids, g["ref_ids"][:ntok]) for g in gold]
    base = load(mlx_dir, float_dir)
    bfile = os.path.join(cache, f"float-logits-{nprompts}-{ntok}.npy")
    if os.path.exists(bfile):
        bl = np.load(bfile)
    else:
        bl = fl.trace(base, seqs)
        np.save(bfile, bl)
    lb = fl.log_softmax(bl)
    top = bl.argmax(axis=1)
    part = np.partition(bl, -2, axis=1)
    firm = (part[:, -1] - part[:, -2]) > 1.0
    print(f"{len(bl)} positions against the float model, {int(firm.sum())} with margin > 1.0", flush=True)
    for v in variants:
        t0 = time.time()
        m = variant_model(base, mlx_dir, hdir, v)
        t1 = time.time()
        vl = fl.trace(m, seqs)
        del m
        lv = fl.log_softmax(vl)
        kl = (np.exp(lb) * (lb - lv)).sum(axis=1)
        agree = vl.argmax(axis=1) == top
        print(f"RESULT {v:<10} top-1 {100 * agree.mean():6.2f} %  firm {100 * agree[firm].mean():6.2f} %  KL mean {kl.mean():.5f}  "
              f"median {np.median(kl):.5f}  p95 {np.quantile(kl, 0.95):.5f}   (build {t1 - t0:.0f} s, trace {time.time() - t1:.0f} s)", flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "collect":
        collect(a[2], a[3], a[4], a[5], *(int(v) for v in a[6:8]))
    elif a[1] == "study":
        study(a[2], a[3], a[4], int(a[5]), a[6:])
    else:
        logits(a[2], a[3], a[4], a[5], a[6], a[7], a[8:])
