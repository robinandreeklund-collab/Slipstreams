"""Weight-format study, model level: what does a candidate format do to the logits and the greedy tokens?

The numpy reference (ref/qwen35_ref.py) is run teacher-forced along its own greedy continuations of the golden prompts
(ref/comparison-wide.json), once with the checkpoint's weights (base) and once per candidate with every quantized
matrix (layers, embedding and head; the two 16-row gate projections stay exact) replaced by its reconstruction.
Reported per candidate, against base, over all continuation positions:
  top-1    share of positions where the candidate's arg max is base's (= greedy token agreement, teacher-forced)
  firm     the same over the positions where base's top-2 margin is > 1.0 (flips that are not near-ties)
  KL       mean and 95th percentile of KL(base || candidate) in nats
  wmse     relative squared weight error of the candidate against base, all matrices pooled
Candidates: see tools/fmt_quality.py; here additionally
  noise4       base + uniform noise of +-scale/2 per weight: a second rounding of the size of today's 4-bit rounding
  L:<c>, H:<c> candidate c on the layers only / on the embedding and head only (wmse then counts those matrices only)
  act8-*       base weights, activations of every product as 8-bit integers (what integer tensor cores would need):
               rot = after a Hadamard rotation, one scale per vector (FITQ's A8 route); vec = no rotation, one scale
               per vector; g64 = no rotation, one scale per group of 64 inputs

  python tools/fmt_logits.py <model dir> <cache dir> <prompts> <tokens> <candidate> [<candidate> ...]
"""
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, HERE)
import fmt_quality as fq  # noqa: E402
from qwen35_ref import GROUP, Checkpoint, Model, bf16  # noqa: E402

MATS = ["gate", "up", "down", "qkv", "z", "out", "q", "k", "v", "o"]


def quantize(w, cand, seed, scales=None):
    """Reconstruction of one matrix under a candidate format."""
    if cand == "noise4":
        rng = np.random.default_rng(seed)
        return w + (rng.random(w.shape, dtype=np.float32) - 0.5) * np.repeat(scales, GROUP, axis=1)
    if cand.startswith("affine"):
        return fq.affine_groups(w, int(cand[6]), cand.endswith("c"))
    rot = fq.Rotation(*w.shape, seed, rot_out=not cand.endswith("-in"))
    cand = cand.removesuffix("-in")
    wt = rot.fwd(w)
    s = fq.row_scale(wt)
    s = np.where(s == 0, np.float32(1e-6), s)
    if cand.startswith("rot-u"):
        z = wt / s
        lv = fq.uniform_levels(z, int(cand[5]))
        d, n = lv[1] - lv[0], len(lv)
        r = ((np.clip(np.rint(z / d + (n - 1) / 2), 0, n - 1) - (n - 1) / 2) * d).astype(np.float32) * s
    elif cand.startswith("rot-lm"):
        z = wt / s
        r = fq.nearest(z, fq.lloyd_levels(z, int(cand[6]))) * s
    else:
        code, beam = cand.split("@")
        r = fq.trellis_matrix(wt, s, code, int(beam))
    return rot.inv(r.astype(np.float32))


class ActModel(Model):
    """Base weights, 8-bit activations in front of every matrix product."""

    def __init__(self, base, kind):
        self.__dict__.update(base.__dict__)
        self.kind = kind
        self.signs = {}
        head = self.head
        outer = self

        class Head:
            def __matmul__(self, x):
                return head @ outer.act(x)
        self.head = Head()
        self.embed = base.embed

    def act(self, x):
        x = x.astype(np.float32)
        k = x.shape[0]
        if self.kind == "rot":
            if k not in self.signs:
                self.signs[k] = np.random.default_rng(k).choice(np.array([-1.0, 1.0], np.float32), k)
            b = fq.pow2_div(k)
            xt = fq.fwht((x * self.signs[k])[None, :], b, 1)[0]
            m = max(float(np.abs(xt).max()), 1e-8)
            a = np.clip(np.rint(xt * (127.0 / m)), -127, 127) * (m / 127.0)
            return fq.fwht(a[None, :].astype(np.float32), b, 1)[0] * self.signs[k]
        g = x.reshape(-1, GROUP) if self.kind == "g64" else x.reshape(1, -1)
        m = np.maximum(np.abs(g).max(axis=1, keepdims=True), 1e-8)
        return (np.clip(np.rint(g * (127.0 / m)), -127, 127) * (m / 127.0)).reshape(-1).astype(np.float32)

    def proj(self, W, x):
        return bf16(W @ self.act(x))


def build(base, ck, cand):
    if cand.startswith("act8-"):
        return ActModel(base, cand[5:]), 0.0
    scope = "LH"                                   # "L:" = layers only, "H:" = embedding / head only
    if cand[:2] in ("L:", "H:"):
        scope, cand = cand[0], cand[2:]
    m = copy.copy(base)
    m.layers = [dict(L) for L in base.layers]
    num = den = 0.0
    names = {"gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj", "qkv": "linear_attn.in_proj_qkv",
             "z": "linear_attn.in_proj_z", "out": "linear_attn.out_proj", "q": "self_attn.q_proj", "k": "self_attn.k_proj",
             "v": "self_attn.v_proj", "o": "self_attn.o_proj"}
    for i, L in enumerate(m.layers):
        for key in MATS:
            if key in L and "L" in scope:
                sc = ck.raw(f"layers.{i}.{names[key]}.scales") if cand == "noise4" else None
                r = quantize(L[key], cand, 1000 * i + MATS.index(key), sc)
                num += float(((r.astype(np.float64) - L[key]) ** 2).sum())
                den += float((L[key].astype(np.float64) ** 2).sum())
                L[key] = r
    if "H" not in scope:
        return m, num / den
    sc = ck.raw("embed_tokens.scales") if cand == "noise4" else None
    r = quantize(base.head, cand, 99, sc)
    num += float(((r.astype(np.float64) - base.head) ** 2).sum())
    den += float((base.head.astype(np.float64) ** 2).sum())
    m.head, m.embed = r, bf16(r)
    return m, num / den


def trace(model, seqs):
    """Teacher-forced logits at every continuation position: [positions, V] float32."""
    out = []
    for prompt, cont in seqs:
        st = model.new_state()
        lg = None
        for t in prompt:
            lg = model.step(st, t)
        for t in cont:
            out.append(np.asarray(lg, np.float32))
            lg = model.step(st, t)
    return np.stack(out)


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def main():
    model_dir, cache, nprompts, ntok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    gold = json.load(open(os.path.join(HERE, "..", "ref", "comparison-wide.json"), encoding="utf-8"))[:nprompts]
    seqs = [(tok.encode(g["prompt"], add_special_tokens=False).ids, g["ref_ids"][:ntok]) for g in gold]
    path = os.path.join(model_dir, "model.safetensors")
    ck = Checkpoint(path)
    base = Model(path)
    bfile = os.path.join(cache, f"base-logits-{nprompts}-{ntok}.npy")
    if os.path.exists(bfile):
        bl = np.load(bfile)
    else:
        t0 = time.time()
        bl = trace(base, seqs)
        np.save(bfile, bl)
        print(f"base: {len(bl)} positions in {time.time() - t0:.0f} s", flush=True)
    lb = log_softmax(bl)
    top = bl.argmax(axis=1)
    part = np.partition(bl, -2, axis=1)
    firm = (part[:, -1] - part[:, -2]) > 1.0
    print(f"{len(bl)} positions ({nprompts} prompts x {ntok} tokens), {int(firm.sum())} with base margin > 1.0", flush=True)
    for cand in sys.argv[5:]:
        t0 = time.time()
        m, wmse = build(base, ck, cand)
        t1 = time.time()
        vl = trace(m, seqs)
        del m
        lv = log_softmax(vl)
        kl = (np.exp(lb) * (lb - lv)).sum(axis=1)
        agree = vl.argmax(axis=1) == top
        print(f"RESULT {cand:<12} wmse {100 * wmse:7.3f} %  top-1 {100 * agree.mean():6.2f} %  firm {100 * agree[firm].mean():6.2f} %  "
              f"KL mean {kl.mean():.5f}  p95 {np.quantile(kl, 0.95):.5f}   (quantize {t1 - t0:.0f} s, trace {time.time() - t1:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
