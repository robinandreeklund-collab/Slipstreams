"""Which matrices pay for their bits? Sensitivity of the logits to the rounding of one group of matrices at a time.

Same harness as tools/fmt_logits.py (numpy reference, teacher-forced along the golden continuations), but the
candidate format is applied to one group only: a matrix class over all layers, or all classes over a range of layers.
Per group: its share of the bytes read per step, the weight error put into it, and the KL it causes. KL per percent
of weight error, divided by the byte share, is what a bit in that group buys: bits should go where that number is
high and be taken where it is low.

  python tools/stream_sens.py <model dir> <cache dir> <prompts> <tokens> <candidate> <group> [<group> ...]

<group>: classes joined by "+" (gate up down qkv z out q k v o head), optionally ":<first layer>-<last layer>";
"all" = every class. Example: gate+up  down:0-7  all:16-23  head
"""
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fmt_logits as fl  # noqa: E402
from qwen35_ref import Checkpoint, Model, bf16  # noqa: E402

NAMES = {"gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj", "qkv": "linear_attn.in_proj_qkv",
         "z": "linear_attn.in_proj_z", "out": "linear_attn.out_proj", "q": "self_attn.q_proj", "k": "self_attn.k_proj",
         "v": "self_attn.v_proj", "o": "self_attn.o_proj"}


def parse(group):
    cls, _, rng = group.partition(":")
    cls = set(fl.MATS + ["head"]) if cls == "all" else set(cls.split("+"))
    lo, hi = (int(v) for v in rng.split("-")) if rng else (0, 1 << 30)
    return cls, lo, hi


def build(base, ck, cand, group):
    cls, lo, hi = parse(group)
    m = copy.copy(base)
    m.layers = [dict(L) for L in base.layers]
    num = den = size = total = 0.0
    for i, L in enumerate(m.layers):
        for key in fl.MATS:
            if key not in L:
                continue
            total += L[key].size
            if key in cls and lo <= i <= hi:
                sc = ck.raw(f"layers.{i}.{NAMES[key]}.scales") if cand == "noise4" else None
                r = fl.quantize(L[key], cand, 1000 * i + fl.MATS.index(key), sc)
                num += float(((r.astype(np.float64) - L[key]) ** 2).sum())
                den += float((L[key].astype(np.float64) ** 2).sum())
                size += L[key].size
                L[key] = r
    total += base.head.size
    if "head" in cls and (lo, hi) == (0, 1 << 30):                # the head belongs to no layer range
        sc = ck.raw("embed_tokens.scales") if cand == "noise4" else None
        r = fl.quantize(base.head, cand, 99, sc)
        num += float(((r.astype(np.float64) - base.head) ** 2).sum())
        den += float((base.head.astype(np.float64) ** 2).sum())
        size += base.head.size
        m.head, m.embed = r, bf16(r)
    return m, num / max(den, 1e-30), size / total


def main():
    model_dir, cache, nprompts, ntok, cand = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    gold = json.load(open(os.path.join(HERE, "..", "ref", "comparison-wide.json"), encoding="utf-8"))[:nprompts]
    seqs = [(tok.encode(g["prompt"], add_special_tokens=False).ids, g["ref_ids"][:ntok]) for g in gold]
    path = os.path.join(model_dir, "model.safetensors")
    ck = Checkpoint(path)
    base = Model(path)
    bl = np.load(os.path.join(cache, f"base-logits-{nprompts}-{ntok}.npy"))
    lb = fl.log_softmax(bl)
    top = bl.argmax(axis=1)
    part = np.partition(bl, -2, axis=1)
    firm = (part[:, -1] - part[:, -2]) > 1.0
    print(f"{len(bl)} positions, {int(firm.sum())} firm; candidate {cand}", flush=True)
    for group in sys.argv[6:]:
        t0 = time.time()
        m, wmse, share = build(base, ck, cand, group)
        vl = fl.trace(m, seqs)
        del m
        lv = fl.log_softmax(vl)
        kl = (np.exp(lb) * (lb - lv)).sum(axis=1)
        agree = vl.argmax(axis=1) == top
        print(f"RESULT {group:<14} bytes {100 * share:5.1f} %  wmse {100 * wmse:6.3f} %  top-1 {100 * agree.mean():6.2f} %  firm {100 * agree[firm].mean():6.2f} %  "
              f"KL mean {kl.mean():.5f}  p95 {np.quantile(kl, 0.95):.5f}  KL per byte-% {kl.mean() / (100 * share):.6f}   ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
