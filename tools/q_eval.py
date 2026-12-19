"""Quality of a weight format against the float original, with the numpy reference (ref/qwen35_ref.py).

  python tools/q_eval.py run <variant> <mlx model dir> <float model dir> <packed dir> <out dir> [teacher json]
  python tools/q_eval.py report <out dir> <variant> [<variant> ...]

run: loads the reference with the weights of <variant>:
       float   every matrix (and the embedding) from the float original
       mlx     the MLX 4-bit file as it is
       t4, t3p5  the trellis tiles of engine/pack_q.py (decoded as the engine reads them); embedding from the MLX file
     and writes <out dir>/greedy-<variant>.json (greedy continuations of the golden prompts, the format of
     engine/compare_v2.py) and, with a teacher json, <out dir>/logits-<variant>.npy: the logits at every generated
     position of the teacher's sequences. Without a teacher json the greedy run is its own teacher.
report: KL(float || variant) and agreement of the top token, per variant, over the teacher positions.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
N_NEW, N_PROMPTS = 48, 6


def provider(variant, mlx_dir, float_dir, packed_dir):
    from qwen35_ref import HEAD_PRE, PRE, Checkpoint
    if variant == "mlx":
        return None
    if variant == "float":
        import pack_q
        fl = pack_q.Float(float_dir)
        head = "lm_head" if "lm_head.weight" in fl.h else pack_q.PRE + "embed_tokens"      # tied head: the embedding
        return lambda name, pre: fl.get((head if pre == HEAD_PRE else pack_q.PRE + name) + ".weight")
    import qformat as qf
    q = qf.QFile(packed_dir, variant)
    ck = Checkpoint(mlx_dir)
    rows = lambda name: ck.h[PRE + name + ".weight"]["shape"][0]
    cache = {}

    def mat(name):
        if name not in cache:
            cache.clear()
            cache[name] = q.matrix(name)
        return cache[name]

    def get(name, pre):
        if pre == HEAD_PRE:
            return mat("head")
        if name == "embed_tokens":                       # the engine reads embedding rows from the MLX file
            return None
        lay, rest = name.split(".")[1], name.split(".", 2)[2]
        L = f"L{lay}."
        if rest.startswith("linear_attn.in_proj_"):
            parts = ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"]
            i = parts.index(rest.split(".")[1])
            r0 = sum(rows(f"layers.{lay}.linear_attn.{p}") for p in parts[:i])
            return mat(L + "in")[r0:r0 + rows(name)]
        if rest == "linear_attn.out_proj":
            return mat(L + "out")
        if rest.startswith("self_attn.") and rest != "self_attn.o_proj":
            parts = ["q_proj", "k_proj", "v_proj"]
            i = parts.index(rest.split(".")[1])
            r0 = sum(rows(f"layers.{lay}.self_attn.{p}") for p in parts[:i])
            return mat(L + "qkv")[r0:r0 + rows(name)]
        if rest == "self_attn.o_proj":
            return mat(L + "o")
        if rest in ("mlp.gate_proj", "mlp.up_proj"):
            return mat(L + "gu")[(0 if rest == "mlp.gate_proj" else 1)::2]
        if rest == "mlp.down_proj":
            return mat(L + "down")
        return None

    return get


def run(variant, mlx_dir, float_dir, packed_dir, out_dir, teacher=None):
    from tokenizers import Tokenizer

    from golden import PROMPTS
    from qwen35_ref import Model
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(mlx_dir, "tokenizer.json"))
    t0 = time.time()
    m = Model(mlx_dir, provider(variant, mlx_dir, float_dir, packed_dir))
    print(f"{variant}: reference loaded in {time.time() - t0:.0f} s", flush=True)
    rows, own = [], []
    for p in PROMPTS[:N_PROMPTS]:
        ids = tok.encode(p, add_special_tokens=False).ids
        t0 = time.time()
        st = m.new_state()
        for t in ids:
            logits = m.step(st, t)
        got, margins = [], []
        for _ in range(N_NEW):
            own.append(logits.astype(np.float32))
            top2 = np.argpartition(logits, -2)[-2:]
            top2 = top2[np.argsort(logits[top2])[::-1]]
            got.append(int(top2[0]))
            margins.append(round(float(logits[top2[0]] - logits[top2[1]]), 4))
            logits = m.step(st, got[-1])
        rows.append({"prompt": p, "prompt_ids": ids, "ref_ids": got, "tf_ids": got, "ref_text": tok.decode(got), "ref_margins": margins})
        print(f"greedy {(time.time() - t0) / (len(ids) + N_NEW):.1f} s/token  {tok.decode(got)[:70]!r}", flush=True)
        json.dump(rows, open(os.path.join(out_dir, f"greedy-{variant}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    if teacher is None:
        np.save(os.path.join(out_dir, f"logits-{variant}.npy"), np.stack(own))
        return
    forced = []
    for g in json.load(open(teacher, encoding="utf-8")):
        st = m.new_state()
        for t in g["prompt_ids"]:
            logits = m.step(st, t)
        for t in g["ref_ids"]:
            forced.append(logits.astype(np.float32))
            logits = m.step(st, t)
        print(f"teacher-forced {len(forced)} positions", flush=True)
    np.save(os.path.join(out_dir, f"logits-{variant}.npy"), np.stack(forced))


def report(out_dir, variants):
    ref = np.load(os.path.join(out_dir, "logits-float.npy")).astype(np.float64)
    lp = ref - ref.max(axis=1, keepdims=True)
    lp -= np.log(np.exp(lp).sum(axis=1, keepdims=True))
    top = ref.argmax(axis=1)
    srt = np.sort(ref, axis=1)
    firm = (srt[:, -1] - srt[:, -2]) > 1.0
    print(f"{len(ref)} positions of the float original's greedy continuations; {int(firm.sum())} with a margin above 1.0")
    print(f"{'variant':<8}{'KL mean':>10}{'KL median':>11}{'KL p95':>9}{'top-1 same':>12}{'same, firm':>12}")
    for v in variants:
        x = np.load(os.path.join(out_dir, f"logits-{v}.npy")).astype(np.float64)
        lq = x - x.max(axis=1, keepdims=True)
        lq -= np.log(np.exp(lq).sum(axis=1, keepdims=True))
        kl = (np.exp(lp) * (lp - lq)).sum(axis=1)
        same = x.argmax(axis=1) == top
        print(f"{v:<8}{kl.mean():>10.4f}{np.median(kl):>11.4f}{np.quantile(kl, 0.95):>9.4f}{100 * same.mean():>11.1f}%{100 * same[firm].mean():>11.1f}%")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        report(sys.argv[2], sys.argv[3:])
