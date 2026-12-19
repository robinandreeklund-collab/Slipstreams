"""Calibration data for packing Qwen4-35B-A3B: what every matrix product is fed, taken from the reference pass.

  python tools/stream_calib4.py collect <model dir> <out dir> --corpus <jsonl.gz> [--docs 48] [--tokens 256]
  python tools/stream_calib4.py collect <model dir> <out dir> --random <docs> [--tokens 64]      (models without tokenizer)
  options: --q <packed dir> <tag>   run the pass on packed weights (the engine's int8 arithmetic) instead of float

Written to <out dir>, all in the model's own basis (the packer rotates):
  <matrix>.npy       sum of x x^T (float64) over all positions, for L<i>.in / .qkv / .out / .o / .gu / .sdown and ple.kv
                     (L<i>.gu is the input of the shared expert, which every routed expert reads too)
  L<i>.x.f16         the MLP input of every position, [positions][H] float16
  L<i>.route.u16     the experts chosen at every position, [positions][top k] uint16, in the order they were run
  L<i>.act.f16       the down-projection input silu(gate) * up of every chosen expert, [positions][top k][I] float16
  count.txt          positions, documents

An expert only sees the positions routed to it (8 of 256 at a time), so sums per expert would be 256 thin matrices
per layer. The inputs themselves are kept instead: the packer builds an expert's statistics from its own rows of
L<i>.x and L<i>.act and leans on the whole layer's statistics where an expert has seen too few positions.
The residual mixers (8192 wide) and the head are not tapped: they are coded without statistics.
Collection can be stopped and rerun: it continues after the last finished document.
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q4_ref  # noqa: E402


def tapped(base):
    class Tap(base):
        def start(self, out):
            self.out, self.buf, self.sums, self.raw = out, {}, {}, {}

        def note(self, name, x):
            self.buf.setdefault(name, []).append(x.detach().to(torch.float32).numpy().copy())

        def keep(self, name, a, dtype):
            self.raw.setdefault(name, []).append(np.asarray(a, dtype))

        def flush(self):
            """Fold the buffered inputs into the sums and append the raw rows to their files."""
            for name, rows in self.buf.items():
                x = np.stack(rows).astype(np.float64)
                path = os.path.join(self.out, name + ".npy")
                if name not in self.sums:
                    self.sums[name] = np.load(path) if os.path.exists(path) else np.zeros((x.shape[1], x.shape[1]))
                self.sums[name] += x.T @ x
            for name, rows in self.raw.items():
                with open(os.path.join(self.out, name), "ab") as f:
                    f.write(np.stack(rows).tobytes())
            self.buf, self.raw = {}, {}

        def save(self):
            for name, h in self.sums.items():
                np.save(os.path.join(self.out, name + ".npy"), h)

        def p_gdn_in(self, i, x):
            self.note(f"L{i}.in", x)
            return super().p_gdn_in(i, x)

        def p_gdn_out(self, i, v):
            self.note(f"L{i}.out", v)
            return super().p_gdn_out(i, v)

        def p_attn_in(self, i, x):
            self.note(f"L{i}.qkv", x)
            return super().p_attn_in(i, x)

        def p_attn_out(self, i, v):
            self.note(f"L{i}.o", v)
            return super().p_attn_out(i, v)

        def p_shared(self, i, x):
            self.note(f"L{i}.gu", x)
            self.keep(f"L{i}.x.f16", x.numpy(), np.float16)
            return super().p_shared(i, x)

        def p_sdown(self, i, a):
            self.note(f"L{i}.sdown", a)
            return super().p_sdown(i, a)

        def p_edown(self, i, e, a):
            self.acts.append(a.numpy().astype(np.float16))
            return super().p_edown(i, e, a)

        def moe(self, i, x):
            self.acts = []
            y = super().moe(i, x)
            self.keep(f"L{i}.route.u16", self.last_experts, np.uint16)
            self.keep(f"L{i}.act.f16", np.stack(self.acts), np.float16)
            return y

        def p_ple(self, i, emb):
            self.note("ple.kv", emb)
            return super().p_ple(i, emb)

    return Tap


def documents(a, model_dir, vocab):
    if a.random:
        rng = np.random.default_rng(1)
        return [rng.integers(0, vocab, a.tokens).tolist() for _ in range(a.random)]
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer-compat", "tokenizer.json"))
    docs = []
    with gzip.open(a.corpus, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row["text"] if "text" in row else "\n".join(str(m.get("content", "")) for m in row["messages"])
            ids = tk.encode(text).ids[:a.tokens]
            if len(ids) >= 16:
                docs.append(ids)
            if len(docs) == a.docs:
                break
    return docs


def collect(a):
    os.makedirs(a.out, exist_ok=True)
    m = tapped(q4_ref.QModel)(a.model, *a.q) if a.q else tapped(q4_ref.Model)(a.model)
    m.start(a.out)
    docs = documents(a, a.model, m.cfg["vocab_size"])
    cpath = os.path.join(a.out, "count.txt")
    n_tok, n_doc = (int(v) for v in open(cpath).read().split()) if os.path.exists(cpath) else (0, 0)
    if n_doc == 0:                                              # a fresh start: no raw rows of an unfinished run
        for f in os.listdir(a.out):
            if f.endswith((".f16", ".u16", ".npy")):
                os.remove(os.path.join(a.out, f))
    c = m.cfg                                                   # raw rows of a document that did not finish are cut off
    sizes = {".x.f16": 2 * c["hidden_size"], ".route.u16": 2 * c["num_experts_per_tok"],
             ".act.f16": 2 * c["num_experts_per_tok"] * c["moe_intermediate_size"]}
    for f in os.listdir(a.out):
        for end, size in sizes.items():
            if f.endswith(end):
                with open(os.path.join(a.out, f), "r+b") as fh:
                    fh.truncate(n_tok * size)
    t0 = time.time()
    for d in range(n_doc, len(docs)):
        m.reset()
        for tok in docs[d]:
            m.step(tok)
        m.flush()
        m.save()
        n_tok += len(docs[d])
        with open(cpath, "w") as f:
            f.write(f"{n_tok} {d + 1}\n")
        print(f"document {d + 1} of {len(docs)}: {n_tok} positions, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collect"])
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--corpus")
    ap.add_argument("--random", type=int)
    ap.add_argument("--docs", type=int, default=48)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--q", nargs=2, metavar=("PACKED", "TAG"))
    collect(ap.parse_args())


if __name__ == "__main__":
    main()
