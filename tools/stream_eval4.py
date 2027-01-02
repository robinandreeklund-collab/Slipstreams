"""Quality of a packed Qwen4 file against the float model on held-out text (the Qwen4 form of tools/stream_eval.py).

The float side is the reference forward pass of tools/q4_ref.py on the CPU. The packed side is the engine itself:
engine/q4.exe --docs <file> --logits <file> runs several documents side by side and writes the logits after every
position. Running the packed layers in Python is too slow for the real model (tens of seconds per token for
decoding expert tiles).

Documents: every len/docs-th row of a corpus, the first `tokens` tokens; the first `skip` positions are not scored.

  python tools/stream_eval4.py float <model dir> <out dir> <corpus.jsonl.gz> [docs] [tokens] [skip]
      writes <out dir>/logits-float.npy ([positions][vocabulary] float32), doc.npy and tokens.json; resumable per
      document (logits-float.part.npy, done.txt)
  python tools/stream_eval4.py packed <model dir> <out dir> <q4 exe> <packed dir> <tag> [documents per engine run]
      runs the engine on the same documents and writes kl-<tag>.npy and same-<tag>.npy
  python tools/stream_eval4.py report <out dir> <variant>...
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def documents(tok, corpus, ndocs, ntok):
    rows = [json.loads(l) for l in gzip.open(corpus, "rt", encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // ndocs)][:ndocs]
    out = []
    for r in rows:
        text = r["text"] if "text" in r else "\n\n".join(str(m.get("content") or "") for m in r["messages"])
        ids = tok.encode(text, add_special_tokens=False).ids[:ntok]
        if len(ids) == ntok:
            out.append(ids)
    return out


def logp(x):
    x = np.asarray(x, np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def run_float(mdir, out_dir, corpus, ndocs=24, ntok=40, skip=8):
    from tokenizers import Tokenizer
    import torch
    from q4_ref import Model
    ndocs, ntok, skip = int(ndocs), int(ntok), int(skip)
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer-compat", "tokenizer.json"))
    docs = documents(tok, corpus, ndocs, ntok)
    json.dump({"docs": docs, "skip": skip}, open(os.path.join(out_dir, "tokens.json"), "w"))
    per, n = ntok - skip, len(docs) * (ntok - skip)
    m = Model(mdir)
    vocab = m.cfg["vocab_size"]
    part = os.path.join(out_dir, "logits-float.part.npy")
    out = np.lib.format.open_memmap(part, "r+" if os.path.exists(part) else "w+", np.float32, (n, vocab))
    donef = os.path.join(out_dir, "done.txt")
    done = int(open(donef).read()) if os.path.exists(donef) else 0
    print(f"float: {len(docs)} documents, {n} positions, starting at document {done + 1}", flush=True)
    t0 = time.time()
    for di in range(done, len(docs)):
        m.reset()
        got = []
        for j, t in enumerate(docs[di]):
            lg = m.step(t)
            if j >= skip:
                got.append(lg.to(torch.float32).numpy())
        out[di * per:(di + 1) * per] = np.stack(got)
        out.flush()
        open(donef, "w").write(str(di + 1))
        print(f"document {di + 1} / {len(docs)}  {(time.time() - t0) / ((di + 1 - done) * ntok):.1f} s/token", flush=True)
    del out
    os.replace(part, os.path.join(out_dir, "logits-float.npy"))
    np.save(os.path.join(out_dir, "doc.npy"), np.repeat(np.arange(len(docs)), per))


def run_packed(mdir, out_dir, exe, packed, tag, batch=16):
    meta = json.load(open(os.path.join(out_dir, "tokens.json")))
    docs, skip = meta["docs"], meta["skip"]
    ref = np.load(os.path.join(out_dir, "logits-float.npy"), mmap_mode="r")
    per, vocab = len(docs[0]) - skip, ref.shape[1]
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    kl, same = np.zeros(len(docs) * per), np.zeros(len(docs) * per, bool)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        docf, lgf = os.path.join(tmp, "docs.txt"), os.path.join(tmp, "logits.bin")
        for b0 in range(0, len(docs), int(batch)):
            part = docs[b0:b0 + int(batch)]
            open(docf, "w").write("".join(",".join(map(str, ids)) + "\n" for ids in part))
            p = subprocess.run([exe, packed, tag, "--docs", docf, "--logits", lgf, "--ctx", str(max(64, len(part[0]) + 8))],
                               capture_output=True, text=True, env=env)
            rows = sum(len(ids) for ids in part)
            lg = np.fromfile(lgf, np.float32) if os.path.exists(lgf) else np.zeros(0, np.float32)
            if p.returncode != 0 or len(lg) != rows * vocab:
                sys.exit(f"engine failed on documents {b0}..: {p.stdout[-400:]} {p.stderr[-400:]}")
            lg = lg.reshape(rows, vocab)
            r = 0
            for di, ids in enumerate(part, b0):
                got = lg[r + skip:r + len(ids)]                   # row p: logits after token p, as in the float run
                r += len(ids)
                a = di * per
                lp, lq = logp(ref[a:a + per]), logp(got)
                kl[a:a + per] = (np.exp(lp) * (lp - lq)).sum(axis=1)
                same[a:a + per] = lp.argmax(axis=1) == lq.argmax(axis=1)
            os.remove(lgf)
            done = (b0 + len(part)) * per
            print(f"documents {b0 + len(part)} / {len(docs)}  KL so far {kl[:done].mean():.4f}  top-1 {100 * same[:done].mean():.1f} %  {time.time() - t0:.0f} s", flush=True)
    np.save(os.path.join(out_dir, f"kl-{tag}.npy"), kl)
    np.save(os.path.join(out_dir, f"same-{tag}.npy"), same)


def report(out_dir, variants):
    doc = np.load(os.path.join(out_dir, "doc.npy"))
    nd = int(doc.max()) + 1
    print(f"{len(doc)} positions of held-out text in {nd} documents; standard error over documents")
    print(f"{'variant':<8}{'KL mean':>10}{'std error':>11}{'KL median':>11}{'KL p95':>9}{'top-1 same':>12}")
    for v in variants:
        k = np.load(os.path.join(out_dir, f"kl-{v}.npy"))
        s = np.load(os.path.join(out_dir, f"same-{v}.npy"))
        d = np.bincount(doc, k, nd) / np.bincount(doc, minlength=nd)
        print(f"{v:<8}{k.mean():>10.4f}{d.std(ddof=1) / np.sqrt(nd):>11.4f}{np.median(k):>11.4f}{np.quantile(k, 0.95):>9.4f}{100 * s.mean():>11.1f}%")
    if len(variants) == 2:                                   # paired: the second minus the first, position by position
        a, b = (np.load(os.path.join(out_dir, f"kl-{v}.npy")) for v in variants)
        dd = np.bincount(doc, b - a, nd) / np.bincount(doc, minlength=nd)
        se = dd.std(ddof=1) / np.sqrt(nd)
        print(f"paired, {variants[1]} minus {variants[0]}: {(b - a).mean():+.4f} +- {se:.4f}"
              f" ({abs((b - a).mean()) / se if se > 0 else 0:.1f} std err); {variants[1]} lower at {100 * (b < a).mean():.1f} % of positions")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "float":
        run_float(*a[2:])
    elif a[1] == "packed":
        run_packed(*a[2:])
    else:
        report(a[2], a[3:])
