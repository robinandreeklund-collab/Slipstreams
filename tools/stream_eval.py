"""Quality of packed variants on held-out text, with enough positions to tell close variants apart.

tools/q_eval.py scores 288 positions of six greedy continuations; differences of ten percent in KL drown in the
noise there (tools/stream_pair.py). This scores every variant on the same real text from a corpus that was not
used for calibration: many short documents, the first tokens of each skipped (too little context), the rest
scored. The standard errors are computed over documents, so positions of one document may depend on each other.

  python tools/stream_eval.py run <variant> <mlx model dir> <float model dir> <packed dir> <out dir> <corpus.jsonl.gz> [docs] [tokens] [skip]
      variant as in tools/q_eval.py (float, mlx, or a tag of the packed dir). float must be run first: it writes
      logits-float.npy ([positions][vocabulary] float32) and doc.npy. Other variants write kl-<variant>.npy and
      same-<variant>.npy (per position: KL(float || variant), and whether the top token is the same).
  python tools/stream_eval.py engine <variant> <v2 exe> <packed dir> <tokenizer dir> <out dir> <corpus.jsonl.gz> [docs] [tokens] [skip] [batch]
      the same scores with the engine itself computing the variant (engine/v2.exe --docs --logits): variant mlx is
      the MLX file (no V2_Q), any other name a tag of <packed dir>. Seconds instead of hours; the float logits must
      exist (run float first). Writes kl-<variant>.npy / same-<variant>.npy like run (name it e.g. e-s3p5h to keep both);
      <label>@<tag> stores the scores under <label> and runs tag <tag> (label@mlx for the MLX file).
  python tools/stream_eval.py report <out dir> <base variant> <variant>...
      KL per variant and the paired difference against the base variant with its standard error over documents.
"""
import gzip
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))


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
    x = x.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def run(variant, mlx_dir, float_dir, packed_dir, out_dir, corpus, ndocs=128, ntok=40, skip=8):
    from tokenizers import Tokenizer

    import q_eval
    from qwen35_ref import Model
    ndocs, ntok, skip = int(ndocs), int(ntok), int(skip)
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(mlx_dir, "tokenizer.json"))
    docs = documents(tok, corpus, ndocs, ntok)
    per = ntok - skip
    n = len(docs) * per
    t0 = time.time()
    m = Model(mlx_dir, q_eval.provider(variant, mlx_dir, float_dir, packed_dir))
    print(f"{variant}: reference loaded in {time.time() - t0:.0f} s; {len(docs)} documents, {n} positions", flush=True)
    ref_path = os.path.join(out_dir, "logits-float.npy")
    ref = None if variant == "float" else np.load(ref_path, mmap_mode="r")
    if ref is not None and len(ref) != n:
        sys.exit(f"logits-float.npy has {len(ref)} positions, this run has {n}")
    out = None
    kl, same = np.zeros(n), np.zeros(n, bool)
    t0 = time.time()
    for di, ids in enumerate(docs):
        st = m.new_state()
        got = []
        for t in ids:                                    # the logits after token j predict token j + 1
            got.append(m.step(st, t).astype(np.float32))
        got = np.stack(got[skip:])
        a = di * per
        if variant == "float":
            if out is None:
                out = np.lib.format.open_memmap(ref_path + ".part", "w+", np.float32, (n, got.shape[1]))
            out[a:a + per] = got
        else:
            lp, lq = logp(np.asarray(ref[a:a + per])), logp(got)
            kl[a:a + per] = (np.exp(lp) * (lp - lq)).sum(axis=1)
            same[a:a + per] = lp.argmax(axis=1) == lq.argmax(axis=1)
        if di % 8 == 7 or di == len(docs) - 1:
            done = a + per
            note = "" if variant == "float" else f"  KL so far {kl[:done].mean():.4f}"
            print(f"document {di + 1} / {len(docs)}  {(time.time() - t0) / ((di + 1) * ntok):.2f} s/token{note}", flush=True)
    if variant == "float":
        out.flush()
        del out
        os.replace(ref_path + ".part", ref_path)
        np.save(os.path.join(out_dir, "doc.npy"), np.repeat(np.arange(len(docs)), per))
    else:
        np.save(os.path.join(out_dir, f"kl-{variant}.npy"), kl)
        np.save(os.path.join(out_dir, f"same-{variant}.npy"), same)


def engine(variant, exe, packed_dir, tok_dir, out_dir, corpus, ndocs=160, ntok=40, skip=8, batch=32):
    import subprocess
    import tempfile
    from tokenizers import Tokenizer
    ndocs, ntok, skip, batch = int(ndocs), int(ntok), int(skip), int(batch)
    tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
    docs = documents(tok, corpus, ndocs, ntok)
    per = ntok - skip
    ref = np.load(os.path.join(out_dir, "logits-float.npy"), mmap_mode="r")
    if len(ref) != len(docs) * per:
        sys.exit(f"logits-float.npy has {len(ref)} positions, this run has {len(docs) * per}")
    vocab = ref.shape[1]
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    name = variant.split("@", 1)[1] if "@" in variant else (variant[2:] if variant.startswith("e-") else variant)
    variant = variant.split("@", 1)[0]
    env.pop("V2_Q", None)
    if name != "mlx":
        env["V2_Q"] = name
    kl, same = np.zeros(len(ref)), np.zeros(len(ref), bool)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        docf, lgf = os.path.join(tmp, "docs.txt"), os.path.join(tmp, "logits.bin")
        for b0 in range(0, len(docs), batch):
            part = docs[b0:b0 + batch]
            open(docf, "w").write("".join(",".join(map(str, d)) + "\n" for d in part))
            p = subprocess.run([exe, packed_dir, "1", str(len(part)), "--docs", docf, "--logits", lgf],
                               capture_output=True, text=True, env=env)
            lg = np.fromfile(lgf, np.float32) if os.path.exists(lgf) else np.zeros(0, np.float32)
            if p.returncode != 0 or len(lg) != len(part) * ntok * vocab:
                sys.exit(f"engine failed on documents {b0}..: {p.stdout[-400:]} {p.stderr[-400:]}")
            lg = lg.reshape(len(part), ntok, vocab)
            for j in range(len(part)):
                a = (b0 + j) * per
                lp, lq = logp(np.asarray(ref[a:a + per])), logp(lg[j, skip:])
                kl[a:a + per] = (np.exp(lp) * (lp - lq)).sum(axis=1)
                same[a:a + per] = lp.argmax(axis=1) == lq.argmax(axis=1)
            os.remove(lgf)
            print(f"documents {b0 + len(part)} / {len(docs)}  KL so far {kl[:(b0 + len(part)) * per].mean():.4f}  {time.time() - t0:.0f} s", flush=True)
    np.save(os.path.join(out_dir, f"kl-{variant}.npy"), kl)
    np.save(os.path.join(out_dir, f"same-{variant}.npy"), same)


def report(out_dir, base, variants):
    doc = np.load(os.path.join(out_dir, "doc.npy"))
    nd = int(doc.max()) + 1
    per_doc = lambda v: np.bincount(doc, v, nd) / np.bincount(doc, minlength=nd)      # equal sizes: mean of means = mean
    kb = np.load(os.path.join(out_dir, f"kl-{base}.npy"))
    print(f"{len(doc)} positions of held-out text in {nd} documents; differences against {base}, standard error over documents")
    print(f"{'variant':<8}{'KL mean':>10}{'KL median':>11}{'KL p95':>9}{'top-1 same':>12}{'difference':>12}{'std error':>11}{'in std err':>12}")
    for v in [base] + list(variants):
        k = np.load(os.path.join(out_dir, f"kl-{v}.npy"))
        same = np.load(os.path.join(out_dir, f"same-{v}.npy"))
        line = f"{v:<8}{k.mean():>10.4f}{np.median(k):>11.4f}{np.quantile(k, 0.95):>9.4f}{100 * same.mean():>11.1f}%"
        if v != base:
            d = per_doc(k - kb)
            se = d.std(ddof=1) / np.sqrt(nd)
            line += f"{d.mean():>+12.4f}{se:>11.4f}{d.mean() / se:>+12.1f}"
        print(line)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1] == "engine":
        engine(*sys.argv[2:])
    else:
        report(sys.argv[2], sys.argv[3], sys.argv[4:])
