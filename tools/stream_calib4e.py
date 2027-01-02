"""Calibration data for packing Qwen4-35B-A3B, taken from the engine itself (engine/q4.exe --calib).

The reference pass of tools/stream_calib4.py runs at about 2 s per token on the CPU; the experts need tens of
thousands of positions. The engine runs many documents side by side and writes, per step and layer, the int8 input
every product reads (rotated, in fragment order, with its scale). This reads those records and writes the files
tools/stream_pack4.py reads, in the ROTATED basis (marked by rotated.txt, so the packer does not rotate again):

  <matrix>.npy       sum of x~ x~^T (float64) for L<i>.in / .qkv / .out / .o / .gu / .sdown and ple.kv
  L<i>.x.f16         the MoE input of every position (rotated with the gate/up signs), [positions][H] float16
  L<i>.route.u16     the experts chosen at every position, [positions][top k] uint16
  L<i>.act.f16       the down-projection input of every choice (rotated with the down signs), [positions][top k][I]
  count.txt          positions, documents

x~ = scale * int8 / sqrt(b), i.e. Had diag(sign) x / sqrt(b) as rotate_rows in stream_pack4.py defines it, up to the
engine's int8 rounding (which is what the tiles really see).

  python tools/stream_calib4e.py collect <q4 exe> <packed dir> <tag> <model dir> <corpus.jsonl.gz> <out dir>
                                         [docs 64] [tokens 256] [documents per engine run 8]
  python tools/stream_calib4e.py check <q4 exe> <packed dir> <tag> <model dir> <corpus.jsonl.gz>
      one short run: recomputes the engine's logits from the head record and the packed head (tests the byte order
      and the scale convention of the reader) and prints the largest difference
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
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import qformat as qf  # noqa: E402
from stream_dump import BYTE_OF_COL  # noqa: E402

DENSE = ("in", "qkv", "out", "o", "gu", "sdown")


def documents(tok, corpus, ndocs, ntok):
    rows = [json.loads(l) for l in gzip.open(corpus, "rt", encoding="utf-8")]
    out = []
    for r in rows[:: max(1, len(rows) // (2 * ndocs))]:        # twice as many candidates: short ones are dropped
        text = r["text"] if "text" in r else "\n\n".join(str(m.get("content") or "") for m in r["messages"])
        ids = tok.encode(text, add_special_tokens=False).ids[:ntok]
        if len(ids) == ntok:
            out.append(ids)
        if len(out) == ndocs:
            break
    return out


def records(path):
    """(name, kind, rows, cols, offset of the data) for every record of a --calib file."""
    raw = np.memmap(path, np.uint8, mode="r")
    assert bytes(raw[:8]) == b"Q4CALIB1", "not a Q4CALIB1 file"
    off, out = 8, []
    while off < len(raw):
        ln = int(raw[off:off + 2].view(np.uint16)[0])
        name = bytes(raw[off + 2:off + 2 + ln]).decode()
        p = off + 2 + ln
        kind = int(raw[p])
        rows, cols = (int(v) for v in raw[p + 1:p + 9].view(np.uint32))
        p += 9
        out.append((name, kind, rows, cols, p))
        off = p + (rows * cols + 8 * rows if kind == 0 else 4 * rows)
    return raw, out


def int8_rows(raw, rows, cols, p):
    """(int8 values in column order [rows][cols], scales [rows])."""
    q = raw[p:p + rows * cols].view(np.int8).reshape(rows, cols // 64, 64)[:, :, BYTE_OF_COL].reshape(rows, cols)
    pairs = raw[p + rows * cols:p + rows * cols + 8 * rows].view(np.float32).reshape(rows, 2)
    return q, pairs[:, 1].copy()


def run_engine(exe, packed, tag, docs, tmp, ctx):
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    docf, lgf, calf = (os.path.join(tmp, f) for f in ("docs.txt", "logits.bin", "calib.bin"))
    open(docf, "w").write("".join(",".join(map(str, d)) + "\n" for d in docs))
    p = subprocess.run([exe, packed, tag, "--docs", docf, "--logits", lgf, "--calib", calf, "--ctx", str(ctx)],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0 or not os.path.exists(calf):
        sys.exit(f"engine failed: {p.stdout[-400:]} {p.stderr[-400:]}")
    return lgf, calf


def collect(exe, packed, tag, mdir, corpus, out, ndocs=64, ntok=256, batch=8):
    from tokenizers import Tokenizer
    ndocs, ntok, batch = int(ndocs), int(ntok), int(batch)
    cfg = json.load(open(os.path.join(mdir, "config.json")))["text_config"]
    topk = cfg["num_experts_per_tok"]
    tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer-compat", "tokenizer.json"))
    docs = documents(tok, corpus, ndocs, ntok)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "rotated.txt"), "w").write("statistics in the rotated basis of the tiles (engine --calib)\n")
    cpath = os.path.join(out, "count.txt")
    count, ndone = (int(v) for v in open(cpath).read().split()) if os.path.exists(cpath) else (0, 0)
    sums = {}
    for f in os.listdir(out):
        if f.endswith(".npy"):
            sums[f[:-4]] = np.load(os.path.join(out, f))
    for f in os.listdir(out):                                   # raw files back to the finished positions
        if f.endswith((".f16", ".u16")):
            row = {"x.f16": 2 * cfg["hidden_size"], "route.u16": 2 * topk, "act.f16": 2 * topk * cfg["moe_intermediate_size"]}
            size = row[f.split(".", 1)[1]] * count
            with open(os.path.join(out, f), "r+b") as fh:
                fh.truncate(size)
    print(f"{len(docs)} documents of {ntok} tokens; continuing after document {ndone}", flush=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for b0 in range(ndone, len(docs), batch):
            part = docs[b0:b0 + batch]
            lgf, calf = run_engine(exe, packed, tag, part, tmp, ntok + 8)
            os.remove(lgf)
            raw, recs = records(calf)
            groups = {}
            for name, kind, rows, cols, p in recs:
                groups.setdefault(name, []).append((kind, rows, cols, p))
            npos = len(groups["@pos"])
            nb = len(part)
            for name, items in groups.items():
                if name.startswith("@"):
                    continue
                last = name.rsplit(".", 1)[-1]
                if name.endswith(".mix") or name == "head":
                    continue
                if name.endswith(".expert"):                    # [steps][streams * topk] -> [stream][step][topk]
                    ids = np.stack([raw[p:p + 4 * rows].view(np.int32) for _, rows, _, p in items])
                    ids = ids.reshape(npos, nb, topk).transpose(1, 0, 2).reshape(-1, topk).astype(np.uint16)
                    with open(os.path.join(out, name[:-len("expert")] + "route.u16"), "ab") as fh:
                        fh.write(ids.tobytes())
                    continue
                cols = items[0][2]
                b = qf.block_of(cols)
                x = np.empty((npos, items[0][1], cols), np.float32)
                for s, (_, rows, _, p) in enumerate(items):
                    q, sc = int8_rows(raw, rows, cols, p)
                    x[s] = q.astype(np.float32) * (sc / np.float32(np.sqrt(b)))[:, None]
                if last == "act":                               # [steps][streams * topk][I] -> [stream][step][topk][I]
                    a = x.reshape(npos, nb, topk, cols).transpose(1, 0, 2, 3)
                    with open(os.path.join(out, name[:-len("act")] + "act.f16"), "ab") as fh:
                        fh.write(np.ascontiguousarray(a, np.float16).tobytes())
                    continue
                x = x.transpose(1, 0, 2).reshape(-1, cols)       # [stream * step][cols], stream-major like the docs
                if last == "gu":
                    with open(os.path.join(out, name[:-len("gu")] + "x.f16"), "ab") as fh:
                        fh.write(x.astype(np.float16).tobytes())
                if last in DENSE or name == "ple.kv":
                    x64 = x.astype(np.float64)
                    sums[name] = sums.get(name, 0) + x64.T @ x64
            del raw
            os.remove(calf)
            count += npos * nb
            for name, h in sums.items():
                np.save(os.path.join(out, name + ".npy"), h)
            open(cpath, "w").write(f"{count} {b0 + nb}\n")
            print(f"documents {b0 + nb} / {len(docs)}: {count} positions, {time.time() - t0:.0f} s", flush=True)


def check(exe, packed, tag, mdir, corpus):
    from tokenizers import Tokenizer
    import torch
    from q4_ref import QModel
    tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer-compat", "tokenizer.json"))
    docs = documents(tok, corpus, 2, 12)
    m = QModel(mdir, packed, tag)
    with tempfile.TemporaryDirectory() as tmp:
        lgf, calf = run_engine(exe, packed, tag, docs, tmp, 64)
        raw, recs = records(calf)
        heads = [r for r in recs if r[0] == "head"]
        lg = np.fromfile(lgf, np.float32).reshape(len(docs), -1, m.cfg["vocab_size"])
        rs = m.part(m.qt, m.qb, "head.R", np.float32)
        n, k = len(rs), heads[0][3]
        code = qf.code_of_size(m.qt["head.Q"][1], n, k)
        off = m.qt["head.Q"][0]
        qv = qf.from_steps(qf.unpack_words(code, qf.tile_words(m.qb[off:off + m.qt["head.Q"][1]].tobytes(), code)), n, k).astype(np.float32)
        c0 = np.float32(qf.CODES[code][4])
        worst = 0.0
        for s, (_, _, rows, cols, p) in enumerate(heads[:3]):
            q, sc = int8_rows(raw, rows, cols, p)
            for b in range(rows):
                x8 = q[b].astype(np.float32)
                y = (qv @ x8 - c0 * x8.sum()) * (sc[b] * rs)
                ref = lg[b, s]
                d = float(np.abs(y - ref).max() / np.abs(ref).max())
                worst = max(worst, d)
                print(f"step {s} stream {b}: largest difference {d:.2e} of the largest logit, argmax {int(y.argmax())} / {int(ref.argmax())}")
        del raw, recs
        print("reader OK" if worst < 1e-3 else "reader MISMATCH")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "collect":
        collect(*a[2:])
    else:
        check(*a[2:])
