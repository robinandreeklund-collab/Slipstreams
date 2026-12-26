"""Calibration statistics from the engine itself: H~ = sum x~ x~^T of the int8 inputs every layer product really reads.

engine/v2.cu with V2_Q=<tag> and V2_DUMP=<file> appends, at every step and for stream 0, per layer product in the
order in, out, gate+up, down: a float32 scale and K int8 in fragment order (inside every 64 columns, column
32 f + 16 h + 4 t + e is byte 16 t + 8 f + 4 h + e). x~ = scale * int8 is the rotated input (Hadamard and signs of
that matrix already applied), i.e. the basis of the tiles, so no rotation is needed afterwards. This is hundreds of
positions per second where the numpy reference does 4-5, and it includes the engine's own int8 rounding.

  python tools/stream_dump.py collect <v2 exe> <packed dir> <tag> <tokenizer dir> <corpus.jsonl.gz> <out dir> [docs] [tokens]
      writes <out dir>/<matrix>.rot.npy (float32 [K, K], matrix = L<i>.in|qkv|out|o|gu|down) and count.txt;
      tools/stream_pack.py prefers these files over the unrotated ones of tools/stream_calib.py
  python tools/stream_dump.py check <rot dir> <H dir of stream_calib.py> <matrix> [<matrix> ...]
      compares with the numpy reference's statistics (rotated here): correlation of the diagonals and of all entries
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import qformat as qf  # noqa: E402

# column of byte p inside a 64-column group: p = 16 t + 8 f + 4 h + e  ->  32 f + 16 h + 4 t + e
COL = np.array([32 * ((p >> 3) & 1) + 16 * ((p >> 2) & 1) + 4 * (p >> 4) + (p & 3) for p in range(64)])
BYTE_OF_COL = np.argsort(COL)


def products(packed, tag):
    """[(matrix name, K)] in the engine's dump order, from the manifest of the packed file."""
    size = {}
    for line in open(os.path.join(packed, f"q-{tag}.txt")):
        name, _, n = line.split()
        size[name] = int(n)
    out, i = [], 0
    while f"L{i}.gu.G" in size:
        a, b = ("in", "out") if f"L{i}.in.G" in size else ("qkv", "o")
        out += [(f"L{i}.{m}", size[f"L{i}.{m}.G"] // 4) for m in (a, b, "gu", "down")]
        i += 1
    return out


def collect(exe, packed, tag, tok_dir, corpus, out_dir, ndocs=96, ntok=512):
    from tokenizers import Tokenizer
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
    rows = [json.loads(l) for l in gzip.open(corpus, "rt", encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // ndocs)][:ndocs]
    prods = products(packed, tag)
    rec = sum(4 + k for _, k in prods)
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    env["V2_Q"] = tag
    env["ENGINE_CTX"] = str(max(1024, ntok + 8))
    H = {name: np.zeros((k, k), np.float32) for name, k in prods}
    count, t0 = 0, time.time()
    with tempfile.TemporaryDirectory() as tmp:
        env["V2_DUMP"] = os.path.join(tmp, "dump.bin")
        for di, r in enumerate(rows):
            text = r["text"] if "text" in r else "\n\n".join(str(m.get("content") or "") for m in r["messages"])
            ids = tok.encode(text, add_special_tokens=False).ids[:ntok]
            if len(ids) < 8:
                continue
            p = subprocess.run([exe, packed, "1", "8"] + [str(i) for i in ids], capture_output=True, text=True, env=env)
            raw = np.fromfile(env["V2_DUMP"], np.uint8)
            if p.returncode != 0 or len(raw) < rec or len(raw) % rec:
                sys.exit(f"engine dump failed ({len(raw)} bytes, record {rec}): {p.stdout[-300:]} {p.stderr[-300:]}")
            raw = raw.reshape(-1, rec)
            off = 0
            for name, k in prods:
                scale = raw[:, off:off + 4].copy().view(np.float32)                       # [positions, 1]
                x = raw[:, off + 4:off + 4 + k].view(np.int8).reshape(len(raw), k // 64, 64)[:, :, BYTE_OF_COL]
                x = x.reshape(len(raw), k).astype(np.float32) * scale
                H[name] += x.T @ x
                off += 4 + k
            count += len(raw)
            print(f"document {di + 1} / {len(rows)}: {len(ids)} tokens, {len(raw)} positions dumped, {count} in all, {time.time() - t0:.0f} s", flush=True)
    for name, h in H.items():
        np.save(os.path.join(out_dir, name + ".rot.npy"), h)
    open(os.path.join(out_dir, "count.txt"), "w").write(f"{count}\n")


def check(rot_dir, hdir, names):
    site = {"in": "attn_in", "qkv": "attn_in", "out": "attn_out", "o": "attn_out", "gu": "mlp_in", "down": "mlp_out"}
    for name in names:
        a = np.load(os.path.join(rot_dir, name + ".rot.npy")).astype(np.float64)
        k = len(a)
        sg = np.random.default_rng(zlib.crc32(name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
        h = np.load(os.path.join(hdir, f"{name.split('.')[0]}.{site[name.split('.')[1]]}.npy")).astype(np.float32)
        b = qf.block_of(k)
        h = qf.fwht(np.ascontiguousarray(h * sg[None, :] * sg[:, None]), b)
        h = qf.fwht(np.ascontiguousarray(h.T), b).astype(np.float64)
        a, h = a / np.trace(a), h / np.trace(h)
        cd = np.corrcoef(np.diag(a), np.diag(h))[0, 1]
        ca = np.corrcoef(a.reshape(-1), h.reshape(-1))[0, 1]
        print(f"{name:<10} K {k:5d}: correlation of the diagonals {cd:.4f}, of all entries {ca:.4f}, "
              f"relative difference {np.linalg.norm(a - h) / np.linalg.norm(h):.3f}")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "collect":
        collect(a[2], a[3], a[4], a[5], a[6], a[7], *(int(v) for v in a[8:10]))
    else:
        check(a[2], a[3], a[4:])
