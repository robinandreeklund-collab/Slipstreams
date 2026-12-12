"""Encodes the matrices of a float (bf16 / fp32 safetensors) Qwen3.5 model into trellis-coded tiles (engine/qformat.py)
next to an existing packed directory. Everything else (norms, embedding, convolution) stays as engine/pack.py wrote it.

  python engine/pack_q.py <float model dir> <packed dir> <tag> [beam] [first n matrices] [codes]

<tag> names the result; codes is e.g. "t3p5,head=t3" (default code, then exceptions by matrix name or name suffix);
without it the tag itself is the code (t3, t3p5, t4).
Writes <packed dir>/q-<tag>.bin and q-<tag>.txt: per matrix <name>.Q (tiles), <name>.R (row scales, f32 [N], unit and
1 / sqrt(block) folded in) and <name>.G (signs, f32 [K]). Rows are in the engine's order (gate and up interleaved).
The encoder is tools/trellis_enc.exe (beam search per tile on the GPU); no calibration data is used: every weight is
rounded towards the original (minimum weight error).
"""
import glob
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qformat as qf  # noqa: E402

ENC = os.path.join(HERE, "..", "tools", "trellis_enc.exe")
ALIGN = 256
PRE = "model.language_model."


class Float:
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

    def get(self, key):
        e = self.h[key]
        f, base = self.where[key]
        a, b = e["data_offsets"]
        f.seek(base + a)
        buf = f.read(b - a)
        if e["dtype"] == "BF16":
            return (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(e["shape"])
        return np.frombuffer(buf, {"F32": np.float32, "F16": np.float16}[e["dtype"]]).reshape(e["shape"]).astype(np.float32)


class Mlx:
    """An MLX 4-bit model read as if it were the float original (a second quantization on top of the first: only for
    models whose float original is not at hand). Keys are translated to the float file's names."""

    def __init__(self, path):
        sys.path.insert(0, os.path.join(HERE, "..", "ref"))
        from qwen35_ref import HEAD_PRE, PRE as MPRE, Checkpoint
        self.ck, self.h, self.src = Checkpoint(path), {}, {}
        for k in self.ck.h:
            if k.startswith(MPRE):
                self.h[PRE + k[len(MPRE):]] = self.src[PRE + k[len(MPRE):]] = (k[len(MPRE):], MPRE)
            elif k.startswith(HEAD_PRE):
                self.h[k[len(HEAD_PRE):]] = self.src[k[len(HEAD_PRE):]] = (k[len(HEAD_PRE):], HEAD_PRE)

    def get(self, key):
        name, pre = self.src[key]
        return self.ck.linear(name[:-len(".weight")], pre)


def source(path):
    fl = Float(path)
    return Mlx(path) if any(k.endswith(".scales") for k in fl.h) else fl


def matrices(fl):
    """(engine name, [keys of the parts], interleave) in the order the engine reads them."""
    out = []
    i = 0
    while (PRE + f"layers.{i}.input_layernorm.weight") in fl.h:
        p = PRE + f"layers.{i}."
        if (p + "linear_attn.A_log") in fl.h:
            a = p + "linear_attn."
            out.append((f"L{i}.in", [a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_a", a + "in_proj_b"], False))
            out.append((f"L{i}.out", [a + "out_proj"], False))
        else:
            a = p + "self_attn."
            out.append((f"L{i}.qkv", [a + "q_proj", a + "k_proj", a + "v_proj"], False))
            out.append((f"L{i}.o", [a + "o_proj"], False))
        out.append((f"L{i}.gu", [p + "mlp.gate_proj", p + "mlp.up_proj"], True))
        out.append((f"L{i}.down", [p + "mlp.down_proj"], False))
        i += 1
    out.append(("head", ["lm_head" if "lm_head.weight" in fl.h else PRE + "embed_tokens"], False))
    return out


def encode(code, tg, beam, tmp):
    """Targets [tiles, 64, 4] (wanted value per weight) -> chunks [tiles, 64] uint16."""
    a, b = os.path.join(tmp, "t.f32"), os.path.join(tmp, "c.u16")
    np.ascontiguousarray(tg, np.float32).tofile(a)
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    r = subprocess.run([ENC, str(qf.CODES[code][0]), str(beam), "4", a, b], capture_output=True, text=True, env=env)
    if r.returncode != 0 or not os.path.exists(b):
        sys.exit(f"trellis_enc failed: {r.stdout[-300:]} {r.stderr[-300:]}")
    ch = np.fromfile(b, np.uint16).reshape(-1, 64)
    os.remove(b)
    return ch


def main():
    fdir, out_dir, tag = sys.argv[1:4]
    beam = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else 1 << 30
    spec = (sys.argv[6] if len(sys.argv) > 6 else tag).split(",")
    special = dict(e.split("=") for e in spec[1:])

    def code_for(name):
        for key, c in special.items():
            if name == key or name.endswith("." + key):
                return c
        return spec[0]

    fl = source(fdir)
    blob = open(os.path.join(out_dir, f"q-{tag}.bin"), "wb")
    manifest = []

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        manifest.append((name, blob.tell(), len(data)))
        blob.write(data)

    t0 = time.time()
    tot_e = tot_w = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for name, parts, weave in matrices(fl)[:limit]:
            w = np.concatenate([fl.get(p + ".weight") for p in parts], axis=0)
            if weave:
                half = len(w) // 2
                w = np.ascontiguousarray(np.stack([w[:half], w[half:]], axis=1).reshape(w.shape))     # row 2j = gate j, 2j + 1 = up j
            n, k = w.shape
            code = code_for(name)
            centre, unit = qf.CODES[code][4:6]
            assert n % 16 == 0 and k % 512 == 0, (name, n, k)
            block = qf.block_of(k)
            sg = np.random.default_rng(zlib.crc32(name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
            words, rs = [], []
            err = en = 0.0
            step = max(16, (1 << 25) // k // 16 * 16)                     # rows per pass: about 32 M weights
            for r0 in range(0, n, step):
                wt = qf.fwht(np.ascontiguousarray(w[r0:r0 + step] * sg[None, :]), block) * np.float32(1.0 / np.sqrt(block))
                s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
                s = np.where(s == 0, np.float32(2.0 ** -14), s)
                tg = qf.to_steps(wt / (s[:, None] * np.float32(unit)) + np.float32(centre))
                ch = encode(code, tg, beam, tmp)
                c = qf.coarse_values(code, ch).astype(np.float32)
                f = np.clip(np.rint((tg - c) / 4.0), 0, 3) if qf.FINE[code] else np.zeros_like(c)
                wd = qf.pack_words(code, ch, f.astype(np.uint8))
                q = qf.unpack_words(code, wd)                             # what the engine will see
                assert np.array_equal(q, c + 4.0 * f), name
                d = (qf.from_steps(q, *wt.shape) - np.float32(centre)) * (s[:, None] * np.float32(unit)) - wt
                err += float((d.astype(np.float64) ** 2).sum())
                en += float((wt.astype(np.float64) ** 2).sum())
                words.append(qf.tile_bytes(wd))
                rs.append(s * np.float32(unit / np.sqrt(block)))
            put(name + ".Q", np.concatenate(words, axis=0))
            put(name + ".R", np.concatenate(rs))
            put(name + ".G", sg)
            tot_e += err
            tot_w += en
            print(f"{name:<10} {code:<5} [{n:>6} x {k:>5}] error {100 * err / en:.3f} %   {time.time() - t0:7.0f} s", flush=True)
    total = blob.tell()
    blob.close()
    with open(os.path.join(out_dir, f"q-{tag}.txt"), "w") as f:
        for name, off, size in manifest:
            f.write(f"{name} {off} {size}\n")
    print(f"{tag} ({','.join(spec)}), beam {beam}: {len(manifest) // 3} matrices, {total / 1e6:.1f} MB, weight error {100 * tot_e / tot_w:.3f} % of the energy")


if __name__ == "__main__":
    main()
