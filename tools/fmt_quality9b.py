"""Weight-format study on Qwen3.5-9B, where the float original is available: every error is against the true bf16
weights, not against an already quantized model.

Compared on the same matrices:
  mlx4        the shipped MLX 4-bit affine file (4.5 bits per weight), dequantized
  fitq-file   the shipped FITQ file (t4 / t5 / t6 / plain8 / int8row per matrix), decoded here from the spec.
              Note: the FITQ converter does not round to nearest; it shifts weights on purpose to compensate the
              error of earlier layers and to minimize the activation-weighted error, so its plain weight error is an
              upper bound on what the code itself costs.
  affine<b>c  MLX-style affine per group of 64 with a clip search, requantized from the float original
  rot-lm<b>   Hadamard rotation, fp16 RMS row scale, Lloyd-Max levels
  t2 .. t5    the same rotation and row scale with the FITQ codes, encoded by tools/trellis_enc.exe (plain beam
              search to nearest, no calibration), decoded independently

  python tools/fmt_quality9b.py <float dir> <mlx 4-bit dir> <model.fitq> [tiles per matrix] [beam]
"""
import glob
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fmt_quality as fq  # noqa: E402

GROUP = 64
FINE = {"t3p5": (2, 1, 4, 12), "t4": (2, 1, 4, 16), "t5": (3, 4, 7, 16), "t6": (4, 4, 3, 16)}   # f, sc, delta, W_c
CENTRE = {"t3p5": 21.0, "t4": 28.5, "t5": 114.5, "t6": 112.5}


class Safetensors:
    def __init__(self, path):
        self.h, self.where = {}, {}
        for fn in sorted(glob.glob(os.path.join(path, "model*.safetensors"))):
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
        return np.frombuffer(buf, {"U32": np.uint32, "F32": np.float32, "F16": np.float16}[e["dtype"]]).reshape(e["shape"])

    def mlx_linear(self, name, rows=None):
        words = self.get(name + ".weight")
        s, b = self.get(name + ".scales").astype(np.float32), self.get(name + ".biases").astype(np.float32)
        if rows is not None:
            words, s, b = words[rows], s[rows], b[rows]
        n = words.shape[0]
        codes = ((words[:, :, None] >> (4 * np.arange(8, dtype=np.uint32))[None, None, :]) & 0xF).reshape(n, -1).astype(np.float32)
        return codes * np.repeat(s, GROUP, axis=1) + np.repeat(b, GROUP, axis=1)


class Fitq:
    """Minimal reader of a .fitq container (FORMAT.md 3, 5, 6, 7): packed t3p5..t6, plain8, int8row."""

    def __init__(self, path):
        self.f = open(path, "rb")
        head = self.f.read(16)
        assert head[:4] == b"FITQ"
        hl = struct.unpack("<Q", head[8:])[0]
        self.t = json.loads(self.f.read(hl).decode().rstrip())["tensors"]
        self.base = 16 + hl

    def part(self, name, part, dtype, lo=0, count=None):
        off, nb = self.t[name]["parts"][part]
        item = np.dtype(dtype).itemsize
        self.f.seek(self.base + off + lo * item)
        return np.frombuffer(self.f.read(nb - lo * item if count is None else count * item), dtype)

    def signs(self, rec_or_bits, n):
        bits = self.part(rec_or_bits, "bits", np.uint32) if isinstance(rec_or_bits, str) else rec_or_bits
        i = np.arange(n)
        return np.where((bits[i // 32] >> (i % 32).astype(np.uint32)) & 1, -1.0, 1.0).astype(np.float32)

    def q_packed(self, name):
        e = self.t[name]
        code = e["code"]
        f, sc, delta, wc = FINE[code]
        n, k = e["shape"]
        w = self.part(name, "streams", np.uint32).reshape(n // 16 * (k // 16), -1)
        ks = 6 if code == "t3p5" else 8
        coarse = w[:, :wc]
        if ks == 8:                                             # MSB-first: chunk t = byte 3 - t % 4 of word t / 4
            ch = np.stack([(coarse >> np.uint32(24 - 8 * j)) & np.uint32(255) for j in range(4)], axis=2).reshape(len(w), 64)
        else:
            bits = np.unpackbits(coarse.astype(">u4").view(np.uint8).reshape(len(w), -1), axis=1)[:, :64 * ks]
            ch = (bits.reshape(len(w), 64, ks) * (1 << np.arange(ks - 1, -1, -1))).sum(axis=2)
        c = fq.decode_words("t5" if code == "t6" else code, ch.astype(np.uint16))    # t6 shares the Q3 coarse code
        wf = w[:, wc:]
        t = np.arange(64)
        if f == 2:
            fine = (wf[:, t >> 2] >> (2 * (t & 3)).astype(np.uint32)[None, :]) & np.uint32(0x03030303)
        elif f == 4:
            fine = (wf[:, t >> 1] >> (4 * (t & 1)).astype(np.uint32)[None, :]) & np.uint32(0x0F0F0F0F)
        else:
            u = wf.reshape(len(w), 8, 3)
            u0, u1, u2 = u[:, :, 0], u[:, :, 1], u[:, :, 2]
            m7, three = np.uint32(0x07070707), np.uint32(3)
            fine = np.stack([u0 & m7, (u0 >> three) & m7, u1 & m7, (u1 >> three) & m7, u2 & m7, (u2 >> three) & m7,
                             ((u0 >> np.uint32(6)) & np.uint32(0x03030303)) | ((u1 >> np.uint32(4)) & np.uint32(0x04040404)),
                             ((u1 >> np.uint32(7)) & np.uint32(0x01010101)) | ((u2 >> np.uint32(5)) & np.uint32(0x06060606))],
                            axis=2).reshape(len(w), 64)
        r = np.uint32(sc) * c + np.uint32(delta) * fine
        q = np.stack([(r >> np.uint32(8 * v)) & np.uint32(255) for v in range(4)], axis=2).reshape(len(w), 256).astype(np.float32)
        return fq.from_tiles(q, n, k)

    def weight(self, name, rows=None):
        """Original-basis weight (FORMAT.md 7.2). rows only for kinds without output rotation."""
        e = self.t[name]
        n, k = e["shape"]
        if e["kind"] == "int8row":
            u = np.stack([self.part(name, "u8", np.uint8, int(r) * k, k) for r in rows]) if rows is not None else self.part(name, "u8", np.uint8).reshape(n, k)
            s = self.part(name, "scale", np.float16).astype(np.float32)
            return (u.astype(np.float32) - 128) * (s[rows] if rows is not None else s)[:, None]
        s = self.part(name, "s_row", np.float16).astype(np.float32)
        if e["kind"] == "plain8":
            if rows is not None:
                assert e["rot_out"] == 1
                u = np.stack([self.part(name, "u8", np.uint8, int(r) * k, k) for r in rows])
                s = s[rows]
            else:
                u = self.part(name, "u8", np.uint8).reshape(n, k)
            wt = (u.astype(np.float32) - 128) * s[:, None]
        else:
            wt = (self.q_packed(name) - np.float32(CENTRE[e["code"]])) * np.float32(e["unit"]) * s[:, None]
        if e["rot_out"] > 1:
            so = self.signs(self.part(name, "out_signs", np.uint32), n)
            wt = fq.fwht(wt, e["rot_out"], 0) * so[:, None]
        if e["rot_in"] > 1:
            wt = fq.fwht(wt, e["rot_in"], 1) * self.signs(e["sign_in"], k)[None, :]
        return wt


def main():
    fdir, mdir, fpath = sys.argv[1:4]
    ntiles = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    beam = int(sys.argv[5]) if len(sys.argv) > 5 else 64
    fl, mx, fz = Safetensors(fdir), Safetensors(mdir), Fitq(fpath)
    P, M = "model.language_model.", "language_model.model."
    picks = [(P + f"layers.{i}.{m}", M + f"layers.{i}.{m}") for i, m in [
        (0, "linear_attn.in_proj_qkv"), (12, "linear_attn.in_proj_qkv"), (28, "linear_attn.in_proj_qkv"),
        (12, "linear_attn.in_proj_z"), (0, "linear_attn.out_proj"), (12, "linear_attn.out_proj"), (28, "linear_attn.out_proj"),
        (3, "self_attn.q_proj"), (3, "self_attn.o_proj"), (31, "self_attn.o_proj"),
        (0, "mlp.gate_proj"), (12, "mlp.gate_proj"), (31, "mlp.gate_proj"), (12, "mlp.up_proj"),
        (0, "mlp.down_proj"), (12, "mlp.down_proj"), (31, "mlp.down_proj")]]
    picks += [(P + "embed_tokens", M + "embed_tokens"), ("lm_head", "language_model.lm_head")]
    codes = ["t2", "t2p5", "t3", "t3p5", "t4", "t5"]
    cols = ["mlx4", "fitq-file", "affine4c", "affine3c", "rot-lm4", "rot-lm3", "rot-lm2"] + codes
    print(f"Qwen3.5-9B: relative squared error (percent of the matrix energy) against the float (bf16) original;")
    print(f"trellis codes on {ntiles} random tiles per matrix, beam {beam}; embedding and head on 4096 sampled rows")
    print(f"{'matrix':<36}{'fitq kind':>10}" + "".join(f"{c:>10}" for c in cols), flush=True)
    rng = np.random.default_rng(1)
    acc = {}
    for fname, mname in picks:
        e = fz.t[fname + ".weight"]
        kind = e.get("code", e["kind"])
        w = fl.get(fname + ".weight")
        rows = None
        if w.shape[0] > 100000:
            rows = np.sort(rng.choice(w.shape[0], 4096, replace=False))
            w = w[rows]
        w = np.ascontiguousarray(w, np.float32)
        n, k = w.shape
        row = [fq.rel(mx.mlx_linear(mname, rows), w), fq.rel(fz.weight(fname + ".weight", rows), w),
               fq.rel(fq.affine_groups(w, 4, True), w), fq.rel(fq.affine_groups(w, 3, True), w)]
        rot = fq.Rotation(n, k, 7, rot_out=rows is None)
        wt = rot.fwd(w)
        s = fq.row_scale(wt)
        z = wt / s
        row += [fq.rel(fq.nearest(z, fq.lloyd_levels(z, b)) * s, wt) for b in (4, 3, 2)]
        tl = fq.to_tiles(z)
        idx = rng.choice(len(tl), min(ntiles, len(tl)), replace=False)
        for c in codes:
            centre, unit = fq.CODES[c][7], fq.CODES[c][8]
            q = fq.trellis_tiles(c, tl[idx] / unit + centre, beam)
            row.append(fq.rel((q - centre) * unit, tl[idx]))
        short = fname.replace(P, "")
        print(f"{short:<36}{kind:>10}" + "".join(f"{100 * v:>10.3f}" for v in row), flush=True)
        cls = short.split(".")[-1] if "layers" in short else short
        acc.setdefault(cls, []).append(row)
    print()
    for cls, rws in acc.items():
        print(f"{'mean ' + cls:<36}{'':>10}" + "".join(f"{100 * v:>10.3f}" for v in np.mean(rws, axis=0)))
    allr = [r for cls, rws in acc.items() if cls not in ("embed_tokens", "lm_head") for r in rws]
    print(f"{'mean of the layer matrices':<36}{'':>10}" + "".join(f"{100 * v:>10.3f}" for v in np.mean(allr, axis=0)))
    print(f"{'Gaussian rate-distortion bound':<36}{'':>10}" + "".join(
        f"{100 * 4.0 ** -b:>10.3f}" if b else f"{'':>10}" for b in (0, 0, 0, 0, 4, 3, 2, 2, 2.5, 3, 3.5, 4, 5)))


if __name__ == "__main__":
    main()
