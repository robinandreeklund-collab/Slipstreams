"""Weight-format study: reconstruction error of candidate formats on real Qwen3.5-2B matrices.

Reference = the dequantized MLX 4-bit weights (scale * code + bias per group of 64). The original float weights are
not available locally, so every error here is measured against a model that is already quantized once; the error of
today's format against the unknown original is only estimated (uniform rounding noise, scale^2 / 12).

Candidates:
  affine<b>      MLX-style min/max affine per group of 64, b bits (+ bf16 scale and bias per group), no rotation
  affine<b>c     the same with a per-group clip search (best of 8 shrink factors)
  rot-u<b>       Hadamard rotation on both sides, fp16 RMS scale per row, uniform b-bit levels (step fitted per matrix)
  rot-lm<b>      the same with Lloyd-Max levels (2^b-entry table per matrix)
  t2 .. t5       the same rotation and row scale with the FITQ trellis codes (FORMAT.md 6.2 / 6.3), encoded by
                 tools/trellis_enc.exe (beam search) and decoded here, independently, straight from the spec

  python tools/fmt_quality.py <model dir> sample   [tiles per matrix] [beam]     # error per matrix class
  python tools/fmt_quality.py <model dir> beam     [tiles]                      # error against beam width
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ref"))
from qwen35_ref import GROUP, PRE, Checkpoint  # noqa: E402

ENC = os.path.join(HERE, "trellis_enc.exe")
K_SYAV = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], np.uint32)
K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], np.uint32)
K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], np.uint32)
# name: mode, bits, kS (coarse), L, fine bits, sc, delta, centre, unit (FORMAT.md 6.1, 6.3, 6.7)
CODES = {
    "t2":   (0, 2.0, 8, 32, 0, 1, 0, 32347 / 256, 0.01878814958035946),
    "t2p5": (1, 2.5, 10, 32, 0, 1, 0, 32347 / 256, 0.020539404824376106),
    "t3":   (2, 3.0, 12, 32, 0, 1, 0, 32347 / 256, 0.02089974470436573),
    "t3p5": (3, 3.5, 6, 24, 2, 1, 4, 21.0, 0.14546477794647217),
    "t4":   (4, 4.0, 8, 32, 2, 1, 4, 28.5, 0.12019883841276169),
    "t5":   (5, 5.0, 8, 32, 3, 4, 7, 114.5, 0.033017490059137344),
}


# ---------------------------------------------------------------- rotation
def fwht(a, block, axis):
    """Orthonormal Sylvester-Hadamard transform of consecutive blocks along an axis (FORMAT.md 7.1)."""
    a = np.moveaxis(a, axis, -1)
    shp = a.shape
    a = np.ascontiguousarray(a, dtype=np.float32).reshape(-1, shp[-1])
    h = 1
    while h < block:
        v = a.reshape(a.shape[0], -1, 2, h)
        x, y = v[:, :, 0, :].copy(), v[:, :, 1, :]
        v[:, :, 0, :] = x + y
        v[:, :, 1, :] = x - y
        h *= 2
    a *= np.float32(1.0 / np.sqrt(block))
    return np.moveaxis(a.reshape(shp), -1, axis)


def pow2_div(n, cap=1 << 30):
    b = 1
    while n % (2 * b) == 0 and 2 * b <= cap:
        b *= 2
    return b


class Rotation:
    """W~ = had_out diag(s_out) W diag(s_in) had_in; rot_in = largest power of two dividing K, rot_out <= 128."""

    def __init__(self, n, k, seed, rot_out=True):
        rng = np.random.default_rng(seed)
        self.bi, self.bo = pow2_div(k), (pow2_div(n, 128) if rot_out else 1)
        self.si = rng.choice(np.array([-1.0, 1.0], np.float32), k)
        self.so = rng.choice(np.array([-1.0, 1.0], np.float32), n) if rot_out else np.ones(n, np.float32)

    def fwd(self, w):
        t = fwht(w * self.si[None, :], self.bi, 1)
        return fwht(t * self.so[:, None], self.bo, 0) if self.bo > 1 else t

    def inv(self, wt):
        t = fwht(wt, self.bo, 0) * self.so[:, None] if self.bo > 1 else wt
        return fwht(t, self.bi, 1) * self.si[None, :]


def row_scale(wt):
    s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1, keepdims=True)).astype(np.float16).astype(np.float32)
    return np.where(s == 0, np.float32(2.0 ** -14), s)           # all-zero rows (FITQ's scale floor)


# ---------------------------------------------------------------- scalar quantizers
def affine_groups(w, bits, clip=False):
    """MLX-style affine per group of 64 inputs of one row; returns the reconstruction."""
    n, k = w.shape
    g = w.reshape(n, k // GROUP, GROUP)
    lo, hi = g.min(axis=2, keepdims=True), g.max(axis=2, keepdims=True)
    levels = (1 << bits) - 1

    def rec(lo, hi):
        s = (hi - lo) / levels
        s = np.where(s == 0, 1.0, s).astype(np.float32)
        return np.clip(np.rint((g - lo) / s), 0, levels) * s + lo

    best = rec(lo, hi)
    if clip:
        err = ((best - g) ** 2).sum(axis=2, keepdims=True)
        mid, half = (hi + lo) / 2, (hi - lo) / 2
        for f in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5):
            r = rec(mid - f * half, mid + f * half)
            e = ((r - g) ** 2).sum(axis=2, keepdims=True)
            best = np.where(e < err, r, best)
            err = np.minimum(e, err)
    return best.reshape(n, k).astype(np.float32)


def uniform_levels(z, bits):
    """Best uniform mid-rise step for the normalized values z (searched on a subsample); returns the level table."""
    sub = z.reshape(-1)[:: max(1, z.size // 400000)]
    n = 1 << bits
    best = None
    for d in np.linspace(0.6, 1.6, 41) * (4.0 / n):
        lv = (np.arange(n) - (n - 1) / 2) * d
        e = ((lv[np.clip(np.rint(sub / d + (n - 1) / 2), 0, n - 1).astype(np.int64)] - sub) ** 2).mean()
        if best is None or e < best[0]:
            best = (e, lv)
    return best[1].astype(np.float32)


def lloyd_levels(z, bits, iters=40):
    sub = np.sort(z.reshape(-1)[:: max(1, z.size // 400000)].astype(np.float64))
    lv = np.quantile(sub, (np.arange(1 << bits) + 0.5) / (1 << bits))
    for _ in range(iters):
        idx = np.searchsorted((lv[1:] + lv[:-1]) / 2, sub)
        lv = np.array([sub[idx == i].mean() if (idx == i).any() else lv[i] for i in range(len(lv))])
    return lv.astype(np.float32)


def nearest(z, lv):
    return lv[np.searchsorted((lv[1:] + lv[:-1]) / 2, z)]


# ---------------------------------------------------------------- FITQ codes
def decode_words(code, ch):
    """Coarse value word of every step from the kS-bit chunks [tiles, 64] (circular window, FORMAT.md 6.1)."""
    mode, _, ks, L = CODES[code][:4]
    n = ch.shape[1]
    win = np.zeros(ch.shape, np.uint64)
    for j in range((L + ks - 1) // ks):
        win |= np.roll(ch, j, axis=1).astype(np.uint64) << np.uint64(ks * j)
    x = (win & np.uint64((1 << L) - 1)).astype(np.uint32)
    ph = np.arange(n) & 3
    if mode <= 2:
        r1 = x * K_SYAV[ph][None, :]
        return (r1 & np.uint32(0x87878787)) * np.uint32(0x11) + r1
    a = x * K0[ph][None, :]
    c = (a & np.uint32(0x0F0F0F0F)) + ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
    if mode >= 4:
        c = c + ((x * K1[ph][None, :]) & np.uint32(0x0F0F0F0F))
    return c


def trellis_tiles(code, tg, beam, widen=4):
    """Encode targets [tiles, 256] (wanted q per weight) and return the decoded q [tiles, 256]."""
    mode, _, ks, L, fb, sc, delta = CODES[code][:7]
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "t.f32"), os.path.join(d, "c.u16")
        np.ascontiguousarray(tg, np.float32).tofile(a)
        r = subprocess.run([ENC, str(mode), str(beam), str(widen), a, b], capture_output=True, text=True, env=cuda_env())
        if r.returncode != 0 or not os.path.exists(b):
            sys.exit(f"trellis_enc failed: {r.stdout[-300:]} {r.stderr[-300:]}")
        ch = np.fromfile(b, np.uint16).reshape(-1, 64)
    assert int(ch.max()) < (1 << ks)
    w = decode_words(code, ch)
    q = np.stack([(w >> np.uint32(8 * v)) & np.uint32(255) for v in range(4)], axis=2).reshape(len(tg), 256).astype(np.float32)
    if fb:
        f = np.clip(np.rint((tg - sc * q) / delta), 0, (1 << fb) - 1)
        q = sc * q + delta * f
    return q


def cuda_env():
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    return env


def to_tiles(wt):
    n, k = wt.shape
    return wt.reshape(n // 16, 16, k // 16, 16).transpose(0, 2, 1, 3).reshape(-1, 256)


def from_tiles(t, n, k):
    return t.reshape(n // 16, k // 16, 16, 16).transpose(0, 2, 1, 3).reshape(n, k)


def trellis_matrix(wt, s, code, beam, unit_mul=1.0):
    """Quantize a rotated matrix with a trellis code; returns the rotated reconstruction."""
    centre, unit = CODES[code][7], CODES[code][8] * unit_mul
    q = trellis_tiles(code, to_tiles(wt / (s * unit) + centre), beam)
    return (from_tiles(q, *wt.shape) - centre) * (s * np.float32(unit))


# ---------------------------------------------------------------- study
def matrices(ck):
    """(class, tensor name) of every quantized matrix, classes as in the engine's packing."""
    out = []
    for i in range(24):
        p = f"layers.{i}."
        if (PRE + p + "linear_attn.A_log") in ck.h:
            out += [("in", p + "linear_attn.in_proj_qkv"), ("in", p + "linear_attn.in_proj_z"), ("out", p + "linear_attn.out_proj")]
        else:
            out += [("qkv", p + f"self_attn.{m}_proj") for m in "qkv"] + [("o", p + "self_attn.o_proj")]
        out += [("gu", p + "mlp.gate_proj"), ("gu", p + "mlp.up_proj"), ("down", p + "mlp.down_proj")]
    return out + [("embed", "embed_tokens")]


def existing_error(ck, name):
    """Estimated relative error of today's 4-bit affine against the unknown original: rounding noise scale^2 / 12."""
    s = ck.raw(name + ".scales").astype(np.float64)
    w = ck.linear(name)
    return float((s * s / 12.0).sum() * GROUP / (w.astype(np.float64) ** 2).sum())


def rel(a, b):
    return float(((a.astype(np.float64) - b) ** 2).sum() / (b.astype(np.float64) ** 2).sum())


def study_sample(model_dir, ntiles, beam):
    ck = Checkpoint(os.path.join(model_dir, "model.safetensors"))
    picks = {"gu": [0, 12, 23], "down": [0, 12, 23], "in": [0, 12, 22], "out": [0, 12, 22], "qkv": [3, 23], "o": [3, 23], "embed": [0]}
    codes = ["t2", "t2p5", "t3", "t3p5", "t4"]
    cols = ["4b now*", "affine3", "affine3c", "affine2c", "rot-u4", "rot-lm4", "rot-u3", "rot-lm3", "rot-u2", "rot-lm2", "in-only u3"] + codes
    print(f"relative squared error (percent of the matrix energy) against the 4-bit reference; trellis codes on {ntiles} random tiles, beam {beam}")
    print("* = estimate of today's own rounding error against the unknown original (scale^2 / 12)")
    print(f"{'matrix':<34}" + "".join(f"{c:>11}" for c in cols))
    acc = {}
    rng = np.random.default_rng(1)
    for cls, name in matrices(ck):
        layer = int(name.split(".")[1]) if name.startswith("layers") else 0
        if layer not in picks[cls] or name.endswith(("k_proj", "v_proj", "up_proj", "in_proj_z")):
            continue
        w = ck.linear(name)
        if cls == "embed":
            w = w[rng.choice(w.shape[0] // 16, 1024, replace=False)[:, None] * 16 + np.arange(16)[None, :]].reshape(-1, w.shape[1])
        n, k = w.shape
        row = [existing_error(ck, name) if cls != "embed" else float("nan")]
        row += [rel(affine_groups(w, 3), w), rel(affine_groups(w, 3, True), w), rel(affine_groups(w, 2, True), w)]
        rot = Rotation(n, k, 7)
        wt = rot.fwd(w)
        s = row_scale(wt)
        z = wt / s
        for b in (4, 3, 2):
            row += [rel(nearest(z, uniform_levels(z, b)) * s, wt), rel(nearest(z, lloyd_levels(z, b)) * s, wt)]
        rot1 = Rotation(n, k, 7, rot_out=False)
        w1 = rot1.fwd(w)
        s1 = row_scale(w1)
        row.append(rel(nearest(w1 / s1, uniform_levels(w1 / s1, 3)) * s1, w1))
        tl = to_tiles(z)
        idx = rng.choice(len(tl), min(ntiles, len(tl)), replace=False)
        for c in codes:
            centre, unit = CODES[c][7], CODES[c][8]
            q = trellis_tiles(c, tl[idx] / unit + centre, beam)
            row.append(rel((q - centre) * unit, tl[idx]))
        print(f"{name:<34}" + "".join(f"{100 * v:>11.3f}" for v in row), flush=True)
        acc.setdefault(cls, []).append(row)
    print()
    for cls, rows in acc.items():
        print(f"{'mean ' + cls:<34}" + "".join(f"{100 * v:>11.3f}" for v in np.mean(rows, axis=0)))
    print(f"{'Gaussian rate-distortion bound':<34}" + "".join(f"{100 * 4.0 ** -b:>11.3f}" if b else f"{'':>11}" for b in (0, 0, 0, 0, 4, 4, 3, 3, 2, 2, 3, 2, 2.5, 3, 3.5, 4)))


def study_beam(model_dir, ntiles):
    ck = Checkpoint(os.path.join(model_dir, "model.safetensors"))
    w = ck.linear("layers.12.mlp.gate_proj")
    wt = Rotation(*w.shape, 7).fwd(w)
    tl = to_tiles(wt / row_scale(wt))
    tl = tl[np.random.default_rng(2).choice(len(tl), ntiles, replace=False)]
    print(f"layers.12.mlp.gate_proj, {ntiles} tiles: relative squared error in percent against beam width (widen 4)")
    beams = [1, 4, 16, 64, 256]
    print(f"{'code':<8}{'bound':>9}" + "".join(f"{'beam ' + str(b):>11}" for b in beams))
    for c in ("t2", "t2p5", "t3", "t3p5", "t4", "t5"):
        centre, unit, bits = CODES[c][7], CODES[c][8], CODES[c][1]
        out = []
        for b in beams:
            if CODES[c][2] == 12 and b > 64:
                out.append(float("nan"))
                continue
            q = trellis_tiles(c, tl / unit + centre, b)
            out.append(rel((q - centre) * unit, tl))
        print(f"{c:<8}{100 * 4.0 ** -bits:>9.3f}" + "".join(f"{100 * v:>11.3f}" for v in out), flush=True)
    print("unit sweep at beam 64 (multiplier on the spec's unit):")
    for c in ("t2", "t3"):
        centre, bits = CODES[c][7], CODES[c][1]
        out = []
        for m in (0.9, 0.95, 1.0, 1.05, 1.1):
            unit = CODES[c][8] * m
            q = trellis_tiles(c, tl / unit + centre, 64)
            out.append(rel((q - centre) * unit, tl))
        print(f"{c:<8}" + "".join(f"  x{m}: {100 * v:.3f}" for m, v in zip((0.9, 0.95, 1.0, 1.05, 1.1), out)), flush=True)


if __name__ == "__main__":
    if sys.argv[2] == "sample":
        study_sample(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 512, int(sys.argv[4]) if len(sys.argv) > 4 else 64)
    else:
        study_beam(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 512)
