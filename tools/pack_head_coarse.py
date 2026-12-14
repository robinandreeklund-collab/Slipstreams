"""Writes a coarse copy of the output layer next to a packed directory: n Lloyd-Max levels a weight (n = 4 is two
bits, n = 2 is one), one scale a row, in the engine's own tensor-core fragment order.

  python tools/pack_head_coarse.py <float model dir> <packed dir> [levels]

The engine reads the coarse copy over every row of the output layer, keeps the sixteen-row groups whose best coarse
logit is highest, and recomputes those rows from the exact head. The copy therefore has to see the same input as the
exact head: the rotation here is the one engine/pack_q.py applies (the signs come from the matrix name), and the row
scale is the same root mean square. Writes <packed dir>/chead-<n>.bin.
"""
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import pack_q as pq  # noqa: E402
import qformat as qf  # noqa: E402

MAGIC = 0x3144_4843          # "CHD1"
CEN = 128                    # the centre of the unsigned byte the tensor core multiplies


def lloyd(z, n, iters=40):
    """n levels on a sample of the rotated, row-scaled weights (Lloyd-Max, the same as tools/stream_head2.py)."""
    sub = np.sort(z.reshape(-1)[:: max(1, z.size // 400000)].astype(np.float64))
    lv = np.quantile(sub, (np.arange(n) + 0.5) / n)
    for _ in range(iters):
        idx = np.searchsorted((lv[1:] + lv[:-1]) / 2, sub)
        lv = np.array([sub[idx == i].mean() if (idx == i).any() else lv[i] for i in range(n)])
    return lv


def fragment_order():
    """Where each code goes: a lane's word holds two rows x eight columns, in the order the m16n8k32 A operand wants.

    A lane is (g = lane / 4, tau = lane % 4), and the operand it holds is rows g and g + 8 at four columns, twice.
    The engine's activation order (see emit_q) puts column 32 f + 16 h + 4 tau + e of a block of 64 in byte
    16 tau + 8 f + 4 h + e, and the product reads a lane's bytes 16 tau + 8 f + 0 .. 7 for half f, so the column of
    the operand's register i, byte j is q * 64 + 32 f + 16 (i / 2) + 4 tau + j.
    """
    t = np.arange(32)
    i = np.arange(4)
    row = (t[:, None] // 4 + 8 * (i[None, :] % 2))                                  # [32, 4]
    kk = (4 * (t[:, None] % 4) + 16 * (i[None, :] // 2))[None, :, :, None] \
        + 32 * np.arange(2)[:, None, None, None] + np.arange(4)[None, None, None, :]  # [2, 32, 4, 4]
    return row, kk


def main():
    fdir, pdir = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    fl = pq.Float(fdir)
    name, parts, _ = next(m for m in pq.matrices(fl) if m[0] == "head")
    w = np.concatenate([fl.get(p + ".weight") for p in parts], axis=0)
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0, (N, K)
    block = qf.block_of(K)
    sg = np.random.default_rng(zlib.crc32(name.encode())).choice(np.array([-1.0, 1.0], np.float32), K)

    rot = lambda r0, r1: qf.fwht(np.ascontiguousarray(w[r0:r1] * sg[None, :]), block) * np.float32(1.0 / np.sqrt(block))
    sample = rot(0, min(N, 8192))
    ss = np.sqrt((sample.astype(np.float64) ** 2).mean(axis=1))
    lv = lloyd(sample / np.where(ss == 0, 1e-6, ss)[:, None].astype(np.float32), n)
    q8 = np.rint(lv * 127.0 / np.abs(lv).max()).astype(np.int32)                    # the levels as bytes around CEN
    unit = float(np.abs(lv).max() / 127.0)
    print(f"{name} [{N} x {K}] block {block}, {n} levels {np.round(lv, 4).tolist()} -> bytes {q8.tolist()}")

    bits = {2: 1, 4: 2}[n]
    row_idx, kk_idx = fragment_order()
    mid = ((q8[1:] + q8[:-1]) / 2.0).astype(np.float32)                             # cuts between the level bytes
    words, srow, err, en = [], [], 0.0, 0.0
    step = max(16, (1 << 24) // K // 16 * 16)
    for r0 in range(0, N, step):
        wt = rot(r0, min(N, r0 + step))
        s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
        s = np.where(s == 0, np.float32(2.0 ** -14), s)
        z = wt / (s[:, None] * np.float32(unit))                                    # in byte units around zero
        c = np.searchsorted(mid, z.reshape(-1)).reshape(z.shape).astype(np.uint8)   # the level index a weight rounds to
        d = (q8.astype(np.float32)[c] * (s[:, None] * np.float32(unit)) - wt).astype(np.float64)   # error against the rotated weights
        err += float((d ** 2).sum())
        en += float((wt.astype(np.float64) ** 2).sum())
        g = c.reshape(-1, 16, K // 64, 64).transpose(0, 2, 1, 3)                    # [group, column block, row, column]
        f = g[:, :, row_idx[None, :, :, None], kk_idx]                              # [group, block, f, lane, byte, code]
        if bits == 2:                                                               # a word a half: four codes a byte
            b = (f.astype(np.uint32) << (2 * np.arange(4, dtype=np.uint32))).sum(axis=-1, dtype=np.uint32)
            words.append((b << (8 * np.arange(4, dtype=np.uint32))).sum(axis=-1, dtype=np.uint32).ravel())
        else:                                                                       # one bit: both halves in a word
            sh = (16 * np.arange(2)[:, None, None, None] + 4 * np.arange(4)[None, None, :, None]
                  + np.arange(4)[None, None, None, :]).astype(np.uint32)            # [f, lane, byte, code] -> bit
            words.append((f.astype(np.uint32) << sh).sum(axis=(2, 4, 5), dtype=np.uint32).ravel())
        srow.append(s * np.float32(unit / np.sqrt(block)))      # the engine's rotation of the input is unnormalized
        print(f"  rows {r0 + len(s)} / {N}", end="\r", flush=True)
    out = os.path.join(pdir, f"chead-{n}.bin")
    with open(out, "wb") as fo:
        np.array([MAGIC, N, K, n, CEN], dtype=np.int32).tofile(fo)
        (q8 + CEN).astype(np.uint8).tofile(fo)
        np.concatenate(srow).tofile(fo)
        np.concatenate(words).tofile(fo)
    print(f"\n{out}: {os.path.getsize(out) / 1e6:.1f} MB, weight error {100 * err / en:.2f} % of the energy")


main()
