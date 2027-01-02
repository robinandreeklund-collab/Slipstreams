"""Study: error feedback between the four lanes of a tile block instead of between whole blocks.

A tile of the container holds rows g and g + 8 and, of every 16 columns, the four columns 4t .. 4t + 3 (lane t): the
512 columns of a block are four interleaved groups of 128 columns, and every group is coded by tiles of its own.
The coder only has to pick the columns of ONE lane jointly. So the feedback of stream_pack.py can run four times as
fine, in the column order (block, lane): code lane 0 of the block, push its output error into lanes 1..3 and all
later blocks, code lane 1, and so on. The file format and the kernel are untouched; only the targets change.
This is also the only feedback a matrix of K = 512 can get (the expert down-projections of Qwen4 are one block).

  python tools/stream_lane.py <float model dir> <H dir> <code> <matrix> [columns] [test H dir] [dampings]

Prints weight and output error of plain coding, feedback between blocks, and feedback between lanes.
[columns] cuts the matrix to its first columns (512: a single block; 0: all). With [test H dir] the output error is
also measured with statistics of text the coding has not seen, which is the number that counts; [dampings] is a
comma list (default 0.01).
"""
import os
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
sys.path.insert(0, HERE)
import pack_q  # noqa: E402
import qformat as qf  # noqa: E402
from stream_pack import LANE_COLS, SITE, TILE_COLS, code_tiles, lane_columns, lane_from_steps, lane_to_steps, rotated_stats  # noqa: E402

def feedback(code, T0, Hd, width, beam, tmp):
    """Targets T0 [N, K] in code steps -> the values the engine will see, coding `width` columns at a time."""
    n, k = T0.shape
    order = lane_columns(k) if width == LANE_COLS else np.arange(k)
    U = np.linalg.cholesky(np.linalg.inv(Hd[np.ix_(order, order)])).T
    work = T0[:, order].copy()
    seen = np.empty_like(work)
    for a in range(0, k, width):
        b = a + width
        tg = np.ascontiguousarray(work[:, a:b], np.float32)
        if width == LANE_COLS:
            seen[:, a:b] = lane_from_steps(code_tiles(code, lane_to_steps(tg), beam, tmp)[1], n)
        else:
            seen[:, a:b] = qf.from_steps(code_tiles(code, qf.to_steps(tg), beam, tmp)[1], n, width)
        if b < k:
            e = np.linalg.solve(U[a:b, a:b].T, (work[:, a:b] - seen[:, a:b]).T).T
            work[:, b:] -= e @ U[a:b, b:]
    out = np.empty_like(seen)
    out[:, order] = seen
    return out


def load(fdir, hdir, code, name, cols=0, damp=0.01):
    """-> rotated weights wt [N, K], their statistics Ht, the damped Hd, targets T0 in code steps, step size per row."""
    fl = pack_q.source(fdir)
    parts, weave = next((p, w) for n, p, w in pack_q.matrices(fl) if n == name)
    w = np.concatenate([fl.get(p + ".weight") for p in parts], axis=0)
    if weave:
        half = len(w) // 2
        w = np.ascontiguousarray(np.stack([w[:half], w[half:]], axis=1).reshape(w.shape))
    k = w.shape[1]
    centre, unit = qf.CODES[code][4:6]
    block = qf.block_of(k)
    sg = np.random.default_rng(zlib.crc32(name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
    wt = (qf.fwht(np.ascontiguousarray(w * sg[None, :]), block) * np.float32(1.0 / np.sqrt(block))).astype(np.float64)
    n_tok = int(open(os.path.join(hdir, "count.txt")).read().split()[0])
    rfile = os.path.join(hdir, name + ".rot.npy")
    hfile = os.path.join(hdir, f"{name.split('.')[0]}.{SITE[name.split('.')[-1]]}.npy")
    Ht = np.load(rfile).astype(np.float64) / n_tok if os.path.exists(rfile) else rotated_stats(hfile, n_tok, sg, block)
    if cols:
        wt, Ht = np.ascontiguousarray(wt[:, :cols]), np.ascontiguousarray(Ht[:cols, :cols])
    su = (np.sqrt((wt ** 2).mean(axis=1)) * unit)[:, None]
    Hd = Ht + damp * np.mean(np.diag(Ht)) * np.eye(len(Ht))
    return wt, Ht, Hd, wt / su + centre, su


def main():
    fdir, hdir, code, name = sys.argv[1:5]
    cols = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    test = sys.argv[6] if len(sys.argv) > 6 else None           # statistics of other text: the honest score
    damps = [float(v) for v in sys.argv[7].split(",")] if len(sys.argv) > 7 else [0.01]
    wt, Ht, _, T0, su = load(fdir, hdir, code, name, cols)
    Hx = load(fdir, test, code, name, cols)[1] if test else None
    n, k = wt.shape
    ref = float(((wt @ Ht) * wt).sum())
    refx = float(((wt @ Hx) * wt).sum()) if test else 0.0
    print(f"{name} [{n} x {k}] {code}, statistics from {open(os.path.join(hdir, 'count.txt')).read().split()[0]} positions", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        runs = [("plain", None, TILE_COLS)] + [(f"{w}, damping {d:g}", d, wd) for d in damps
                                               for w, wd in (("between blocks", TILE_COLS), ("between lanes", LANE_COLS))]
        for label, damp, width in runs:
            t0 = time.time()
            H = np.eye(k) if damp is None else Ht + damp * np.mean(np.diag(Ht)) * np.eye(k)
            d = (feedback(code, T0, H, width, 64, tmp) - T0) * su
            other = f"   on other text {100 * ((d @ Hx) * d).sum() / refx:6.3f} %" if test else ""
            print(f"{label:<30} weight error {100 * (d ** 2).sum() / (wt ** 2).sum():6.3f} %   "
                  f"output error {100 * ((d @ Ht) * d).sum() / ref:6.3f} %{other}   {time.time() - t0:5.0f} s", flush=True)


if __name__ == "__main__":
    main()
