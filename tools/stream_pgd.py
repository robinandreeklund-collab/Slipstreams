"""Study: coding a tile block against the OUTPUT error when the columns inside the block cannot be coded one by one.

The trellis coder picks all 512 columns of a tile block jointly, towards a target, in plain squared distance. The
feedback of stream_pack.py therefore only works between blocks; inside a block the coding is blind to the input
statistics, and a matrix with K = 512 (one block: the expert down-projections of Qwen4) gets nothing from it.

Here the block is coded repeatedly. The cost of an error d in block B, given that later blocks will compensate, is
d M d^T with M = inverse(U_BB) inverse(U_BB)^T (inverse(H + damping) = U^T U; for a single block M = H + damping).
One round is a gradient step on that cost followed by the coder as the projection onto what the code can express:
    Z = Y + step * (T - Y) M / lambda_max(M),   Q = code(Z),   Y = Q + momentum * (Q - Q_previous)
The best Q seen (lowest d M d^T) is kept, so a round can never make the block worse than plain coding.

  python tools/stream_pgd.py <float model dir> <H dir> <code> <matrix> [columns] [rounds] [step] [momentum]

Prints the output error of: plain coding, feedback between blocks, and feedback with 1..rounds rounds inside every
block. [columns] cuts the matrix to its first columns (512: a single block, the case feedback cannot help).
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
from stream_pack import SITE, TILE_COLS, code_tiles, rotated_stats  # noqa: E402


def block_rounds(code, T, M, rounds, step, momentum, beam, tmp):
    """T [n][512] targets in code steps, M the block's cost matrix -> list of the best Q after 0..rounds rounds."""
    n = len(T)

    def code_it(z):
        return qf.from_steps(code_tiles(code, qf.to_steps(np.ascontiguousarray(z, np.float32)), beam, tmp)[1], n, TILE_COLS).astype(np.float64)

    def cost(q):
        d = T - q
        return ((d @ M) * d).sum(axis=1)                       # per row: rows are independent

    lam = float(np.linalg.eigvalsh(M)[-1])
    G = M * (step / lam)
    q = code_it(T)
    best, best_c = q.copy(), cost(q)
    out = [best.copy()]
    prev = q
    for _ in range(rounds):
        y = q + momentum * (q - prev)
        prev = q
        q = code_it(y + (T - y) @ G)
        c = cost(q)
        better = c < best_c
        best[better], best_c[better] = q[better], c[better]
        out.append(best.copy())
    return out


def main():
    fdir, hdir, code, name = sys.argv[1:5]
    cols = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    step = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    momentum = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0
    beam, damp = 64, 0.01
    fl = pack_q.source(fdir)
    parts, weave = next((p, w) for n, p, w in pack_q.matrices(fl) if n == name)
    w = np.concatenate([fl.get(p + ".weight") for p in parts], axis=0)
    if weave:
        half = len(w) // 2
        w = np.ascontiguousarray(np.stack([w[:half], w[half:]], axis=1).reshape(w.shape))
    n, k = w.shape
    centre, unit = qf.CODES[code][4:6]
    block = qf.block_of(k)
    sg = np.random.default_rng(zlib.crc32(name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
    wt = qf.fwht(np.ascontiguousarray(w * sg[None, :]), block) * np.float32(1.0 / np.sqrt(block))
    n_tok = int(open(os.path.join(hdir, "count.txt")).read().split()[0])
    rfile = os.path.join(hdir, name + ".rot.npy")
    hfile = os.path.join(hdir, f"{name.split('.')[0]}.{SITE[name.split('.')[-1]]}.npy")
    Ht = np.load(rfile).astype(np.float64) / n_tok if os.path.exists(rfile) else rotated_stats(hfile, n_tok, sg, block)
    if cols:
        k = cols
        wt, Ht = np.ascontiguousarray(wt[:, :k]), np.ascontiguousarray(Ht[:k, :k])
    s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1))
    su = (s * unit)[:, None]
    T0 = wt.astype(np.float64) / su + centre                    # targets in code steps
    Hd = Ht + damp * np.mean(np.diag(Ht)) * np.eye(k)
    U = np.linalg.cholesky(np.linalg.inv(Hd)).T
    ref = float((((wt.astype(np.float64)) @ Ht) * wt).sum())

    def report(label, q, t0):
        d = (q - T0) * su
        print(f"{label:<34} weight error {100 * (d ** 2).sum() / (wt.astype(np.float64) ** 2).sum():6.3f} %   "
              f"output error {100 * ((d @ Ht) * d).sum() / ref:6.3f} %   {time.time() - t0:5.0f} s", flush=True)

    print(f"{name} [{n} x {k}] {code}, step {step}, momentum {momentum}, cond(H + damping) {np.linalg.cond(Hd):.0f}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.time()
        q = np.concatenate([block_rounds(code, T0[:, a:a + TILE_COLS], np.eye(TILE_COLS), 0, 1, 0, beam, tmp)[0]
                            for a in range(0, k, TILE_COLS)], axis=1)
        report("plain", q, t0)
        t0 = time.time()
        work = [T0.copy() for _ in range(rounds + 1)]           # one feedback chain per number of rounds
        seen = [np.empty_like(T0) for _ in range(rounds + 1)]
        for a in range(0, k, TILE_COLS):
            b = a + TILE_COLS
            iu = np.linalg.inv(U[a:b, a:b])
            M = iu @ iu.T
            for r in sorted({0, 1, 2, 4, rounds} & set(range(rounds + 1))):
                seen[r][:, a:b] = block_rounds(code, work[r][:, a:b], M, r, step, momentum, beam, tmp)[r]
                if b < k:
                    work[r][:, b:] -= ((work[r][:, a:b] - seen[r][:, a:b]) @ iu) @ U[a:b, b:]
        for r in sorted({0, 1, 2, 4, rounds} & set(range(rounds + 1))):
            report("feedback between blocks" if r == 0 else f"feedback + {r} rounds in the block", seen[r], t0)


if __name__ == "__main__":
    main()
