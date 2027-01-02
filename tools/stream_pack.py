"""Trellis packing with error feedback: the same files as engine/pack_q.py (q-<tag>.bin / .txt, read unchanged by the
engine and tools/q_eval.py), but every 512-column tile block is coded so that the layer's OUTPUT error is small.

pack_q.py rounds every weight towards the original. Here, after the tiles of columns kt*512 .. kt*512+511 are coded,
the error the engine will see in them (decoded exactly as the engine decodes) is pushed into the not yet coded
columns through the input statistics H = E[x x^T] of that matrix (tools/stream_calib.py collect):
    W~[:, later] -= (error U_bb^-1) U[b, later],   inverse(H~ + damping) = U^T U, U upper triangular
The tiles hold W~ = W diag(sign) Had / sqrt(b) and the engine feeds them x~ = Had diag(sign) x / sqrt(b), so the
statistics are rotated the same way: H~ = Had diag(sign) H diag(sign) Had / b; statistics dumped by the engine
(tools/stream_dump.py, <matrix>.rot.npy) are in that basis already and are preferred. Rows are independent. The head
has no statistics collected and is coded as pack_q.py does.

  python tools/stream_pack.py <float model dir> <packed dir> <tag> <H dir> [beam] [codes] [first n matrices] [damping] [width]

A tile holds rows g, g + 8 and, of every 16 columns, columns 4t .. 4t + 3 (lane t): a 512-column block is four
interleaved groups of 128 columns, each coded by tiles of its own. The coder only picks the columns of one lane
jointly, so the feedback runs between lanes (width 128, the default; tools/stream_lane.py has the comparison):
lane 0 of a block is coded, its error is pushed into lanes 1..3 and all later blocks, and so on. Width 512 is the
earlier feedback between whole blocks. Same file format either way.

An interrupted run leaves q-<tag>.part next to the .bin; the same command then continues after the last finished
matrix (delete the .part file to start over).

codes as in pack_q.py: default code, then exceptions by matrix name or suffix, e.g. "t3p5,out=t4,o=t4,L0.gu=t4".
"""
import os
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import pack_q  # noqa: E402
import qformat as qf  # noqa: E402

SITE = {"in": "attn_in", "qkv": "attn_in", "out": "attn_out", "o": "attn_out", "gu": "mlp_in", "down": "mlp_out"}
TILE_COLS = 512
LANE_COLS = 128                                                   # the columns one tile holds of a 512-column block


def lane_columns(k):
    """Column order (block, lane, position): every 128 in a row are the columns 16 j + 4 t + v of lane t of one block."""
    kt, t, j, v = np.meshgrid(np.arange(k // TILE_COLS), np.arange(4), np.arange(32), np.arange(4), indexing="ij")
    return (kt * TILE_COLS + 16 * j + 4 * t + v).reshape(-1)


def lane_to_steps(a):
    """[N, 128] (the columns of one lane, ascending) -> [N / 2, 64, 4], tiles in the order (row set, g)."""
    return a.reshape(len(a) // 16, 2, 8, 8, 2, 2, 4).transpose(0, 2, 3, 4, 5, 1, 6).reshape(-1, 64, 4)


def lane_from_steps(s, n):
    return s.reshape(n // 16, 8, 8, 2, 2, 2, 4).transpose(0, 5, 1, 2, 3, 4, 6).reshape(n, LANE_COLS)


def code_tiles(code, tg, beam, tmp):
    """Targets [tiles, 64, 4] -> (words [tiles, W], values the engine will see [tiles, 64, 4])."""
    ch = pack_q.encode(code, tg, beam, tmp)
    c = qf.coarse_values(code, ch).astype(np.float32)
    f = np.clip(np.rint((tg - c) / 4.0), 0, 3) if qf.FINE[code] else np.zeros_like(c)
    wd = qf.pack_words(code, ch, f.astype(np.uint8))
    q = qf.unpack_words(code, wd)
    assert np.array_equal(q, c + 4.0 * f)
    return wd, q


def rotated_stats(hfile, n_tok, sg, block):
    """H~ = Had diag(sign) H diag(sign) Had / b for the engine's rotation of this matrix."""
    h = np.load(hfile).astype(np.float32) / np.float32(n_tok)
    h = qf.fwht(np.ascontiguousarray(h * sg[None, :] * sg[:, None]), block)
    h = qf.fwht(np.ascontiguousarray(h.T), block)
    return h.astype(np.float64) / block


def main():
    fdir, out_dir, tag, hdir = sys.argv[1:5]
    beam = int(sys.argv[5]) if len(sys.argv) > 5 else 64
    spec = (sys.argv[6] if len(sys.argv) > 6 else tag).split(",")
    limit = int(sys.argv[7]) if len(sys.argv) > 7 else 1 << 30
    damp = float(sys.argv[8]) if len(sys.argv) > 8 else 0.01
    width = int(sys.argv[9]) if len(sys.argv) > 9 else LANE_COLS
    assert width in (LANE_COLS, TILE_COLS)
    special = dict(e.split("=") for e in spec[1:])

    def code_for(name):
        for key, c in special.items():
            if name == key or name.endswith("." + key):
                return c
        return spec[0]

    n_tok = int(open(os.path.join(hdir, "count.txt")).read().split()[0])
    fl = pack_q.source(fdir)
    bin_path = os.path.join(out_dir, f"q-{tag}.bin")
    part_path = os.path.join(out_dir, f"q-{tag}.part")           # finished matrices of an interrupted run
    manifest, done = [], set()
    tot_e = tot_w = 0.0
    if os.path.exists(part_path) and os.path.exists(bin_path):
        for line in open(part_path):
            f = line.split()
            if f[0] == "done":
                done.add(f[1])
                tot_e += float(f[2])
                tot_w += float(f[3])
                kept = len(manifest)
            else:
                manifest.append((f[0], int(f[1]), int(f[2])))
        del manifest[kept if done else 0:]
        blob = open(bin_path, "r+b")
        blob.truncate(manifest[-1][1] + manifest[-1][2] if manifest else 0)
        blob.seek(0, 2)
        print(f"resuming after {len(done)} finished matrices", flush=True)
    else:
        blob = open(bin_path, "wb")
    part = open(part_path, "a" if done else "w")

    def finished(name, err, en):
        blob.flush()
        os.fsync(blob.fileno())
        for m in manifest[-3:]:
            part.write(f"{m[0]} {m[1]} {m[2]}\n")
        part.write(f"done {name} {err!r} {en!r}\n")
        part.flush()
        os.fsync(part.fileno())

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % pack_q.ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        manifest.append((name, blob.tell(), len(data)))
        blob.write(data)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for name, parts, weave in pack_q.matrices(fl)[:limit]:
            if name in done:
                continue
            w = np.concatenate([fl.get(p + ".weight") for p in parts], axis=0)
            if weave:
                half = len(w) // 2
                w = np.ascontiguousarray(np.stack([w[:half], w[half:]], axis=1).reshape(w.shape))
            n, k = w.shape
            code = code_for(name)
            centre, unit = qf.CODES[code][4:6]
            assert n % 16 == 0 and k % TILE_COLS == 0, (name, n, k)
            block = qf.block_of(k)
            sg = np.random.default_rng(zlib.crc32(name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
            hfile = os.path.join(hdir, f"{name.split('.')[0]}.{SITE.get(name.split('.')[-1], '')}.npy")
            rfile = os.path.join(hdir, name + ".rot.npy")         # statistics from the engine (tools/stream_dump.py): already rotated
            if not os.path.exists(hfile) and not os.path.exists(rfile):                         # the head: plain rounding in row passes, as pack_q.py
                words, rs = [], []
                err = en = 0.0
                step = max(16, (1 << 25) // k // 16 * 16)
                for r0 in range(0, n, step):
                    wt = qf.fwht(np.ascontiguousarray(w[r0:r0 + step] * sg[None, :]), block) * np.float32(1.0 / np.sqrt(block))
                    s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
                    s = np.where(s == 0, np.float32(2.0 ** -14), s)
                    wd, q = code_tiles(code, qf.to_steps(wt / (s[:, None] * np.float32(unit)) + np.float32(centre)), beam, tmp)
                    d = (qf.from_steps(q, *wt.shape) - np.float32(centre)) * (s[:, None] * np.float32(unit)) - wt
                    err += float((d.astype(np.float64) ** 2).sum())
                    en += float((wt.astype(np.float64) ** 2).sum())
                    words.append(qf.tile_bytes(wd))
                    rs.append(s * np.float32(unit / np.sqrt(block)))
                put(name + ".Q", np.concatenate(words, axis=0))
                put(name + ".R", np.concatenate(rs))
                put(name + ".G", sg)
                finished(name, err, en)
                tot_e += err
                tot_w += en
                print(f"{name:<10} {code:<5} [{n:>6} x {k:>5}] weight error {100 * err / en:.3f} %  (no statistics: plain)  {time.time() - t0:7.0f} s", flush=True)
                continue
            wt = qf.fwht(np.ascontiguousarray(w * sg[None, :]), block) * np.float32(1.0 / np.sqrt(block))
            del w
            s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
            s = np.where(s == 0, np.float32(2.0 ** -14), s)
            su = s[:, None] * np.float32(unit)
            Ht = np.load(rfile).astype(np.float64) / n_tok if os.path.exists(rfile) else rotated_stats(hfile, n_tok, sg, block)
            Hd = Ht + damp * np.mean(np.diag(Ht)) * np.eye(k)
            order = lane_columns(k) if width == LANE_COLS else np.arange(k)     # the order the columns are coded in
            U = np.linalg.cholesky(np.linalg.inv(Hd[np.ix_(order, order)])).T
            work = wt.astype(np.float64)[:, order]
            got = np.empty((n, k), np.float32)                    # what the engine will see, rotated basis, coding order
            wds = []
            for a in range(0, k, width):
                b = a + width
                tg = np.ascontiguousarray((work[:, a:b] / su + centre).astype(np.float32))
                if width == LANE_COLS:                            # the tiles of one lane: (row set, g)
                    wd, q = code_tiles(code, lane_to_steps(tg), beam, tmp)
                    got[:, a:b] = (lane_from_steps(q, n) - np.float32(centre)) * su
                    wds.append(wd.reshape(n // 16, 8, 1, -1))
                else:                                             # all tiles of the block: (row set, g, t)
                    wd, q = code_tiles(code, qf.to_steps(tg), beam, tmp)
                    got[:, a:b] = (qf.from_steps(q, n, TILE_COLS) - np.float32(centre)) * su
                    wds.append(wd.reshape(n // 16, 8, 4, -1))
                if b < k:
                    e = np.linalg.solve(U[a:b, a:b].T, (work[:, a:b] - got[:, a:b]).T).T
                    work[:, b:] -= e @ U[a:b, b:]
            del work
            seen = np.empty_like(wt)
            seen[:, order] = got
            del got
            if width == LANE_COLS:                                # [kt][t] of (row set, g, 1, W) -> (row set, kt, g, t, W)
                wds = [np.concatenate(wds[j:j + 4], axis=2) for j in range(0, len(wds), 4)]
            wd = np.ascontiguousarray(np.stack(wds, axis=1)).reshape(-1, wds[0].shape[-1])     # tile order (row set, kt, g, t)
            assert np.array_equal((qf.from_steps(qf.unpack_words(code, wd), n, k) - np.float32(centre)) * su, seen), name
            d = (seen - wt).astype(np.float64)
            err, en = float((d ** 2).sum()), float((wt.astype(np.float64) ** 2).sum())
            w64 = wt.astype(np.float64)
            oe = float(((d @ Ht) * d).sum() / ((w64 @ Ht) * w64).sum())
            del w64
            put(name + ".Q", qf.tile_bytes(wd))
            put(name + ".R", s * np.float32(unit / np.sqrt(block)))
            put(name + ".G", sg)
            finished(name, err, en)
            tot_e += err
            tot_w += en
            print(f"{name:<10} {code:<5} [{n:>6} x {k:>5}] weight error {100 * err / en:.3f} %  output error {100 * oe:.3f} %  {time.time() - t0:7.0f} s", flush=True)
    total = blob.tell()
    blob.close()
    part.close()
    with open(os.path.join(out_dir, f"q-{tag}.txt"), "w") as f:
        for name, off, size in manifest:
            f.write(f"{name} {off} {size}\n")
    print(f"{tag} ({','.join(spec)}), beam {beam}, feedback over {width} columns at a time, damping {damp}: "
          f"{len(manifest) // 3} matrices, {total / 1e6:.1f} MB, weight error {100 * tot_e / tot_w:.3f} % of the energy")
    os.remove(part_path)


if __name__ == "__main__":
    main()
