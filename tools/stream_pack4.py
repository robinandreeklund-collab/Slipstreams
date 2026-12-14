"""Calibrated packing of Qwen4-35B-A3B: the tile file of engine/pack_q4.py (q-<tag>.bin / .txt, read unchanged by
the engine and tools/q4_ref.py --q), coded against the OUTPUT error of every product instead of the weight error.

  python tools/stream_pack4.py <model dir> <packed dir> <tag> <calib dir> [codes]
         [--beam 64] [--layers n] [--prior 256] [--damp 0.01] [--experts 32] [--only name,name]

<calib dir> is what tools/stream_calib4.py collect (model basis) or tools/stream_calib4e.py collect (the engine's
own inputs, already rotated; marked by rotated.txt) wrote. codes as in pack_q4.py ("t3p5,edown=t4,head=t4").
The dense file (q4-dense.bin) is not written here: run pack_q4.py --only dense for it.

Method, per matrix (tools/stream_pack.py has the derivation): the columns are coded 128 at a time (one lane of a
512-column block: the columns one tile holds), and after each group the error the engine will see is pushed into
the columns not yet coded through the statistics H = E[x x^T] of the matrix's input.

What is new for this model is the experts. L<i>.egu and L<i>.edown are 256 matrices each, and an expert only ever
multiplies the positions routed to it, so every expert gets statistics of its own, built from its rows of the
collected inputs (L<i>.x with L<i>.route for gate/up, L<i>.act for down). An expert that was chosen at n positions
has a thin estimate, so it is blended with the statistics of the whole layer as if the layer had been seen at
--prior further positions:   H_e = (sum over its positions + prior * H_layer) / (n + prior).
An expert never chosen in the calibration text is thus coded with the layer's statistics, never blindly.
The down-projections are one block wide (K = 512): feedback between the four lanes is all the feedback they can
get, and they get it.

Too little calibration text hurts: with fewer positions than columns the statistics describe the calibration text
and not the model. Tiny random test model (K = 512), KL against the float pass on other tokens: plain t4 0.792;
calibrated with 288 positions 1.018; calibrated with 3,072 positions 0.721.

Coded without statistics, as pack_q4.py does: the residual mixers (L<i>.a.mix, .m.mix, mixer.mix) and the head.
A rerun continues after the last complete matrix.
"""
import argparse
import json
import os
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
sys.path.insert(0, HERE)
import pack_q4  # noqa: E402
import qformat as qf  # noqa: E402
from stream_pack import LANE_COLS, lane_columns, lane_from_steps, lane_to_steps  # noqa: E402


def code_tiles(code, tg, beam, tmp):
    """Targets [tiles, 64, 4] -> (words [tiles, W], values the engine will see [tiles, 64, 4])."""
    ch = pack_q4.encode(code, tg, beam, tmp)
    c = qf.coarse_values(code, ch).astype(np.float32)
    f = np.clip(np.rint((tg - c) / 4.0), 0, 3) if qf.FINE[code] else np.zeros_like(c)
    wd = qf.pack_words(code, ch, f.astype(np.uint8))
    q = qf.unpack_words(code, wd)
    assert np.array_equal(q, c + 4.0 * f)
    return wd, q


def rotate_rows(x, sg, block):
    """x~ = Had diag(sign) x / sqrt(b) for every row: the vector the engine feeds the tiles."""
    return qf.fwht(np.ascontiguousarray(x * sg[None, :], np.float32), block) * np.float32(1.0 / np.sqrt(block))


def rotate_stats(h, sg, block):
    """H~ = Had diag(sign) H diag(sign) Had / b."""
    h = qf.fwht(np.ascontiguousarray(h.astype(np.float32) * sg[None, :] * sg[:, None]), block)
    return qf.fwht(np.ascontiguousarray(h.T), block).astype(np.float64) / block


def factor(h, damp, order):
    """U with inverse(H + damping) = U^T U, in the order the columns are coded."""
    hd = h[np.ix_(order, order)] + damp * np.mean(np.diag(h)) * np.eye(len(h))
    return np.linalg.cholesky(np.linalg.inv(hd)).T


def code_rows(code, wt, groups, beam, tmp):
    """Rotated weights wt [n, K]; groups = [(row0, row1, U, H~)] covering all rows, every group with its own statistics.
    -> tile words in file order, row scales, squared weight error, squared weights, output error, output energy."""
    n, k = wt.shape
    centre, unit = qf.CODES[code][4:6]
    order = lane_columns(k)
    s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
    s = np.where(s == 0, np.float32(2.0 ** -14), s)
    su = s[:, None] * np.float32(unit)
    work = wt.astype(np.float64)[:, order]
    got = np.empty((n, k), np.float32)
    wds = []
    for a in range(0, k, LANE_COLS):
        b = a + LANE_COLS
        tg = np.ascontiguousarray((work[:, a:b] / su + centre).astype(np.float32))
        wd, q = code_tiles(code, lane_to_steps(tg), beam, tmp)
        got[:, a:b] = (lane_from_steps(q, n) - np.float32(centre)) * su
        wds.append(wd.reshape(n // 16, 8, 1, -1))
        if b < k:
            for r0, r1, U, _ in groups:
                e = np.linalg.solve(U[a:b, a:b].T, (work[r0:r1, a:b] - got[r0:r1, a:b]).T).T
                work[r0:r1, b:] -= e @ U[a:b, b:]
    del work
    seen = np.empty_like(wt)
    seen[:, order] = got
    wds = [np.concatenate(wds[j:j + 4], axis=2) for j in range(0, len(wds), 4)]       # [kt] of (row set, g, t, W)
    wd = np.ascontiguousarray(np.stack(wds, axis=1)).reshape(-1, wds[0].shape[-1])    # (row set, kt, g, t)
    assert np.array_equal((qf.from_steps(qf.unpack_words(code, wd), n, k) - np.float32(centre)) * su, seen)
    d = (seen - wt).astype(np.float64)
    w64 = wt.astype(np.float64)
    oe = on = 0.0
    for r0, r1, _, h in groups:
        oe += float(((d[r0:r1] @ h) * d[r0:r1]).sum())
        on += float(((w64[r0:r1] @ h) * w64[r0:r1]).sum())
    return qf.tile_bytes(wd), s * np.float32(unit / np.sqrt(qf.block_of(k))), float((d ** 2).sum()), float((w64 ** 2).sum()), oe, on


def code_plain(code, wt, beam, tmp):
    n, k = wt.shape
    centre, unit = qf.CODES[code][4:6]
    s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
    s = np.where(s == 0, np.float32(2.0 ** -14), s)
    wd, q = code_tiles(code, qf.to_steps(wt / (s[:, None] * np.float32(unit)) + np.float32(centre)), beam, tmp)
    d = (qf.from_steps(q, n, k) - np.float32(centre)) * (s[:, None] * np.float32(unit)) - wt
    return qf.tile_bytes(wd), s * np.float32(unit / np.sqrt(qf.block_of(k))), float((d.astype(np.float64) ** 2).sum()), float((wt.astype(np.float64) ** 2).sum())


class Calib:
    def __init__(self, d, cfg):
        self.d, self.cfg = d, cfg
        self.n = int(open(os.path.join(d, "count.txt")).read().split()[0])
        self.rotated = os.path.exists(os.path.join(d, "rotated.txt"))   # tools/stream_calib4e.py: already in the tile basis

    def layer(self, name):
        p = os.path.join(self.d, name + ".npy")
        return np.load(p) / self.n if os.path.exists(p) else None

    def routes(self, i):
        return np.fromfile(os.path.join(self.d, f"L{i}.route.u16"), np.uint16).reshape(self.n, -1)

    def inputs(self, i):
        return np.fromfile(os.path.join(self.d, f"L{i}.x.f16"), np.float16).reshape(self.n, -1).astype(np.float32)

    def acts(self, i):
        return np.fromfile(os.path.join(self.d, f"L{i}.act.f16"), np.float16).reshape(self.n, self.cfg["num_experts_per_tok"], -1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("tag")
    ap.add_argument("calib")
    ap.add_argument("codes", nargs="?")
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--prior", type=float, default=256.0)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--only")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "config.json")))["text_config"]
    ck = pack_q4.Checkpoint(a.model)
    cal = Calib(a.calib, cfg)
    if cal.n < 4 * cfg["hidden_size"]:
        print(f"warning: {cal.n} calibration positions for matrices {cfg['hidden_size']} wide: the statistics will be "
              f"overfitted (on the tiny test model 288 positions for K = 512 made the pack worse than plain coding, "
              f"3072 made it better)", flush=True)
    spec = (a.codes or a.tag).split(",")
    special = dict(e.split("=") for e in spec[1:])
    E = cfg["num_experts"]
    os.makedirs(a.out, exist_ok=True)

    def code_for(name):
        for key in (name, name.rsplit(".", 1)[-1]):
            if key in special:
                return special[key]
        return spec[0]

    mpath, bpath = os.path.join(a.out, f"q-{a.tag}.txt"), os.path.join(a.out, f"q-{a.tag}.bin")
    done, end = set(), 0
    if os.path.exists(mpath) and os.path.exists(bpath):            # continue after the last complete matrix
        lines = [l.split() for l in open(mpath)]
        keep = len(lines) // 3 * 3
        for name, off, size in lines[:keep]:
            done.add(name.rsplit(".", 1)[0])
            end = max(end, int(off) + int(size))
        with open(mpath, "w") as f:
            f.writelines(" ".join(l) + "\n" for l in lines[:keep])
    blob = open(bpath, "r+b" if done else "wb")
    blob.truncate(end)
    blob.seek(end)
    man = open(mpath, "a")

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % pack_q4.ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        man.write(f"{name} {blob.tell()} {len(data)}\n")
        blob.write(data)

    t0 = time.time()
    tot = np.zeros(4)
    only = set(a.only.split(",")) if a.only else None
    with tempfile.TemporaryDirectory() as tmp:
        for name, sign_name, rows in pack_q4.matrices(ck, cfg, a.layers or cfg["num_hidden_layers"]):
            if name in done or (only and name not in only and name.rsplit(".", 1)[-1] not in only):
                continue
            n, k = rows.n, rows.k
            code = code_for(name)
            assert n % 16 == 0 and k % 512 == 0 and rows.unit % 16 == 0, (name, n, k)
            block = qf.block_of(k)
            sg = np.random.default_rng(zlib.crc32(sign_name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
            order = lane_columns(k)
            kind = name.rsplit(".", 1)[-1]
            words, rs = [], []
            acc = np.zeros(4)                                       # weight error, weight energy, output error, output energy
            note = ""

            def rotated(r0, r1):
                return rotate_rows(rows.get(r0, r1), sg, block)

            if kind in ("egu", "edown"):
                i = int(name[1:].split(".")[0])
                route = cal.routes(i)                               # [positions][top k]
                if kind == "egu":
                    x = cal.inputs(i) if cal.rotated else rotate_rows(cal.inputs(i), sg, block)   # the same vector for every expert chosen at a position
                    prior = cal.layer(f"L{i}.gu") if cal.rotated else rotate_stats(cal.layer(f"L{i}.gu"), sg, block)
                    mine = lambda e: x[(route == e).any(axis=1)]    # noqa: E731
                else:
                    act = cal.acts(i)
                    flat = act.reshape(-1, k) if cal.rotated else rotate_rows(act.reshape(-1, k), sg, block)
                    prior = (flat.astype(np.float64).T @ flat.astype(np.float64)) / len(flat)
                    mine = lambda e: flat[(route == e).reshape(-1)]  # noqa: E731
                per = n // E
                seen_n = []
                for e0 in range(0, E, a.experts):
                    e1 = min(E, e0 + a.experts)
                    groups = []
                    for e in range(e0, e1):
                        xe = mine(e).astype(np.float64)
                        seen_n.append(len(xe))
                        h = (xe.T @ xe + a.prior * prior) / (len(xe) + a.prior)
                        groups.append(((e - e0) * per, (e - e0 + 1) * per, factor(h, a.damp, order), h))
                    q, r, *err = code_rows(code, rotated(e0 * per, e1 * per), groups, a.beam, tmp)
                    words.append(q)
                    rs.append(r)
                    acc += err
                note = f"  positions per expert: median {int(np.median(seen_n))}, min {min(seen_n)}, never chosen {seen_n.count(0)}"
            else:
                stat = cal.layer({"sgu": name[:-3] + "gu"}.get(kind, name))
                if stat is not None and kind not in ("mix", "head"):
                    h = stat if cal.rotated else rotate_stats(stat, sg, block)
                    q, r, *err = code_rows(code, rotated(0, n), [(0, n, factor(h, a.damp, order), h)], a.beam, tmp)
                    words.append(q)
                    rs.append(r)
                    acc += err
                else:                                               # no statistics: every weight towards the original
                    step = max(rows.unit, (1 << 25) // k // rows.unit * rows.unit)
                    for r0 in range(0, n, step):
                        q, r, e2, w2 = code_plain(code, rotated(r0, min(n, r0 + step)), a.beam, tmp)
                        words.append(q)
                        rs.append(r)
                        acc[:2] += (e2, w2)
            put(name + ".Q", np.concatenate(words, axis=0))
            put(name + ".R", np.concatenate(rs))
            put(name + ".G", sg)
            blob.flush()
            man.flush()
            os.fsync(blob.fileno())
            os.fsync(man.fileno())
            tot += acc
            oe = f"output error {100 * acc[2] / acc[3]:6.3f} %" if acc[3] else "(no statistics: plain)"
            print(f"{name:<12} {code:<5} [{n:>7} x {k:>5}] weight error {100 * acc[0] / max(acc[1], 1e-30):6.3f} %  {oe}  {time.time() - t0:7.0f} s{note}", flush=True)
    total = blob.tell()
    blob.close()
    man.close()
    if tot[1]:
        print(f"{a.tag} ({','.join(spec)}), beam {a.beam}, prior {a.prior:g}, damping {a.damp:g}: {total / 1e6:.1f} MB, "
              f"weight error of this run {100 * tot[0] / tot[1]:.3f} %", flush=True)


if __name__ == "__main__":
    main()
