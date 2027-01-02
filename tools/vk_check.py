"""The Vulkan product kernel on the matrices of a weight file, against the reference's own product (tools/q4_ref.py).

    python tools/vk_check.py <vk-probe.exe> <packed dir> <tag> [matrices, default one of each kind]

The reference decodes the tiles with engine/qformat.py. Every value has to be equal to the last bit.
Matrices wider than one rotation block (4,096 columns) are left out: their vector is written by a kernel of its own.
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
import q4_ref
import qformat


class Packed(q4_ref.QModel):
    """The packed products alone, without the float checkpoint."""

    def __init__(self, packed, tag):
        self.qf, self.qt, self.qcache = qformat, {}, {}
        for line in open(os.path.join(packed, f"q-{tag}.txt")):
            name, off, size = line.split()
            self.qt[name] = (int(off), int(size))
        self.qb = np.memmap(os.path.join(packed, f"q-{tag}.bin"), dtype=np.uint8, mode="r")


def main():
    exe, packed, tag = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    m = Packed(packed, tag)
    names = sys.argv[4:]
    if not names:
        seen = set()
        for n in (k[:-2] for k in m.qt if k.endswith(".Q")):
            kind = re.sub(r"^L\d+\.", "", n)
            if kind not in seen:
                seen.add(kind)
                names.append(n)
    rng, bad = np.random.default_rng(1), 0
    with tempfile.TemporaryDirectory() as d:
        for name in names:
            n, k = m.qt[name + ".R"][1] // 4, m.qt[name + ".G"][1] // 4
            if qformat.block_of(k) != k:
                print(f"  {name:10s} {n:7d} x {k}: left out")
                continue
            code = {"t3p5": 3, "t4": 4}[qformat.code_of_size(m.qt[name + ".Q"][1], n, k)]
            rows = min(n, 8192)                                  # the first rows are enough: an expert is a range of rows
            x = rng.standard_normal(k).astype(np.float32)
            x.tofile(os.path.join(d, "x.bin"))
            r = subprocess.run([exe, "--matrix", os.path.join(packed, f"q-{tag}.bin"), *(str(m.qt[f"{name}.{p}"][0]) for p in "QRG"),
                                str(rows), str(k), str(code), os.path.join(d, "x.bin"), os.path.join(d, "y.bin")])
            if r.returncode:
                sys.exit(f"{exe} gave {r.returncode} on {name}")
            y, ref = np.fromfile(os.path.join(d, "y.bin"), np.float32), m.qlin(name, torch.from_numpy(x), 0, rows).numpy()
            off = int((y.view(np.int32) != ref.view(np.int32)).sum())
            bad += off
            print(f"  {name:10s} {n:7d} x {k}: {rows} rows, {off} differ, norm {np.linalg.norm(ref):.4f}")
    print("all equal" if not bad else f"{bad} values differ")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
