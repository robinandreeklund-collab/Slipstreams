"""Splice two packed files of the same model into a new one, matrix by matrix.

Every matrix is coded on its own (the feedback of stream_pack.py stays inside a matrix), so a file that takes some
matrices from one pack and the rest from another is exactly what packing with that mix of codes would have given.
That makes the sensitivity of a group cheap to measure: no encoder run, only a copy and an evaluation.

  python tools/stream_mix.py <packed dir> <new tag> <base tag> <other tag> <selector> [<selector>...]

A matrix is taken from <other tag> when a selector matches it, otherwise from <base tag>. Selectors:
  out, o, in, qkv, gu, down, head     matrices with that last name part (Qwen4: egu, edown, sgu, sdown, mix, kv)
  L8-15                               every matrix of layers 8..15
  L8-15.gu                            both conditions

The unit is a whole matrix: the engine reads a matrix's code from the size of its tile data, so the experts of one
Qwen4 layer (one matrix L<i>.egu, one L<i>.edown) all carry the same code. Bits per expert would need the code per
row range in the file.
"""
import os
import re
import sys

ALIGN = 256


def manifest(path):
    out = {}
    for line in open(path):
        name, off, size = line.split()
        out[name] = (int(off), int(size))
    return out


def chosen(matrix, selectors):
    m = re.fullmatch(r"L(\d+)\.(?:\w+\.)?(\w+)", matrix)            # L3.out, and Qwen4's L3.a.mix
    layer, kind = (int(m.group(1)), m.group(2)) if m else (-1, matrix.rsplit(".", 1)[-1])
    for s in selectors:
        r = re.fullmatch(r"L(\d+)-(\d+)(?:\.(\w+))?", s)
        if r:
            if int(r.group(1)) <= layer <= int(r.group(2)) and r.group(3) in (None, kind):
                return True
        elif s == kind:
            return True
    return False


def main():
    pdir, new, base, other = sys.argv[1:5]
    selectors = sys.argv[5:]
    mb, mo = (manifest(os.path.join(pdir, f"q-{t}.txt")) for t in (base, other))
    assert list(mb) == list(mo), "the two packs hold different matrices"
    fb, fo = (open(os.path.join(pdir, f"q-{t}.bin"), "rb") for t in (base, other))
    taken = 0
    with open(os.path.join(pdir, f"q-{new}.bin"), "wb") as blob, open(os.path.join(pdir, f"q-{new}.txt"), "w") as txt:
        for name in mb:
            use_other = chosen(name.rsplit(".", 1)[0], selectors)
            src, (off, size) = (fo, mo[name]) if use_other else (fb, mb[name])
            taken += use_other and name.endswith(".Q")
            blob.write(b"\0" * ((-blob.tell()) % ALIGN))
            txt.write(f"{name} {blob.tell()} {size}\n")
            src.seek(off)
            left = size
            while left:
                chunk = src.read(min(left, 1 << 26))
                assert chunk, name
                blob.write(chunk)
                left -= len(chunk)
        total = blob.tell()
    print(f"{new}: {taken} of {len(mb) // 3} matrices from {other}, the rest from {base}; {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
