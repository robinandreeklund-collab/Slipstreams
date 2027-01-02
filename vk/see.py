"""The image encoder beside vk/serve.py: a process of its own, so that only it needs PyTorch, Pillow and safetensors.

    python vk/see.py --weights <folder with config.json, preprocessor_config.json and the visual tensors> [--edge 1920] [--device cpu]

Reads from stdin a length (uint32) and that many bytes of a data URI, and answers on stdout with the merged height and width (two uint32, zeros
if the image cannot be used) and then the rows, 2048 floats each. The end of stdin ends it.
"""
import argparse
import hashlib
import os
import struct
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "engine"))
from vision_q4 import encode  # noqa: E402
from vision_server import decode  # noqa: E402

LONGEST, ROWS, DIM, KEPT = 5592500, 4096, 2048, 24


def exactly(f, n):
    b = f.read(n)
    if len(b) != n:
        sys.exit(0)
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--edge", type=int, default=1920, help="longest side; larger images are made smaller first")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    reader, writer = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                            # what a library prints must not land among the rows
    seen = OrderedDict()                                     # a conversation sends its images again every time
    writer.write(b"seer"); writer.flush()
    while True:
        n, = struct.unpack("<I", exactly(reader, 4))
        if not 0 < n <= LONGEST:
            sys.exit("a request of an impossible length")
        uri = exactly(reader, n)
        key = hashlib.sha256(uri).digest()
        if key not in seen:
            t0 = time.perf_counter()
            try:
                rows, h, w = encode(a.weights, decode(uri, a.edge), a.device)
                if a.device != "cpu":
                    torch.cuda.empty_cache()                 # the engine beside it needs the memory
                if not 0 < h * w <= ROWS or tuple(rows.shape) != (h * w, DIM) or not torch.isfinite(rows).all():
                    raise ValueError("unexpected rows")
                seen[key] = struct.pack("<II", h, w) + rows.numpy().astype("<f4", copy=False).tobytes()
                print("[see] %d x %d rows in %.1f s" % (h, w, time.perf_counter() - t0), file=sys.stderr, flush=True)
            except Exception as e:
                print("[see] image refused: %s: %s" % (type(e).__name__, e), file=sys.stderr, flush=True)
                writer.write(bytes(8)); writer.flush()
                continue
            while len(seen) > KEPT:
                seen.popitem(last=False)
        seen.move_to_end(key)
        writer.write(seen[key]); writer.flush()


if __name__ == "__main__":
    main()
