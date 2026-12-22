"""Compare projected rows, independently of language generation and the HTTP server."""
import argparse
import base64
import io
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from vision_server import decode


def fixtures():
    yield Image.new("RGB", (280, 224), "red")
    image = Image.new("RGB", (448, 336), "white")
    draw = ImageDraw.Draw(image)
    for i in range(25):
        draw.ellipse((i*15, i*10, i*15+68, i*10+80), fill=(i*8, 230-i*9, 45))
    yield image
    yield Image.new("RGBA", (320, 10), (40, 100, 235, 128))
    yield image.transpose(Image.Transpose.ROTATE_90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("family", choices=["m5", "q4"])
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    uris = []
    for image in fixtures():
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        uris.append(b"data:image/png;base64," + base64.b64encode(buf.getvalue()))
    result = subprocess.run([args.probe, args.family, args.weights], check=True,
                            input=b"\n".join(uris)+b"\n", stdout=subprocess.PIPE,
                            env=dict(os.environ, SLIP_VISION_NO_CACHE="1"))
    data = io.BytesIO(result.stdout)
    encode = __import__("vision_" + args.family).encode
    for uri in uris:
        ref, h, w = encode(args.weights, decode(uri, 448), "cuda", fp32=True)
        if struct.unpack("<II", data.read(8)) != (h, w):
            raise RuntimeError("Grid mismatch")
        expected = ref.numpy().astype(np.float64).ravel()
        actual = np.frombuffer(data.read(4 * expected.size), dtype="<f4")
        error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        print(args.family, h, w, "relative L2", error)
        if not error < 0.001:
            raise RuntimeError("Projection mismatch")
    if data.read(1):
        raise RuntimeError("Unexpected trailing data")


if __name__ == "__main__":
    main()
