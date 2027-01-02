"""Launch a single-slot Slipstream vision build with an isolated local image encoder."""
import argparse
import base64
import io
import hashlib
import json
from collections import OrderedDict
import os
from pathlib import Path
import struct
import subprocess
import sys

MIB = 1024 * 1024
FORMATS = {"data:image/jpeg;base64": "JPEG", "data:image/png;base64": "PNG",
           "data:image/webp;base64": "WEBP"}


def decode(uri, edge):
    from PIL import Image, ImageOps
    prefix, sep, payload = uri.partition(b",")
    fmt = FORMATS.get(prefix.decode("ascii"))
    if not sep or not fmt:
        raise ValueError("Expected an inline JPEG, PNG or WebP")
    data = base64.b64decode(payload, validate=True)
    if not 0 < len(data) <= 4 * MIB:
        raise ValueError("Image too large")
    with Image.open(io.BytesIO(data), formats=[fmt]) as im:
        w, h = im.size
        if w*h > 16000000 or max(w, h) > 32*min(w, h) or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Invalid image dimensions or animated input")
        im = ImageOps.exif_transpose(im)
        im.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, "white")
            im.paste(rgba, mask=rgba.getchannel("A"))
        return im.convert("RGB")


def service(reader, writer, encode, args):
    import torch
    # The browser resends image history. Only reuse projected rows from this
    # process, keyed by complete input bytes, never by the text or marker IDs.
    cache = OrderedDict()
    with reader, writer, torch.inference_mode():
        while True:
            header = reader.read(4)
            if not header:
                return
            size, = struct.unpack("<I", header)
            if not 0 < size <= 5592500:
                return
            uri = reader.read(size)
            if len(uri) != size:
                return
            key = hashlib.sha256(uri).digest()
            if key in cache:
                cache.move_to_end(key)
                writer.write(cache[key])
                writer.flush()
                continue
            try:
                image = decode(uri, args.edge)
                rows, h, w = encode(args.weights, image, args.device)
                dim = 2048 if args.family == "q4" else 3072
                if not (0 < h*w <= 1024 and rows.shape == (h*w, dim)):
                    raise ValueError("Unexpected feature layout")
                rows = rows.detach().cpu().float().contiguous()
                if not torch.isfinite(rows).all():
                    raise ValueError("Non-finite features")
                output = struct.pack("<II", h, w) + rows.numpy().astype("<f4", copy=False).tobytes()
                if not args.no_cache:
                    cache[key] = output
                    if len(cache) > 4:
                        cache.popitem(last=False)
                if args.device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                print("[vision] rejected image:", type(exc).__name__, file=sys.stderr, flush=True)
                output = bytes(8)
            writer.write(output)
            writer.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["q4", "m5"], required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Original model directory")
    parser.add_argument("--edge", type=int, default=448, help="Maximum input edge before model preprocessing")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--no-cache", action="store_true", help="Do not retain projected image features")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command or not 224 <= args.edge <= 896 or not 1 <= args.threads <= 64:
        parser.error("Provide -- server.exe ... and use an edge of 224..896 and 1..64 threads")
    if os.name != "nt":
        parser.error("This native launcher currently requires Windows")
    import msvcrt
    import torch
    from PIL import Image
    if args.family == "q4":
        from vision_q4 import encode
        index = "model.safetensors.index.json"
    else:
        from vision_m5 import encode
        index = "consolidated.safetensors.index.json"
    if not (args.weights/index).is_file():
        parser.error("Original model index not found")
    weights = json.loads((args.weights/index).read_bytes())["weight_map"]
    prefixes = ("model.visual.",) if args.family == "q4" else (
        "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
    shards = {path for name, path in weights.items() if name.startswith(prefixes)}
    if not shards or not all((args.weights/path).is_file() for path in shards):
        parser.error("Missing visual checkpoint shards")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this Python environment")
    torch.set_num_threads(args.threads)
    read_req, write_req = os.pipe()
    read_res, write_res = os.pipe()
    handles = [msvcrt.get_osfhandle(fd) for fd in (write_req, read_res)]
    for handle in handles:
        os.set_handle_inheritable(handle, True)
    startup = subprocess.STARTUPINFO()
    startup.lpAttributeList = {"handle_list": handles}
    env = dict(os.environ, SLIP_VISION_MODEL=args.family, SLIP_VISION_WRITE=str(handles[0]),
               SLIP_VISION_READ=str(handles[1]))
    with subprocess.Popen(command, env=env, startupinfo=startup, close_fds=True) as server:
        os.close(write_req)
        os.close(read_res)
        try:
            service(os.fdopen(read_req, "rb"), os.fdopen(write_res, "wb"), encode, args)
        except (BrokenPipeError, KeyboardInterrupt):
            pass
        finally:
            if server.poll() is None:
                try:
                    server.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    server.terminate()
            returncode = server.wait()
    return returncode


if __name__ == "__main__":
    sys.exit(main())
