"""Verify concurrent Qwen4 image and text requests on a local four-slot server."""
import base64
import concurrent.futures
import io
import json
import sys
import threading
import urllib.request

from PIL import Image, ImageDraw


def request(port, value, visual, barrier):
    parts = []
    if visual:
        im = Image.new("RGB", (800, 480), "#101820")
        ImageDraw.Draw(im).text((400, 240), value, fill="white", anchor="mm", font_size=104)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        parts.append({"type": "image_url", "image_url": {"url": uri}})
        prompt = "Read the word in the image."
    else:
        prompt = f"Repeat the word {value}."
    parts.append({"type": "text", "text": prompt + " Start with the word on its own line. "
                  "Then describe the word in a detailed essay of 500 words."})
    body = {"messages": [{"role": "user", "content": parts}], "model": "slipstream",
            "enable_thinking": False, "temperature": 0, "max_tokens": 256}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    barrier.wait(timeout=15)
    with urllib.request.urlopen(req, timeout=120) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]
    first = answer.strip().splitlines()[0].strip(" *#.").upper()
    if first != value:
        raise AssertionError(f"expected {value}, received {first!r}")
    return first


if __name__ == "__main__":
    port = int(sys.argv[1])
    words = ["NORTH", "SOUTH", "EAST", "WEST"]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for mask in ("IIII", "TITI", "ITIT", "TTTT", "IIII"):
            gate = threading.Barrier(4)
            jobs = [pool.submit(request, port, word, kind == "I", gate)
                    for word, kind in zip(words, mask)]
            print(mask, [job.result() for job in jobs], flush=True)
            words = words[1:] + words[:1]
