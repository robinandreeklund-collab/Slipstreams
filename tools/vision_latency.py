"""Measure time to the first generated delta, visible text and stream completion."""
import argparse
import base64
import http.client
import io
import json
import time
from PIL import Image


def measure(port, size, color, edit=False):
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    parts = [{"type": "image_url", "image_url": {"url": uri}},
             {"type": "text", "text": "What color fills this image? Reply with only one English word."}]
    if edit:
        parts[-1]["text"] = "Identify the main color. Give only the color name in English."
    body = json.dumps(dict(messages=[dict(role="user", content=parts)], stream=True,
                           max_tokens=128, temperature=0, reasoning_effort="low"))
    first = visible = None
    answer = ""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        start = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError((res.status, res.read(256)))
        for line in res:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            choices = json.loads(data)["choices"]
            if not choices:
                continue
            delta = choices[0]["delta"]
            text = delta.get("content") or ""
            now = time.perf_counter()
            if first is None and (text or delta.get("reasoning_content") or delta.get("reasoning")):
                first = now
            if visible is None and text.strip():
                visible = now
            answer += text
        else:
            raise RuntimeError("Missing end marker")
        end = time.perf_counter()
        if visible is None or color not in answer.lower():
            raise RuntimeError((color, answer))
        return [round(1000 * (v-start), 2) for v in (first, visible, end)]
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.port == 1234:
        parser.error("Use a dedicated local test port")
    print("ms: first delta, visible text, complete")
    print("cold", measure(args.port, 256, "yellow"), flush=True)
    for size in (256, 448):
        for color in ("red", "blue", "green"):
            print(size, color, "new", measure(args.port, size, color), flush=True)
            print(size, color, "repeat", measure(args.port, size, color), flush=True)
            print(size, color, "edit", measure(args.port, size, color, edit=True), flush=True)
