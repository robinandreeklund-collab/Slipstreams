"""Measure time to the first generated delta, visible text and stream completion."""
import argparse
import base64
import http.client
import io
import json
import re
import time
from PIL import Image, ImageDraw, ImageFont


class AnswerMismatch(RuntimeError):
    pass


def measure(port, size, color, edit=False):
    question = "What color fills this image? Reply with only one English word."
    if edit:
        question = "Identify the main color. Give only the color name in English."
    return stream(port, [Image.new("RGB", (size, size), color)], question, [color])


def stream(port, images, question, expected):
    parts = []
    for image in images:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        parts.append({"type": "image_url", "image_url": {"url": uri}})
    parts.append({"type": "text", "text": question})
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
        if visible is None or re.findall(r"[a-z0-9]+", answer.lower()) != expected:
            raise AnswerMismatch((expected, answer))
        return [round(1000 * (v-start), 2) for v in (first, visible, end)]
    finally:
        conn.close()


def card(color, shape, shift):
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    for i in range(0, 448, 24):
        draw.line((i, 0, i, 447), fill="#e0e0e0")
        draw.line((0, i, 447, i), fill="#e0e0e0")
    getattr(draw, shape)((66+shift, 66, 382+shift, 382), fill=color)
    return image


def varied(port):
    """Single images, OCR, two fresh images per pair and a reversed cached pair."""
    failures = []

    def run(label, images, question, *expected):
        try:
            print(label, *expected, stream(port, images, question, list(expected)), flush=True)
        except AnswerMismatch as exc:
            failures.append((label, str(exc)))
            print("FAIL", label, exc, flush=True)

    text = "Reply with only the word green."
    run("text-before", [], text, "green")
    print("cold", measure(port, 256, "yellow"), flush=True)
    colors = ("red", "blue", "green")
    for i, color in enumerate(colors):
        image = card(color, "ellipse" if i % 2 else "rectangle", 12*i)
        run("shape", [image], "What color is the large shape? One English word only.", color)
    font = ImageFont.truetype("arial.ttf", 140)
    for code in ("247", "683", "591"):
        image = Image.new("RGB", (448, 448), "white")
        ImageDraw.Draw(image).text((224, 224), code, anchor="mm", fill="black", font=font)
        run("digits", [image], "Read the number. Answer with digits only.", code)
    question = "Give the colors of the two large shapes in image order. Two English words only."
    for i, left in enumerate(colors):
        right = colors[(i+1) % len(colors)]
        pair = [card(left, "ellipse", -24+i), card(right, "rectangle", 24-i)]
        run("pair", pair, question, left, right)
        run("reversed", pair[::-1], question, right, left)
    run("text-after", [], text, "green")
    if failures:
        raise AnswerMismatch(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--varied", action="store_true", help="Run the 448px mixed suite (requires Arial)")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.port == 1234:
        parser.error("Use a dedicated local test port")
    print("ms: first delta, visible text, complete")
    if args.varied:
        varied(args.port)
        raise SystemExit(0)
    print("cold", measure(args.port, 256, "yellow"), flush=True)
    for size in (256, 448):
        for color in ("red", "blue", "green"):
            print(size, color, "new", measure(args.port, size, color), flush=True)
            print(size, color, "repeat", measure(args.port, size, color), flush=True)
            print(size, color, "edit", measure(args.port, size, color, edit=True), flush=True)
