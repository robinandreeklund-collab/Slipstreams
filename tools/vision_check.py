"""Black-box vision smoke test. Point it at a local single-slot vision build."""
import base64
import http.client
import io
import json
import sys
import time
from PIL import Image, ImageDraw, ImageFont


def uri(color, fmt="PNG", shape=None):
    image = Image.new("RGB", (256, 256) if shape else (280, 224), color)
    if shape:
        getattr(ImageDraw.Draw(image), shape)((48, 48, 208, 208), fill="black")
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return "data:image/" + fmt.lower() + ";base64," + base64.b64encode(buf.getvalue()).decode()


def check(port, ocr=False):
    if not 0 < port <= 65535 or port == 1234:
        raise ValueError("Invalid local test port")
    def request(path, data=None, expected=200):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=100)
        try:
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else json.dumps(data), {"Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read()
            if res.status != expected:
                raise RuntimeError((res.status, raw[:200]))
            if data and data.get("stream"):
                events = [line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")]
                if not events or events[-1] != b"[DONE]":
                    raise RuntimeError("Incomplete event stream")
                return "".join(choice.get("delta", {}).get("content") or ""
                               for event in events[:-1] for choice in json.loads(event)["choices"])
            return json.loads(raw)
        finally:
            conn.close()
    info = request("/v1/info")
    if info.get("vision") is not True:
        raise RuntimeError("Server does not advertise vision")
    print("Vision active", info.get("model"), flush=True)
    def ask(images, text, expected=200):
        parts = [dict(type="image_url", image_url=dict(url=u)) for u in images]
        parts.append(dict(type="text", text=text))
        started = time.perf_counter()
        reply = request("/v1/chat/completions",
                        dict(messages=[dict(role="user", content=parts)], max_tokens=384,
                             temperature=0, reasoning_effort="low"), expected)
        if expected != 200:
            return
        answer = reply["choices"][0]["message"]["content"].strip().lower()
        print(reply["usage"]["prompt_tokens"], "tokens:", answer[:120],
              f"({1000*(time.perf_counter()-started):.1f} ms HTTP)", flush=True)
        return answer
    for bad in ["https://example.invalid/x.png", "data:image/png;base64,ABCD"]:
        ask([bad], "test", 400)
    print("Invalid and remote inputs rejected", flush=True)
    before = ask([], "Reply with only the word green.")
    misses = []
    for color, fmt in [("red", "PNG"), ("blue", "JPEG"), ("yellow", "WEBP")]:
        answer = ask([uri(color, fmt)], "What color fills this image? Reply with only one English word.")
        if color not in answer:
            misses.append(color)
    for shape, label in [("ellipse", "circle"), ("rectangle", "square")]:
        answer = ask([uri("white", shape=shape)], "What black shape is on the white background? Reply with a single word.")
        if label not in answer and not (label == "square" and "rectangle" in answer):
            misses.append(label)
    pair = ask([uri("blue"), uri("red")], "Give the colors of the two images, in order, as two English words.")
    if not 0 <= pair.find("blue") < pair.find("red"):
        misses.append("pair")
    # Same text-before-image order and streaming transport as the browser.
    messages = [dict(role="user", content=[
        dict(type="text", text="Name the color of this image in English. One word only."),
        dict(type="image_url", image_url=dict(url=uri("blue")))])]
    def stream():
        return request("/v1/chat/completions", dict(messages=messages, stream=True, max_tokens=384,
                                                   temperature=0, reasoning_effort="low")).strip()
    first = stream()
    messages.extend([dict(role="assistant", content=first),
                     dict(role="user", content="Repeat that color in English. One word only.")])
    follow = stream()
    print("Stream and follow-up:", first[:60], follow[:60], flush=True)
    if "blue" not in first.lower() or "blue" not in follow.lower():
        misses.append("stream or follow-up")
    if ocr:
        for code in ("247", "683"):
            image = Image.new("RGB", (336, 224), "white")
            ImageDraw.Draw(image).text((168, 112), code, fill="black", anchor="mm",
                                       font=ImageFont.truetype("arial.ttf", 120))
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            result = ask([url], "Read the number in the image. Answer with digits only.")
            if code not in result:
                misses.append("digits " + code)
    after = ask([], "Reply with only the word green.")
    if before != after or "green" not in before:
        misses.append("text")
    if misses:
        raise RuntimeError("Unexpected answers: " + str(misses))
    print(f"PASS {8 if ocr else 6} image questions, 2 streamed turns, 2 text controls and 2 rejected inputs", flush=True)


if __name__ == "__main__":
    check(int(sys.argv[1]), "--ocr" in sys.argv[2:])
