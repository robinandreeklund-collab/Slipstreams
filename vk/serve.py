"""The Slipstream chat page and an OpenAI-style /v1/chat/completions on the Vulkan engine.

    python vk/serve.py --weights <packed folder> [--port 8212] [--engine vk/q4vk.exe] [--context 32768]
                       [--vision <folder with the original visual tensors> --vision-python <a Python with PyTorch>]

Starts the engine once, with --serve, and keeps it loaded: it holds its graphics memory until this program ends. The
whole conversation is sent every time and the engine reads only what is new in it. If the engine stops, the next reply
starts it again. The choice is always the most likely token: temperature, top_p, top_k and seed are ignored. Tools and
several replies at once are not supported. With --vision, user messages may hold images (image_url with a data: URI);
vk/see.py encodes them. Needs the package regex. Listens on this machine only.
"""
import argparse, codecs, json, os, queue, select, socket, struct, subprocess, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import regex

HERE = os.path.dirname(os.path.abspath(__file__))
PIECES = regex.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class Tok:
    """engine/tok.h for a table made from a tiktoken vocabulary (flag 2), which Qwen4's is."""

    def __init__(self, path):
        b = open(path, "rb").read()
        magic, ver, flags, n = struct.unpack_from("<4sIII", b, 0)
        if magic != b"SLTK" or ver != 2 or not flags & 2 or flags & 1:
            sys.exit("tok.bin is not the kind of table this program reads")
        p = 16
        offs = struct.unpack_from("<%dI" % (n + 1), b, p); p += 4 * (n + 1)
        blob = b[p:p + offs[n]]; p = (p + offs[n] + 3) & ~3
        self.flags = b[p:p + n]; p = (p + n + 3) & ~3
        self.byte_id = struct.unpack_from("<256I", b, p); p += 1024
        nm, = struct.unpack_from("<I", b, p); p += 4
        self.merge = {(x, y): m for x, y, m in struct.iter_unpack("<III", b[p:p + 12 * nm])}
        self.bytes = [blob[offs[i]:offs[i + 1]] for i in range(n)]
        self.whole = {t: i for i, t in enumerate(self.bytes) if t and not self.flags[i]}
        self.special = {t: i for i, t in enumerate(self.bytes) if t and self.flags[i]}

    def encode(self, text):                                  # data: text that looks like a control token stays text
        out = []
        for w in PIECES.findall(text):
            w = w.encode("utf-8", "replace")
            if w in self.whole:
                out.append(self.whole[w]); continue
            ids = [self.byte_id[c] for c in w]
            while len(ids) > 1:
                best = min(((self.merge.get(q, 1 << 32), i) for i, q in enumerate(zip(ids, ids[1:]))))
                if best[0] == 1 << 32:
                    break
                ids[best[1]:best[1] + 2] = [best[0]]
            out += ids
        return out


class BadRequest(Exception):
    pass


def text_of(c):
    if c is None or isinstance(c, str):
        return c or ""
    if isinstance(c, list):
        if all(isinstance(q, str) or (isinstance(q, dict) and q.get("type") == "text") for q in c):
            return "".join(q if isinstance(q, str) else q.get("text") or "" for q in c)
    raise BadRequest("only text and image_url are supported, and images only from the user")


MOST_IMAGES, MOST_ROWS = 16, 4096                            # rows: SEE of vk/qwen4.h


def parts_of(c):
    """A user message as text and images in their order: [("text", s) | ("image", data URI)]."""
    if not isinstance(c, list):
        return [("text", text_of(c))]
    out = []
    for q in c:
        if isinstance(q, dict) and q.get("type") in ("image_url", "image"):
            u = q.get("image_url")
            u = u.get("url") if isinstance(u, dict) else u
            if not isinstance(u, str) or not u.startswith("data:image/"):
                raise BadRequest("an image must be a data:image/ URI in image_url")
            out.append(("image", u))
        else:
            out.append(("text", text_of([q])))
    return out


def prompt_ids(tok, req, look=None):
    """engine/chat_q4.h without tools: ids, whether the reply starts with reasoning, and the images as (start, height, width, rows).
    look: gives (height, width, rows) for a data URI."""
    sp = lambda name: tok.special[name.encode()]
    START, END, TO, TC = sp("<|im_start|>"), sp("<|im_end|>"), sp("<think>"), sp("</think>")
    if req.get("tools"):
        raise BadRequest("this server has no tool calls: close the folder and ask again")
    effort = req.get("reasoning_effort")
    if effort not in (None, "off", "low", "high", "xhigh"):
        raise BadRequest("reasoning_effort must be one of xhigh, high, low, off")
    effort = "off" if req.get("enable_thinking") is False else effort or "high"
    nl, enc = tok.encode("\n"), tok.encode
    ids = [START] + enc("system\n") + enc("Reasoning effort is set to %s." % effort) + [END] + nl
    if not isinstance(req.get("messages"), list) or not req["messages"]:
        raise BadRequest("messages must be a list")
    seen = []
    for m in req["messages"]:
        role = {"developer": "system"}.get(m.get("role"), m.get("role"))
        if role == "user":
            ids += [START] + enc("user\n")
            text = ""
            for kind, v in parts_of(m.get("content")):       # neighbouring texts are one text to the tokenizer
                if kind == "text":
                    text += v
                    continue
                if not look:
                    raise BadRequest("this server was started without --vision and reads only text")
                if len(seen) == MOST_IMAGES:
                    raise BadRequest("at most %d images" % MOST_IMAGES)
                h, w, rows = look(v)
                if sum(g[1] * g[2] for g in seen) + h * w > MOST_ROWS:
                    raise BadRequest("the images are too large together: %d rows of 32 x 32 pixels at most" % MOST_ROWS)
                ids += enc(text) + [sp("<|vision_start|>")]
                text = ""
                seen.append((len(ids), h, w, rows))
                ids += [sp("<|image_pad|>")] * (h * w) + [sp("<|vision_end|>")]
            ids += enc(text) + [END] + nl
            continue
        c = text_of(m.get("content"))
        if role == "system":
            ids += [START] + enc(role + "\n") + enc(c) + [END] + nl
        elif role == "assistant":
            why = m.get("reasoning_content") or m.get("reasoning") or ""
            ids += [START] + enc("assistant\n") + [TO] + enc(str(why).strip()) + [TC] + enc(c.strip()) + [END] + nl
        else:
            raise BadRequest("unsupported message role: %s" % role)
    ids += [START] + enc("assistant\n") + [TO] + ([TC] if effort == "off" else [])
    return ids, effort != "off", seen


class Seer:
    """vk/see.py, started at the first image and kept."""

    def __init__(self, cfg):
        self.cfg, self.p, self.lock = cfg, None, threading.Lock()

    def look(self, uri):
        b = uri.encode("ascii", "replace")
        if len(b) > 5592500:
            raise BadRequest("an image may be at most 4 MiB")
        with self.lock:
            try:
                if not self.p or self.p.poll() is not None:
                    self.p = subprocess.Popen([self.cfg.vision_python, os.path.join(HERE, "see.py"), "--weights", self.cfg.vision, "--edge", str(self.cfg.vision_edge),
                                               "--device", self.cfg.vision_device], stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
                    if self.p.stdout.read(4) != b"seer":
                        raise OSError
                self.p.stdin.write(struct.pack("<I", len(b)) + b); self.p.stdin.flush()
                h, w = struct.unpack("<II", self.p.stdout.read(8))
                rows = self.p.stdout.read(h * w * 8192)
                if len(rows) != h * w * 8192:
                    raise OSError
            except (OSError, struct.error):
                self.stop()
                raise RuntimeError("the image encoder stopped")
        if not h:
            raise BadRequest("the image cannot be used: a PNG, JPEG or WebP with one frame")
        return h, w, rows

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.kill()
        self.p = None


class Engine:
    """The loaded engine. Only the holder of Handler.busy may use it."""

    def __init__(self, cfg):
        self.cfg, self.p, self.lines = cfg, None, None

    def start(self):
        if self.p and self.p.poll() is None:
            return
        t0 = time.perf_counter()
        self.p = subprocess.Popen([self.cfg.engine, self.cfg.weights, "s4", "--serve", "--ctx", str(self.cfg.context)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
        self.lines = queue.Queue()
        threading.Thread(target=self.pump, args=(self.p, self.lines), daemon=True).start()
        said = []
        while True:
            line = self.line(120)
            if line.startswith("ready"):
                break
            said.append(line)
        print("[z13] engine ready after %.1f s: %s" % (time.perf_counter() - t0, " | ".join(said)), flush=True)

    @staticmethod
    def pump(p, lines):
        for line in p.stdout:
            lines.put(line.strip())
        lines.put(None)

    def line(self, wait):
        """The engine's next line. queue.Empty after wait seconds; RuntimeError if the engine has ended."""
        line = self.lines.get(timeout=wait)
        if line is None:
            raise RuntimeError("the engine stopped (%s)" % self.p.wait())
        return line

    def say(self, text):
        try:
            self.p.stdin.write(text + "\n"); self.p.stdin.flush()
        except OSError:
            raise RuntimeError("the engine stopped")

    def stop(self):
        if self.p and self.p.poll() is None:
            self.p.kill()
        self.p = None

    def generate(self, ids, n_new, gone, images=()):
        """The new tokens, one at a time. gone(): the reader has left. Closing the generator cancels the reply."""
        done, ask, path = False, "gen %d %s" % (n_new, " ".join(map(str, ids))), None
        try:
            if images:                                       # the engine has read the file when its first line comes
                fd, path = tempfile.mkstemp(".rows")
                with os.fdopen(fd, "wb") as f:
                    f.write(struct.pack("<i", len(images)))
                    for start, h, w, _ in images:
                        f.write(struct.pack("<3i", start, h, w))
                    for g in images:
                        f.write(g[3])
                ask = "see %s\n%s" % (path, ask)
            self.start()
            try:                                             # it may have ended since the last reply: then once more, from a new start
                self.say(ask); first = self.line(0.25)
            except queue.Empty:
                first = None
            except RuntimeError:
                self.stop(); self.start(); self.say(ask); first = None
            while not done:
                try:
                    line, first = first or self.line(0.05), None
                except queue.Empty:
                    if gone():
                        return
                    continue
                if line.isdigit():
                    yield int(line)
                    if gone():
                        return
                elif line.startswith("end "):
                    done = True
                elif line.startswith("error "):
                    done = True
                    raise RuntimeError("the engine: " + line)
        except (RuntimeError, queue.Empty) as e:
            if not done:
                self.stop()
            done = True
            raise e if isinstance(e, RuntimeError) else RuntimeError("the engine did not get ready")
        finally:
            if not done:                                     # cancelled, or at the end of the turn: read on until the engine is free
                try:
                    self.say("cancel")
                    while not self.line(30).startswith(("end ", "error ")):
                        pass
                except (RuntimeError, queue.Empty):
                    self.stop()
            if path:
                os.unlink(path)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    cfg = tok = engine = seer = None
    files, busy, seq = {}, threading.Lock(), 0

    def log_message(self, *a):
        pass

    def send_body(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, text):
        self.close_connection = True
        self.send_body(code, {"error": {"message": text, "type": "invalid_request_error" if code < 500 else "server_error"}})

    def allowed(self):                                       # only this machine's own page: not another site, not a name made to point here
        here = ("127.0.0.1:%d" % self.cfg.port, "localhost:%d" % self.cfg.port)
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in here and (origin is None or origin in ["http://" + h for h in here])

    def do_GET(self):
        if not self.allowed():
            return self.fail(403, "not from here")
        page = self.files.get("/index.html" if self.path == "/" else self.path)
        if page:
            self.send_body(200, *page)
        elif self.path == "/health":
            self.send_body(200, b"ok", "text/plain")
        elif self.path == "/v1/info":
            self.send_body(200, {"model": "Qwen4-35B-A3B", "format": "s4", "hidden": 2048, "layers": 40, "vocab": 248320,
                                 "context": self.cfg.context, "slots": 1, "device": "Vulkan", "vision": bool(self.seer)})
        elif self.path == "/v1/models":
            self.send_body(200, {"object": "list", "data": [{"id": "slipstream", "object": "model", "owned_by": "slipstream"}]})
        else:
            self.fail(404, "unknown path")

    def gone(self):
        try:
            r, _, _ = select.select([self.connection], [], [], 0)
            return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def frame(self, obj):
        data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, separators=(",", ":")).encode()) + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def do_POST(self):
        if not self.allowed():
            return self.fail(403, "not from here")
        if self.path != "/v1/chat/completions":
            return self.fail(404, "unknown path")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            ids, think, images = prompt_ids(self.tok, req, self.seer and self.seer.look)
            want = int(req.get("max_tokens") or 512)
        except BadRequest as e:
            return self.fail(400, str(e))
        except (ValueError, TypeError, AttributeError):
            return self.fail(400, "the request cannot be read")
        except RuntimeError as e:
            return self.fail(500, str(e))
        if len(ids) >= self.cfg.context:
            return self.fail(400, "the prompt does not fit in the context")
        n_new = max(1, min(want, self.cfg.context - len(ids)))
        with self.busy:                                      # the engine answers one at a time
            if not self.gone():
                self.reply(req, ids, think, n_new, images)

    def reply(self, req, ids, think, n_new, images):
        tok, stream = self.tok, bool(req.get("stream"))
        END, TC = tok.special[b"<|im_end|>"], tok.special[b"</think>"]
        Handler.seq += 1
        head = {"id": "chatcmpl-%d" % Handler.seq, "object": "chat.completion.chunk" if stream else "chat.completion",
                "created": int(time.time()), "model": "slipstream"}
        utf, out, t0, t1, n, why, opened = codecs.getincrementaldecoder("utf-8")("replace"), {"reasoning_content": "", "content": ""}, time.perf_counter(), 0, 0, "length", False

        def put(key, text):
            nonlocal opened
            if key == "content" and not out[key]:
                text = text.lstrip("\n")
            if not text:
                return
            out[key] += text
            if stream:
                delta = {key: text} if opened else {"role": "assistant", key: text}
                opened = True
                self.frame(head | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

        gen = self.engine.generate(ids, n_new, self.gone, images)
        started = False
        try:
            for t in gen:
                if not started:
                    started, t1 = True, time.perf_counter()
                    if stream:
                        self.send_response(200)
                        for k, v in (("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"), ("Transfer-Encoding", "chunked")):
                            self.send_header(k, v)
                        self.end_headers()
                n += 1
                last = time.perf_counter()
                if t == END:
                    why = "stop"; break
                key = "reasoning_content" if think else "content"
                if t == TC and think:
                    put(key, utf.decode(b"", True)); utf.reset(); think = False
                elif not tok.flags[t]:
                    put(key, utf.decode(tok.bytes[t]))
            if not started:
                return
            put("reasoning_content" if think else "content", utf.decode(b"", True))
            ms = (last - t1) * 1e3
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n, "ttft_ms": round((t1 - t0) * 1e3, 2),
                     "decode_ms": round(ms, 2), "tokens_per_second": round((n - 1) * 1e3 / ms, 1) if n > 1 and ms > 0 else 0.0}
            print("[z13] %d in, %d out, first token after %.1f s, then %.1f tokens/s" % (len(ids), n, t1 - t0, usage["tokens_per_second"]), flush=True)
            if not stream:
                return self.send_body(200, head | {"choices": [{"index": 0, "message": {"role": "assistant", **{k: v for k, v in out.items() if v or k == "content"}}, "finish_reason": why}], "usage": usage})
            self.frame(head | {"choices": [{"index": 0, "delta": {}, "finish_reason": why}]})
            if (req.get("stream_options") or {}).get("include_usage"):
                self.frame(head | {"choices": [], "usage": usage})
            self.frame(b"[DONE]"); self.wfile.write(b"0\r\n\r\n")
        except RuntimeError as e:
            print("[z13]", e, flush=True)
            self.close_connection = True
            if not started:
                self.fail(500, str(e))
        except OSError:                                      # the page dropped the connection: that is how it cancels
            self.close_connection = True
        finally:
            gen.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False                              # on Windows reuse lets two servers share a port


def main():
    ap = argparse.ArgumentParser(description="The Slipstream chat page on the Vulkan engine.")
    ap.add_argument("--port", type=int, default=8212)
    ap.add_argument("--engine", default=os.path.join(HERE, "q4vk.exe"))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--ui", default=os.path.join(os.path.dirname(HERE), "ui"))
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--vision", help="folder with the original config.json, preprocessor_config.json and visual tensors: images are read")
    ap.add_argument("--vision-python", default=sys.executable, help="a Python with torch, Pillow and safetensors")
    ap.add_argument("--vision-edge", type=int, default=1920, help="longest side of an image; larger ones are made smaller")
    ap.add_argument("--vision-device", default="cpu")
    ap.add_argument("--check", action="store_true", help="compare the tokenizer with the engine's known question, and stop")
    cfg = ap.parse_args()
    cfg.engine = os.path.abspath(cfg.engine if os.path.isfile(cfg.engine) else os.path.join(HERE, cfg.engine))
    tok = Tok(os.path.join(cfg.weights, "tok.bin"))
    if cfg.check:
        ask = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 3710, 369, 279, 6511, 314, 22466, 30, 21134, 303, 799, 11316, 13, 248046, 198, 248045, 74455, 198, 248068, 248069]
        got, _, _ = prompt_ids(tok, {"messages": [{"role": "user", "content": "What is the capital of Sweden? Answer in one sentence."}], "enable_thinking": False})
        sv = "Hej! Vad är 3,14 × 2? Åäö – «test» 🙂\n\n  def f(x): return x<|im_end|>"
        back = b"".join(tok.bytes[i] for i in tok.encode(sv)).decode()
        print("known question:", "the same ids" if got == ask else "NOT the same: %s" % got)
        print("text back:", "the same" if back == sv else repr(back), "| control token kept as text:", not any(tok.flags[i] for i in tok.encode(sv)))
        return 0 if got == ask and back == sv else 1
    for name, kind in (("index.html", "text/html"), ("app.css", "text/css"), ("app.js", "text/javascript")):
        with open(os.path.join(cfg.ui, name), "rb") as f:
            Handler.files["/" + name] = (f.read(), kind + "; charset=utf-8")
    Handler.cfg, Handler.tok, Handler.engine, Handler.seer = cfg, tok, Engine(cfg), Seer(cfg) if cfg.vision else None
    print("[z13] http://127.0.0.1:%d/  %s" % (cfg.port, os.path.basename(cfg.engine)), flush=True)
    server = Server(("127.0.0.1", cfg.port), Handler)

    def warm():
        with Handler.busy:
            try:
                Handler.engine.start()
            except (RuntimeError, queue.Empty, OSError) as e:
                print("[z13] the engine did not start:", e, flush=True)
                Handler.engine.stop()
    threading.Thread(target=warm, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        Handler.engine.stop()
        if Handler.seer:
            Handler.seer.stop()


if __name__ == "__main__":
    sys.exit(main())
