"""A stand-in for engine/serve.exe, for working on the interface without a GPU.

    python ui/mock-engine.py [--port 8212] [--rate 1621] [--ttft 2.9]

It answers /health, /v1/models, /v1/info and /v1/chat/completions with exactly the bytes engine/serve.cu writes
-- the same SSE framing, the same `</think>` convention, the same usage frame, the same 400 bodies -- and paces
the tokens at the engine's measured rate, so the interface can be checked at speed. Like the engine, it hands out
the three files of the interface from three fixed paths and never takes a file name from a request. It is not an
engine and knows no model.
"""

import argparse
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STUCK = ("Okay, I will answer. \"A GPU is a processor built for parallel work.\"\n"
         "Wait, let me make that shorter and clearer first.\n") * 40
"""The failure this reproduces was measured, not imagined: one take repeated a single line 237 times across
8,155 tokens, and another spent 3,800 tokens drafting an answer it never committed to. --stuck replays the
shape of it so the interface's warning can be checked without a card."""

LOREM = """Right. The decode step is one captured CUDA graph, so the host makes no call per token -- it writes a
small control array into a pinned mailbox, the graph reads it, and the picks come back the same way.

Two steps stay in flight. Step k + 1 is launched before the picks of step k are read, which is why the GPU never
waits for the host:

```c
// the host sees a step finish as a new number in the mailbox
__global__ void k_mail_out(const int *tok, int *mail, int n, int *counter) {
    if ((int)threadIdx.x < n) mail[16 + threadIdx.x] = tok[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) { const int c = *counter + 1; *counter = c; mail[0] = c; }
}
```

The cost of that is **nothing measurable**: 8 streams take 1,385 us against the engine's own 1,379, and 64 streams
2,697 against 2,678, in the same session.

- All streams take their step together and share one read of the weights.
- A step with no forced token and no flag change skips the control part of the graph entirely.
- Prompt tokens go in as chunks of up to 256 columns, in front of the step.

Anything else you want to know about it?"""

THOUGHT = """The question is about how the step is driven. I should start from the graph and the mailbox, since
that is the part that is actually unusual, and then say what it costs -- the measured numbers are the point, not
the design on its own. A short code fence for the mailbox kernel would help. Keep it to one screen."""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    rate = 1621.0                                            # the engine at one request over HTTP, 2B
    ttft = 0.0029                                           # and its time to the first token, same measurement
    seq = 0
    stuck = False
    tool_call = None
    tool_path = "README.md"
    files = {}                                              # three fixed paths, read once, as the engine does

    INFO = {"model": "slipstream", "format": "s3p5h", "hidden": 2048, "layers": 24, "vocab": 248320,
            "context": 1024, "slots": 8, "device": "a stand-in, not a card",
            "multiprocessors": 170, "memory_gb": 31.8}

    def log_message(self, fmt, *args):
        pass

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        page = self.files.get("/index.html" if self.path == "/" else self.path)
        if page:
            body, kind = page
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/info":
            self.send_json(200, self.INFO)
        elif self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": "slipstream", "object": "model", "owned_by": "slipstream"}]})
        else:
            self.send_json(404, {"error": {"message": "unknown path", "type": "invalid_request_error"}})

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.send_json(404, {"error": {"message": "unknown path", "type": "invalid_request_error"}})
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")

        prompt_tokens = sum(len(m.get("content", "")) // 4 + 8 for m in req.get("messages", []))
        if prompt_tokens >= self.INFO["context"]:
            return self.send_json(400, {"error": {"message": "the prompt does not fit in the context",
                                                  "type": "invalid_request_error"}})

        rid = self.new_id()

        # Offered tools and nothing has been looked at yet: ask for a file, in the frames serve_q4.cu writes
        # -- the whole call in the last delta, beside the finish reason, not stitched from fragments.
        msgs = req.get("messages", [])
        if req.get("tools") and not any(m.get("role") == "tool" for m in msgs):
            name = {"list": "list_files", "write": "write_file"}.get(self.tool_call, "read_file")
            args = ("{}" if name == "list_files"
                    else json.dumps({"path": self.tool_path, "content": "pdl: three arms, one build each\n"})
                    if name == "write_file" else json.dumps({"path": self.tool_path}))
            call = {"index": 0, "id": "call_1", "type": "function",
                    "function": {"name": name, "arguments": args}}
            if not req.get("stream"):
                return self.send_json(200, self.head(rid) | {
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "", "tool_calls": [call]},
                                 "finish_reason": "tool_calls"}],
                    "usage": self.usage(prompt_tokens, 1)})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            time.sleep(self.ttft)
            self.frame(self.head(rid) | {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [call]},
                                                      "finish_reason": "tool_calls"}]})
            if req.get("stream_options", {}).get("include_usage"):
                self.frame(self.head(rid) | {"choices": [], "usage": self.usage(prompt_tokens, 1)})
            self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
            return

        think = req.get("enable_thinking", True)
        answer = STUCK if self.stuck else LOREM
        text = ("\n" + (STUCK if self.stuck else THOUGHT) + "\n</think>\n\n" if think else "") + answer
        pieces = [p for p in re.split(r"(\s+|[^\sA-Za-z0-9]+)", text) if p]       # roughly a token each
        limit = min(int(req.get("max_tokens", 256)), self.INFO["context"] - prompt_tokens + 1)   # as the engine clamps
        why = "stop"
        if len(pieces) > limit:
            pieces, why = pieces[:limit], "length"

        if not req.get("stream"):
            time.sleep(self.ttft + len(pieces) / self.rate)
            return self.send_json(200, self.head(rid) | {
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": why}],
                "usage": self.usage(prompt_tokens, len(pieces))})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        time.sleep(self.ttft)
        start = time.perf_counter()
        try:
            for i, piece in enumerate(pieces):
                delta = {"role": "assistant", "content": piece} if i == 0 else {"content": piece}
                finish = why if i == len(pieces) - 1 else None
                self.frame(self.head(rid) | {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
                due = start + (i + 1) / self.rate
                while (left := due - time.perf_counter()) > 0:    # paced like a decode step
                    if left > 0.002:
                        time.sleep(left)
            if req.get("stream_options", {}).get("include_usage"):
                self.frame(self.head(rid) | {"choices": [], "usage": self.usage(
                    prompt_tokens, len(pieces), (time.perf_counter() - start) * 1e3)})
            self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def new_id(self):
        Handler.seq += 1
        return ("chatcmpl-" if self.path.endswith("/chat/completions") else "cmpl-") + str(Handler.seq)

    def head(self, rid):
        chat = self.path.endswith("/chat/completions")
        return {"id": rid,
                "object": "chat.completion.chunk" if chat else "text_completion",
                "created": int(time.time()), "model": "slipstream"}

    @classmethod
    def usage(cls, p, c, decode_ms=None):
        out = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}
        if decode_ms is not None:                           # what the engine's own clock would have said
            out.update(ttft_ms=round(cls.ttft * 1e3, 2), decode_ms=round(decode_ms, 2),
                       tokens_per_second=round((c - 1) * 1e3 / decode_ms, 1) if c > 1 and decode_ms > 0 else 0.0)
        return out

    def frame(self, obj):
        payload = json.dumps(obj, separators=(",", ":"))
        self.wfile.write(b"%x\r\ndata: %s\n\n\r\n" % (len(payload) + 8, payload.encode()))


def main():
    ap = argparse.ArgumentParser(description="A stand-in for the Slipstream server.")
    ap.add_argument("--port", type=int, default=8212)
    ap.add_argument("--rate", type=float, default=1621.0, help="tokens a second to pace at")
    ap.add_argument("--ttft", type=float, default=2.9, help="milliseconds before the first token")
    ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)), help="where the interface is")
    ap.add_argument("--context", type=int, default=1024, help="the context to claim and to refuse past")
    ap.add_argument("--stuck", action="store_true", help="reply with the repeating take, to check the warning")
    ap.add_argument("--tool-call", choices=("read", "list", "write"), help="when tools are offered, ask for a file first")
    ap.add_argument("--tool-path", default="README.md", help="the file --tool-call read asks for")
    ap.add_argument("--drafter", action="store_true", help="report a drafter in /v1/info, as serve_q4.cu does")
    args = ap.parse_args()
    Handler.rate, Handler.ttft, Handler.stuck = args.rate, args.ttft / 1000.0, args.stuck
    Handler.tool_call, Handler.tool_path = args.tool_call, args.tool_path
    Handler.INFO = dict(Handler.INFO, context=args.context)
    if args.drafter: Handler.INFO = dict(Handler.INFO, drafter=True)
    for name, kind in (("index.html", "text/html; charset=utf-8"), ("app.css", "text/css; charset=utf-8"),
                       ("app.js", "text/javascript; charset=utf-8")):
        path = os.path.join(args.dir, name)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                Handler.files["/" + name] = (f.read(), kind)
    print("[mock] http://127.0.0.1:%d/  %.0f tok/s, %.0f ms to first token, %d files"
          % (args.port, args.rate, args.ttft, len(Handler.files)), file=sys.stderr, flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
