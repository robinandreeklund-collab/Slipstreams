"""Hand out the chat interface, and pass /v1 and /health through to the engine.

    python ui/serve-ui.py [--port 8700] [--engine 127.0.0.1:8212] [--no-open]

This exists for one reason: engine/serve.exe hands out no files and sends no CORS headers, so a browser cannot
reach it from any other origin. Putting the page and the API on one origin is the whole job. The day the engine
serves ui/ itself (see ui/ENGINE-REQUESTS.md), this file can be deleted and the page will work untouched.

It is a stopgap, not part of the engine. It relays one piece at a time, with Nagle off on both sides, so a token
still reaches the page as soon as the engine writes it; it does cost the relay's own microseconds per token, which
is why the engine should be the one serving these files. The engine itself does no work it would not do anyway.
"""

import argparse
import http.client
import os
import socket
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PASS_THROUGH = ("/v1/", "/health")
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "proxy-authenticate",
              "proxy-authorization", "content-length"}


class Handler(SimpleHTTPRequestHandler):
    disable_nagle_algorithm = True
    protocol_version = "HTTP/1.1"
    engine = ("127.0.0.1", 8212)

    def log_message(self, fmt, *args):                       # one line per request is noise next to the engine's own
        if self.path.startswith(PASS_THROUGH) and not self.path.startswith("/health"):
            sys.stderr.write("[ui] %s %s\n" % (self.command, self.path))

    def do_GET(self):
        if self.path.startswith(PASS_THROUGH):
            return self.relay(None)
        return super().do_GET()

    def do_HEAD(self):
        if self.path.startswith(PASS_THROUGH):
            return self.relay(None)
        return super().do_HEAD()

    def do_POST(self):
        if not self.path.startswith(PASS_THROUGH):
            return self.send_error(404)
        length = int(self.headers.get("Content-Length") or 0)
        return self.relay(self.rfile.read(length) if length else b"")

    def relay(self, body):
        try:
            conn = http.client.HTTPConnection(*self.engine, timeout=600)
            conn.connect()
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            headers = {"Content-Type": self.headers.get("Content-Type", "application/json")} if body else {}
            conn.request(self.command, self.path, body=body, headers=headers)
            up = conn.getresponse()
        except OSError as err:
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            msg = ('{"error":{"message":"the engine at %s:%d is not answering (%s)"}}'
                   % (self.engine[0], self.engine[1], err.__class__.__name__)).encode()
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return

        try:
            self.send_response(up.status)
            for key, value in up.getheaders():
                if key.lower() not in HOP_BY_HOP:
                    self.send_header(key, value)
            self.send_header("Transfer-Encoding", "chunked")     # framed again here, piece by piece
            self.end_headers()
            while True:
                piece = up.read1(65536)                          # read1: one piece, never waiting for a full buffer
                if not piece:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass                                                 # the page went away mid-answer; the engine sees the
        finally:                                                 # upstream socket close and cancels the request
            conn.close()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Serve the Slipstream chat interface.")
    ap.add_argument("--port", type=int, default=8700)
    ap.add_argument("--engine", default="127.0.0.1:8212", help="where engine/serve.exe is listening")
    ap.add_argument("--dir", default=here, help="the directory of files to hand out")
    ap.add_argument("--no-open", action="store_true", help="do not open a browser")
    args = ap.parse_args()

    host, _, port = args.engine.rpartition(":")
    Handler.engine = (host or "127.0.0.1", int(port))

    def build(*a, **kw):
        return Handler(*a, directory=args.dir, **kw)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), build)
    url = "http://127.0.0.1:%d/" % args.port
    print("[ui] %s  ->  engine at %s:%d" % (url, *Handler.engine), file=sys.stderr, flush=True)
    if not args.no_open:
        threading.Timer(0.4, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
