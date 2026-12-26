"""Tiny read-only MCP Streamable HTTP demo server."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL_VERSION = "2025-06-18"
INVENTORY = {"A17": 42}


def make_server(port=8299, origin="http://127.0.0.1:8212"):
    class Handler(BaseHTTPRequestHandler):
        def _headers(self, status, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if origin is not None:
                self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, MCP-Protocol-Version, MCP-Session-Id")
            self.send_header("Access-Control-Expose-Headers", "MCP-Session-Id, MCP-Protocol-Version")
            self.end_headers()

        def _valid(self):
            return (self.path == "/mcp" and self.headers.get("Origin") == origin
                    and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}")

        def do_OPTIONS(self):
            if not self._valid():
                self._headers(403); return
            self._headers(204, "text/plain")

        def do_POST(self):
            if not self._valid():
                self._headers(403); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError()
                message = json.loads(self.rfile.read(length))
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    raise ValueError()
            except (ValueError, RecursionError):
                self._headers(400); self.wfile.write(b'{"error":"invalid JSON"}'); return
            method, ident = message.get("method"), message.get("id")
            if method == "notifications/initialized":
                self._headers(202, "text/plain"); return
            if method == "initialize":
                result = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}},
                          "serverInfo": {"name": "inventory-demo", "version": "1.0"}}
            elif method == "tools/list":
                result = {"tools": [{"name": "lookup_stock", "description": "Look up demo inventory quantity by SKU.",
                          "inputSchema": {"type": "object", "properties": {"sku": {"type": "string"}},
                                          "required": ["sku"], "additionalProperties": False}}]}
            elif method == "tools/call":
                params = message.get("params", {})
                args = params.get("arguments") if isinstance(params, dict) else None
                if (not isinstance(args, dict) or params.get("name") != "lookup_stock"
                        or set(args) != {"sku"} or not isinstance(args["sku"], str)):
                    result = {"content": [{"type": "text", "text": "Unknown tool or invalid SKU."}], "isError": True}
                else:
                    sku = params["arguments"]["sku"]
                    result = {"content": [{"type": "text", "text": str(INVENTORY.get(sku, 0))}]}
            else:
                self._headers(400); self.wfile.write(b'{"error":"unsupported method"}'); return
            self._headers(200)
            self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": ident, "result": result}).encode())

        def log_message(self, fmt, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8299)
    client = parser.add_mutually_exclusive_group()
    client.add_argument("--origin", default="http://127.0.0.1:8212")
    client.add_argument("--engine", action="store_true", help="Accept native requests without an Origin header")
    args = parser.parse_args()
    server = make_server(args.port, None if args.engine else args.origin)
    print(f"MCP demo listening at http://127.0.0.1:{server.server_port}/mcp")
    server.serve_forever()


if __name__ == "__main__":
    main()
