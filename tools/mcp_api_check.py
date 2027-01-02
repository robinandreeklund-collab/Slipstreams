"""Check the MCP completion API of a running local engine with the inventory demo."""

import http.client
import io
import json
import os
from pathlib import Path
import runpy
import threading


MCP_PATH = "/v1/mcp/chat/completions"


def request(port, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        headers = dict(headers or {})
        if body is None:
            connection.request("GET", path, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            connection.request("POST", path, json.dumps(body), headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def check(port, family):
    if not 1 <= port <= 65535 or port in (1234, 8299):
        raise ValueError("Invalid engine test port")
    settings = {"mistral5": {"reasoning_effort": "low"},
                "qwen4": {"enable_thinking": False}}[family]
    token = os.environ.get("ENGINE_MCP_TOKEN")
    if not token:
        raise RuntimeError("ENGINE_MCP_TOKEN must be set")
    auth = {"Authorization": "Bearer " + token}
    wrong_token = "wrong-token" if token != "wrong-token" else "different-token"
    body = {"mcp_tool": "lookup_stock", "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content":
                          "Call mcp_lookup_stock once for SKU A17. "
                          "Reply with only the stock quantity returned by the tool."}],
            **settings}

    demo_path = Path(__file__).resolve().parents[1] / "ui" / "mcp_demo.py"
    make_server = runpy.run_path(str(demo_path))["make_server"]
    requests, calls, concurrent = [], [], []
    demo = make_server(8299, origin=None)

    class ObservedHandler(demo.RequestHandlerClass):
        def parse_request(self):
            valid = super().parse_request()
            if valid:
                requests.append((self.command, self.path))
            return valid

        def do_POST(self):
            original = self.rfile
            data = original.read(int(self.headers["Content-Length"]))
            message = json.loads(data)
            if message.get("method") == "tools/call":
                calls.append(message.get("params"))
                # The worker is waiting for this tool. The owning network thread must remain available.
                for path, payload, headers in [("/health", None, None), (MCP_PATH, body, auth)]:
                    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                    try:
                        connection.request("POST" if payload else "GET", path,
                                           json.dumps(payload) if payload else None, headers or {})
                        resp = connection.getresponse()
                        concurrent.append(resp.status)
                        resp.read()
                    finally:
                        connection.close()
            self.rfile = io.BytesIO(data)
            try:
                super().do_POST()
            finally:
                self.rfile = original

    demo.RequestHandlerClass = ObservedHandler
    thread = threading.Thread(target=demo.serve_forever, daemon=True)
    thread.start()
    try:
        invalid_requests = [
            ("missing authorization", body, {}, 403),
            ("wrong authorization", body, {"Authorization": "Bearer " + wrong_token}, 403),
            ("Origin header", body, {**auth, "Origin": "http://127.0.0.1:8212"}, 403),
            ("wrong MCP tool", {**body, "mcp_tool": "unknown"}, auth, 400),
            ("client tools", {**body, "tools": [{"type": "function", "function": {
                "name": "client_tool", "parameters": {"type": "object"}}}]}, auth, 400),
            ("streaming", {**body, "stream": True}, auth, 400),
        ]
        for label, payload, headers, expected in invalid_requests:
            status, _ = request(port, MCP_PATH, payload, headers)
            assert status == expected, f"{label}: expected HTTP {expected}, got {status}"
            assert not requests, f"{label}: contacted the MCP backend"
        print(f"{family}: rejected all invalid MCP requests without backend traffic")

        status, raw = request(port, MCP_PATH, body, auth)
        assert status == 200, f"MCP chat: expected HTTP 200, got {status} {raw[:160] if status != 200 else b''}"
        result = json.loads(raw)
        content = result["choices"][0]["message"]["content"]
        assert isinstance(content, str) and content.strip() == "42", "Expected final stock quantity 42"
        assert concurrent == [200, 429], f"Unexpected concurrent status codes {concurrent}"
        assert result["mcp"]["calls"] == 1, "Expected one reported MCP call"
        assert calls == [{"name": "lookup_stock", "arguments": {"sku": "A17"}}], \
            "Expected one demo lookup_stock call for SKU A17"
        print(f"{family}: MCP reply 42, verified one lookup_stock call for A17")

        count = len(requests)
        status, raw = request(port, "/health")
        assert status == 200 and raw.strip() == b"ok", "Expected normal health response"
        assert len(requests) == count, "Health endpoint contacted MCP backend"

        normal_body = {"temperature": 0, "max_tokens": 128,
                       "messages": [{"role": "user", "content": "Reply with only OK."}],
                       **settings}
        status, raw = request(port, "/v1/chat/completions", normal_body)
        assert status == 200, f"Normal chat: expected HTTP 200, got {status}"
        result = json.loads(raw)
        assert result["choices"] and "mcp" not in result, "Expected normal chat response without MCP"
        assert len(requests) == count, "Normal chat contacted MCP backend"
        print(f"{family}: normal health and chat endpoints passed without MCP")
    finally:
        demo.shutdown()
        thread.join()
        demo.server_close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("family", choices=["mistral5", "qwen4"])
    args = parser.parse_args()
    check(args.port, args.family)
