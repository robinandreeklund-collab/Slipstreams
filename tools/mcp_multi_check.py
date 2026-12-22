"""Check MCP HTTP and stdio routing and concurrent calls on a running engine.

The engine must already be configured with MCP servers named web and pipe.
The web server listens on port 8299, and pipe runs ui/mcp_stdio_demo.py.
"""

from concurrent.futures import ThreadPoolExecutor
import http.client
import io
import json
import os
from pathlib import Path
import re
import runpy
import threading


MCP_PATH = "/v1/mcp/chat/completions"


def request(port, body, auth, timeout=300):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST", MCP_PATH, json.dumps(body),
                           {**auth, "Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def assert_reply(status, raw, server_id, quantity):
    assert status == 200, f"{server_id}: expected HTTP 200, got {status} {raw[:160]}"
    result = json.loads(raw)
    content = result["choices"][0]["message"]["content"]
    assert isinstance(content, str) and content.strip() == quantity, \
        f"{server_id}: expected final stock quantity {quantity}, got {content!r}"
    assert result["mcp"]["server"] == server_id, f"Expected MCP server {server_id}"
    assert result["mcp"]["calls"] == 1, f"{server_id}: expected one reported MCP call"


def assert_two_calls(status, raw, label, quantities):
    assert status == 200, f"{label}: expected HTTP 200, got {status} {raw[:160]}"
    result = json.loads(raw)
    content = result["choices"][0]["message"]["content"]
    assert isinstance(content, str) and re.findall(r"\b\d+\b", content) == quantities, \
        f"{label}: expected final quantities {quantities}, got {content!r}"
    mcp = result["mcp"]
    assert mcp["calls"] == 2, f"{label}: expected two reported MCP calls"
    trace = mcp["trace"]
    assert isinstance(trace, list) and len(trace) == 2, f"{label}: expected two trace entries"
    for entry in trace:
        assert isinstance(entry, dict) and {"server", "tool", "round", "id"} <= entry.keys(), \
            f"{label}: invalid trace entry {entry!r}"
        assert entry["tool"] == "lookup_stock", f"{label}: unexpected tool {entry['tool']}"
        assert type(entry["round"]) is int, f"{label}: round must be an integer"
        assert isinstance(entry["id"], str) and entry["id"], f"{label}: invalid tool call ID"
    assert trace[0]["id"] != trace[1]["id"], f"{label}: duplicate call IDs"
    assert {entry["server"] for entry in trace} == {"web", "pipe"}, \
        f"{label}: expected calls to both servers, got {trace!r}"
    return [(entry["round"], entry["server"]) for entry in trace]


def check(port, family):
    if not 1 <= port <= 65535 or port in (1234, 8299):
        raise ValueError("Invalid engine test port")
    settings = {"mistral5": {"reasoning_effort": "low"},
                "qwen4": {"enable_thinking": False}}[family]
    token = os.environ.get("ENGINE_MCP_TOKEN")
    if not token:
        raise RuntimeError("ENGINE_MCP_TOKEN must be set")
    auth = {"Authorization": "Bearer " + token}
    body = {"mcp_tool": "lookup_stock", "temperature": 0, "max_tokens": 1024,
            "messages": [{"role": "user", "content":
                          "Call mcp_lookup_stock once for SKU A17. "
                          "Reply with only the stock quantity returned by the tool."}],
            **settings}
    web_body = {**body, "mcp_server": "web"}
    pipe_body = {**body, "mcp_server": "pipe"}

    joint = {**body, "mcp_servers": [{"server": key, "tool": "lookup_stock"} for key in ("web","pipe")]}
    del joint["mcp_tool"]
    joint["messages"] = [{"role": "user", "content":
                          "Call only mcp_pipe__lookup_stock once for SKU A17. "
                          "Reply with only the stock quantity returned by that tool."}]
    both = {**joint, "mcp_max_calls": 2, "messages": [{"role": "user", "content":
            "Call both mcp_web__lookup_stock and mcp_pipe__lookup_stock once each "
            "for SKU A17 before responding. Reply with the two returned stock quantities "
            "in web then pipe order, separated by a space."}]}
    dependent = {**joint, "mcp_max_calls": 2, "messages": [{"role": "user", "content":
                 "First call mcp_web__lookup_stock for SKU A17. Then use the returned stock "
                 "quantity converted to a string as the SKU for mcp_pipe__lookup_stock. "
                 "Reply with only the quantity returned by the second tool."}]}

    demo_path = Path(__file__).resolve().parents[1] / "ui" / "mcp_demo.py"
    make_server = runpy.run_path(str(demo_path))["make_server"]
    demo = make_server(8299, origin=None)
    calls = []
    web_entered = threading.Event()
    release_web = threading.Event()
    web_timed_out = threading.Event()

    class ObservedHandler(demo.RequestHandlerClass):
        def do_POST(self):
            original = self.rfile
            data = original.read(int(self.headers["Content-Length"]))
            message = json.loads(data)
            if message.get("method") == "tools/call":
                calls.append(message.get("params"))
                web_entered.set()
                # The engine's HTTP transport has a 30-second tool deadline.
                if not release_web.wait(timeout=25):
                    web_timed_out.set()
            self.rfile = io.BytesIO(data)
            try:
                super().do_POST()
            finally:
                self.rfile = original

    demo.RequestHandlerClass = ObservedHandler
    thread = threading.Thread(target=demo.serve_forever, daemon=True)
    thread.start()
    try:
        for label, payload in [("missing server", body), ("unknown server", {**body, "mcp_server": "unknown"}),
                               ("client argv", {**pipe_body, "argv": ["forbidden"]}),
                               ("duplicate alias", {**joint, "mcp_servers": joint["mcp_servers"][:1] * 2}),
                               ("mixed selectors", {**joint, "mcp_server": "pipe"})]:
            status, _ = request(port, payload, auth, timeout=3)
            assert status == 400, f"{label}: expected HTTP 400, got {status}"
        print(f"{family}: rejected all five invalid server selections", flush=True)
        for limit in (0, 9, -1, True, False, 1.5, "2", None, [], {}):
            status, _ = request(port, {**joint, "mcp_max_calls": limit}, auth, timeout=3)
            assert status == 400, f"mcp_max_calls={limit!r}: expected HTTP 400, got {status}"
        assert not calls, "An invalid request reached the HTTP tool"
        print(f"{family}: rejected invalid MCP call limits", flush=True)

        with ThreadPoolExecutor(max_workers=1) as executor:
            web_result = executor.submit(request, port, web_body, auth)
            try:
                for _ in range(120):
                    if web_entered.wait(timeout=1):
                        break
                    if web_result.done():
                        raise AssertionError(f"Web call ended early: {web_result.result()[0]}")
                assert web_entered.is_set(), "HTTP backend never entered tools/call"
                print(f"{family}: HTTP lookup is blocked while checking other requests", flush=True)

                status, _ = request(port, web_body, auth, timeout=3)
                assert status == 429, f"Same server: expected HTTP 429, got {status}"

                status, raw = request(port, pipe_body, auth, timeout=25)
                assert_reply(status, raw, "pipe", "73")
                assert not web_timed_out.is_set(), "HTTP tool was released by timeout before stdio completed"
                assert not web_result.done(), "HTTP completion finished before stdio completed"
                print(f"{family}: same server rejected with 429, stdio returned 73 during HTTP lookup", flush=True)
            finally:
                release_web.set()

            status, raw = web_result.result(timeout=300)
            assert_reply(status, raw, "web", "42")
            assert not web_timed_out.is_set(), "HTTP lookup timed out waiting for stdio to finish"
            assert calls == [{"name": "lookup_stock", "arguments": {"sku": "A17"}}], \
                "Expected one HTTP lookup_stock call for SKU A17"
            print(f"{family}: HTTP returned 42, both server IDs and single MCP calls verified", flush=True)
        status, raw = request(port, joint, auth)
        assert_reply(status, raw, "pipe", "73")
        assert len(calls) == 1, "The model called the wrong server"
        print(f"{family}: both tools offered together, pipe selected correctly", flush=True)

        status, raw = request(port, both, auth)
        schedule = assert_two_calls(status, raw, "joint lookup", ["42", "73"])
        assert [round_number for round_number, _ in schedule] in ([1, 1], [1, 2]), \
            f"joint lookup: unexpected round schedule {schedule!r}"
        expected_web_call = {"name": "lookup_stock", "arguments": {"sku": "A17"}}
        assert calls == [expected_web_call] * 2, "Expected one additional HTTP lookup for A17"
        print(f"{family}: joint lookup returned 42 and 73, schedule {schedule}", flush=True)

        status, raw = request(port, dependent, auth)
        schedule = assert_two_calls(status, raw, "dependent lookup", ["91"])
        assert schedule == [(1, "web"), (2, "pipe")], \
            f"dependent lookup: expected web then pipe in two rounds, got {schedule!r}"
        assert calls == [expected_web_call] * 3, "Expected one additional HTTP lookup for A17"
        print(f"{family}: dependent lookup returned 91, schedule {schedule}", flush=True)
    finally:
        release_web.set()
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
