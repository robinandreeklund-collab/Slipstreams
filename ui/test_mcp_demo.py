import json
import threading
import unittest
from http.client import HTTPConnection

from mcp_demo import PROTOCOL_VERSION, make_server


class MCPDemoTests(unittest.TestCase):
    def setUp(self):
        self.server = make_server(0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_port

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def request(self, method, data=None, origin="http://127.0.0.1:8212"):
        conn = HTTPConnection("127.0.0.1", self.port)
        headers = {"Origin": origin}
        if data is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, "/mcp", json.dumps(data) if data is not None else None, headers)
        response = conn.getresponse()
        body = response.read()
        conn.close()
        return response.status, json.loads(body) if body else None

    def test_initialize_and_tool_flow(self):
        status, body = self.request("POST", {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(status, 200)
        self.assertEqual(body["result"]["protocolVersion"], PROTOCOL_VERSION)
        _, body = self.request("POST", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(body["result"]["tools"][0]["name"], "lookup_stock")
        _, body = self.request("POST", {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "lookup_stock", "arguments": {"sku": "A17"}}})
        self.assertEqual(body["result"]["content"][0]["text"], "42")

    def test_preflight_notification_and_origin_guard(self):
        self.assertEqual(self.request("OPTIONS")[0], 204)
        self.assertEqual(self.request("POST", {"jsonrpc": "2.0", "method": "notifications/initialized"})[0], 202)
        self.assertEqual(self.request("POST", {"jsonrpc": "2.0", "id": 1, "method": "initialize"}, origin="https://bad.example")[0], 403)


if __name__ == "__main__":
    unittest.main()
