"""Tiny read-only MCP stdio demo server with newline-delimited JSON-RPC."""

import json
import os
import sys


PROTOCOL_VERSION = "2025-06-18"
INVENTORY = {"A17": 73, "42": 91}


def handle(message):
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None,
                "error": {"code": -32600, "message": "Invalid Request"}}

    method = message.get("method")
    if method == "notifications/initialized" or "id" not in message:
        return None

    response = {"jsonrpc": "2.0", "id": message["id"]}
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
            result = {"content": [{"type": "text", "text": str(INVENTORY.get(args["sku"], 0))}]}
    else:
        response["error"] = {"code": -32601, "message": "Method not found"}
        return response
    response["result"] = result
    return response


def main():
    if "ENGINE_MCP_TOKEN" in os.environ:
        sys.exit("MCP demo must not inherit ENGINE_MCP_TOKEN")

    for line in sys.stdin.buffer:
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            response = {"jsonrpc": "2.0", "id": None,
                        "error": {"code": -32700, "message": "Parse error"}}
        else:
            response = handle(message)
        if response is not None:
            sys.stdout.buffer.write(json.dumps(response).encode("utf-8") + b"\n")
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
