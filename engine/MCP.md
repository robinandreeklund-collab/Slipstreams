# Local MCP for native API clients

The Windows builds of Qwen4 and Mistral 5 can run a tool directly from
`POST /v1/mcp/chat/completions`. The built-in chat has a [separate browser client](../ui/README.md#local-mcp-tools).
Ordinary `/v1/chat/completions` requests keep their existing behavior. Rebuild the server after updating the source.

## Trust and limits

This route is off by default. Enable it only with a trusted, read-only tool. The token grants permission to run
that tool with **model-generated arguments**. No interactive confirmation occurs on the API route. Keep the token
private, validate arguments and enforce permissions in the MCP server. Treat prompts and tool results as untrusted.
Do not expose the engine through a public proxy. This token protects only the MCP route.

The server owner selects one tool and a fixed loopback endpoint. The caller must also name the tool.
Each request allows zero or one invocation and up to two model completions. A second or incomplete call is refused.
The server does not automatically retry. A timeout or disconnect cannot undo a submitted call.

## Try the read-only inventory demo

1. In a separate terminal at the repository root, run `python ui/mcp_demo.py --engine`.
2. In PowerShell, set the following variables before starting your usual Slipstream server in that shell.
   Keep the same environment for the API client. Use a fresh secret for each server session.

```powershell
$env:ENGINE_MCP_PORT = '8299'
$env:ENGINE_MCP_TOOL = 'lookup_stock'
$env:ENGINE_MCP_TOKEN = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
```

3. Use a client with the same secret. Adjust the engine port if needed.

```powershell
$headers = @{ Authorization = "Bearer $env:ENGINE_MCP_TOKEN" }
$body = @{
    mcp_tool = 'lookup_stock'
    messages = @(@{role='user'; content='Call mcp_lookup_stock once for SKU A17. Reply with only the stock quantity returned by the tool.'})
    temperature = 0
    max_tokens = 1024
} | ConvertTo-Json -Depth 6
$reply = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8212/v1/mcp/chat/completions' -Headers $headers -ContentType 'application/json' -Body $body
$reply.choices[0].message.content
$reply.mcp
```

Expect `42` and `{"calls":1,"tool":"lookup_stock"}`. The model sees the tool as `mcp_lookup_stock`.
Usage and token limits apply per completion. The response reports usage for the last completion.
To repeat the integration checks, stop the demo and leave the engine running with the same configuration.
Run `python tools/mcp_api_check.py 8212 mistral5` or replace `mistral5` with `qwen4`.
The check starts its own temporary inventory server on port 8299.

## Interface

- The native client uses WinHTTP to reach `http://127.0.0.1:<ENGINE_MCP_PORT>/mcp` with MCP version
  `2025-06-18`. JSON and SSE tool responses are supported. Redirects, proxies, cookies and upstream
  authentication are disabled. The API bearer token stays with the engine.
- Tool names use 1–60 ASCII letters, digits, underscores or hyphens. Tokens must be 32–256 bytes.
  Remove all three variables and restart the engine to disable the route.
- Only non-streaming model completions are supported here. Input and individual MCP responses are limited
  to 1 MiB. Tool text or structured output is limited to 64 KiB. Discovery reads at most eight pages.
- HTTP 400 indicates an invalid request, 403 missing or incorrect credentials or a browser Origin header,
  404 a disabled endpoint, 429 another MCP request in progress and 502 an upstream or model failure.
  The ordinary chat and health routes remain available while the worker waits for the tool.
