# Local MCP for native API clients

The Windows builds of Qwen4 and Mistral 5 can run a tool directly from
`POST /v1/mcp/chat/completions`. The built-in chat has a [separate browser client](../ui/README.md#local-mcp-tools).
Ordinary `/v1/chat/completions` requests keep their existing behavior. Rebuild the server after updating the source.

## Trust and limits

This route is off by default. Enable it only with a trusted, read-only tool. The token grants permission to run
that tool with **model-generated arguments**. No interactive confirmation occurs on the API route. Keep the token
private, validate arguments and enforce permissions in the MCP server. Treat prompts and tool results as untrusted.
Do not expose the engine through a public proxy. This token protects only the MCP route.

The server owner selects one tool per trusted server. The caller must also name each allowed tool.
Set `mcp_max_calls` to an integer from 1 through 8. The default is 1 for compatibility.
This is a total invocation budget across all servers and rounds. Each model turn can request multiple
tools. The engine verifies call IDs, names, JSON argument objects and the remaining budget before
starting any tool in that turn. Each server must still validate arguments against its own schema.
Calls in one turn run concurrently across servers and sequentially on each individual server.
The engine returns results in the model's original order and lets it request dependent calls.
An over-budget turn fails with HTTP 502. Earlier rounds and other calls already submitted may have run.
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

Expect `42`, `mcp.calls = 1` and `mcp.server = "default"`. The model sees the tool as `mcp_lookup_stock`.
Usage and token limits apply per completion. The response reports usage for the last completion.
To repeat the integration checks, stop the demo and leave the engine running with the same configuration.
Run `python tools/mcp_api_check.py 8212 mistral5` or replace `mistral5` with `qwen4`.
The check starts its own temporary inventory server on port 8299.

## Run HTTP and stdio together

Use a new PowerShell session without `ENGINE_MCP_PORT` or `ENGINE_MCP_TOOL`. Configure up to eight
servers before launching the engine. A server ID is unique and uses 1–24 letters, digits, underscores
or hyphens. Invalid or mixed configurations disable the MCP route.

```powershell
$python = python -I -c 'import sys; print(sys.executable)'
$demo = (Resolve-Path ui/mcp_stdio_demo.py).Path
$env:ENGINE_MCP_TOKEN = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
$env:ENGINE_MCP_SERVERS = ConvertTo-Json -Compress -Depth 5 -InputObject @(
    @{id='web'; port=8299; tool='lookup_stock'}
    @{id='pipe'; argv=@($python,'-I','-B',$demo); tool='lookup_stock'}
)
```

Only the operator can configure commands. Use an absolute local path to a trusted Windows executable
and pass each argument separately. The engine starts the stdio process on demand for the request.
It exchanges newline-delimited JSON-RPC on stdin/stdout. The child runs with your user privileges.
Review its code and permissions before enabling it. This is not a sandbox.

With the same bearer header as above, add `"mcp_server":"pipe"` alongside `"mcp_tool":"lookup_stock"`
to select the stdio demo. It returns **73** for A17. Use `"mcp_server":"web"` for the HTTP demo
on port 8299, which returns **42**. Requests selecting different servers can overlap.

To let the model pick between two identically named tools, send this body to the same endpoint.

```json
{
  "messages": [{"role":"user","content":"First call mcp_web__lookup_stock for SKU A17. Then use the returned stock quantity converted to a string as the SKU for mcp_pipe__lookup_stock. Reply with only the quantity returned by the second tool."}],
  "mcp_max_calls": 2,
  "mcp_servers": [
    {"server":"web","tool":"lookup_stock"},
    {"server":"pipe","tool":"lookup_stock"}
  ],
  "temperature": 0
}
```

The engine reserves all selected servers together, discovers their schemas concurrently and offers
`mcp_<server>__<tool>` aliases. Aliases must be unique and fit 64 characters.
In this example the first lookup returns `42`. The stdio server uses SKU `"42"` to return `91`.
For two independent lookups, ask for SKU A17 on both servers in one turn. Expect `42` and `73`.
The model decides whether to issue both calls together or one at a time.

`mcp.calls` reports the number of invocations. Each entry in `mcp.trace` contains the call ID,
server, tool and one-based model round. Calls in the same round share the same round number.
The trace omits arguments and tool results. Single-call replies retain `mcp.server` and `mcp.tool`.
With no calls the trace is empty. Allow for up to `mcp_max_calls + 1` completions.

For the integration test, leave port 8299 free and run `python tools/mcp_multi_check.py 8212 qwen4`
or use `mistral5`. The test holds the HTTP lookup open until the stdio lookup has finished.

## Interface

- The native client uses WinHTTP to reach `http://127.0.0.1:<ENGINE_MCP_PORT>/mcp` with MCP version
  `2025-06-18`. JSON and SSE tool responses are supported. Redirects, proxies, cookies and upstream
  authentication are disabled. The API bearer token stays with the engine.
- Tool names use 1–60 ASCII letters, digits, underscores or hyphens. Tokens must be 32–256 bytes.
  Remove the MCP environment variables and restart the engine to disable the route.
- Only non-streaming model completions are supported here. Input and individual MCP responses are limited
  to 1 MiB. Tool text or structured output is limited to 64 KiB. Discovery reads at most eight pages.
- HTTP 400 indicates an invalid request, 403 missing or incorrect credentials or a browser Origin header,
  404 a disabled endpoint, 429 a selected server is busy or the worker limit was reached, and 502 an upstream or model failure.
  The ordinary chat and health routes remain available while the worker waits for the tool.
