# Tool choice in the Mistral 5 Nano RC3 API

This guide applies to the internal RC3 Mistral server and its ordinary `POST /v1/chat/completions` endpoint. Declare a callable function in the top-level `tools` list. The response describes model-generated tool calls for the client to handle. Managed MCP uses a separate endpoint and policy.

| Request field | RC3 behavior |
|---|---|
| Omitted or null `tool_choice`, or `"auto"` | The model receives the declared schemas and decides whether to call a tool. |
| `tool_choice: "none"` | The server validates supplied schemas and leaves tools out of the model prompt. If the model attempts a call, the reply terminates with `finish_reason: "stop"` and emits no tool call. Usage includes the triggering token. |
| `"required"` or a named tool-choice object | HTTP 400 before queueing. |
| Omitted or null `parallel_tool_calls`, or `true` | Multiple model-generated calls are allowed. |
| `parallel_tool_calls: false` | HTTP 400 before queueing, including with `tool_choice: "none"`. |
| Other values of these fields | HTTP 400. |

Completed tool exchanges in earlier messages remain part of the chat history. With `none`, continuing a final assistant prefix that is itself a tool call returns HTTP 400.

## JSON request

This example declares a fictitious tool and inspects the reply. Its UTF-8 request uses Swedish argument values.

```powershell
$body = @{
    messages = @(@{
        role = 'user'
        content = 'Anropa registrera_demo med stad Göteborg och text Åsa äter räksmörgås.'
    })
    tools = @(@{
        type = 'function'
        function = @{
            name = 'registrera_demo'
            description = 'Registrera en fiktiv post för ett formattest.'
            parameters = @{
                type = 'object'
                properties = @{
                    stad = @{type = 'string'}
                    text = @{type = 'string'}
                }
                required = @('stad', 'text')
                additionalProperties = $false
            }
        }
    })
    tool_choice = 'auto'
    max_tokens = 128
    temperature = 0
    reasoning_effort = 'low'
} | ConvertTo-Json -Depth 10 -Compress

$res = Invoke-RestMethod -Uri 'http://127.0.0.1:8298/v1/chat/completions' `
    -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($body))
$res.choices[0].message.tool_calls
```

A completed tool call has a call ID, type, name and a string in `function.arguments`. Parse the argument string as JSON. With `stream: true`, accumulate `choices[0].delta.tool_calls` by tool index and concatenate argument fragments in event order. Read the terminal choice before dispatching an application action. An argument can be incomplete when generation reaches the token budget. [Text stopping](MISTRAL5-STOP-API.md) matches generated visible text and leaves tool arguments intact.

For rollback details, see [Return to RC2](MISTRAL5-STAGING.md#return-to-rc2). RC2's ordinary chat route ignores the selector and parallel-call fields.
