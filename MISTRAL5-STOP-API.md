# Text stops in the Mistral 5 Nano API

Send a top-level `stop` field to `POST /v1/completions` or `POST /v1/chat/completions`. Use one nonempty string or an array of up to four nonempty strings. Each string may contain up to 1,024 UTF-8 bytes. Omit the field, send `null`, or send `[]` to disable matching for a request. This feature is available on the Mistral server. The Qwen server ignores this field.

## JSON completion

This PowerShell example uses the local server on port 8298. Read `choices[0].text` and `choices[0].finish_reason`.

```powershell
$body = @{
    prompt = 'The capital of France is'
    max_tokens = 32
    temperature = 0
    stop = @('.', "`n")
} | ConvertTo-Json -Compress

$res = Invoke-RestMethod -Uri 'http://127.0.0.1:8298/v1/completions' `
    -Method Post -ContentType 'application/json' -Body $body
$res.choices[0] | Select-Object text, finish_reason
```

## Streaming chat completion

Consume the `data:` events as server-sent events. Read visible text from `choices[0].delta.content` and reasoning separately from `choices[0].delta.reasoning_content`. The final choice contains the finish reason. With `include_usage` enabled, a usage event follows the final choice and precedes `[DONE]`.

```powershell
$body = @{
    messages = @(@{role = 'user'; content = 'Reply in the form Paris<END>.'})
    max_tokens = 128
    temperature = 0
    reasoning_effort = 'low'
    stream = $true
    stream_options = @{include_usage = $true}
    stop = '<END>'
} | ConvertTo-Json -Depth 6 -Compress

$body | curl.exe --no-buffer --header 'Content-Type: application/json' --data-binary '@-' `
    'http://127.0.0.1:8298/v1/chat/completions'
```

## Matching, usage, and cache

- Matching is case-sensitive and exact on generated visible UTF-8 text. It can span tokens or SSE fragments. A channel boundary releases any incomplete stop prefix and resets matching. Normal completion also releases any incomplete prefix. Raw completions with an active text stop replace malformed UTF-8 before matching.
- The first complete match ends the reply. If multiple matches end at the same text position, the longest wins. The response omits the matched text and the rest of the triggering token's visible text. The model must generate the sequence for a text stop to occur.
- A match returns `finish_reason: "stop"` even with `ignore_eos: true`. EOS can also return `"stop"`. Clients can use the completion budget to bound requests that never generate a stop sequence. Usage counts generated tokens through the token that triggered the stop.
- Send the full prompt or chat history on every request. When prompt reuse is configured, the server can reuse a matching input prefix after a stop. Usage reports the reused count in `prompt_tokens_details.cached_tokens`. The cache stores the input prefix, captured before generation.

## Request errors

An empty string or empty array element, a non-string value other than `null`, more than four entries or an entry over 1,024 bytes yields HTTP 400 with `error.type: "invalid_request_error"`. Malformed UTF-8 or invalid JSON string escapes in `stop`, such as an unpaired surrogate, also yield HTTP 400. Shape and size errors use a stop-specific message. Malformed JSON escapes may use the general invalid-body message. Correct the request and retry. The release regression verified that a rejected stop request leaves the HTTP connection usable.
