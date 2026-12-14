# What the interface needs from the engine

Written from `ui/`, for whoever owns `engine/serve.cu` and `engine/net.h`. The interface works today without any
of this; one item is the difference between shipping two processes and shipping one. Nothing here asks for work
inside a decode step, and nothing here is wanted on the engine thread: all of it belongs to the network thread,
at startup or between requests.

## 1. Hand out the interface's files (the one that matters)

**Ask.** `GET /` and `GET /<name>` serve a directory of static files, given on the command line
(`serve.exe <packed dir> <slots> [port] [--ui <dir>]`, defaulting to `ui/` beside the executable). Everything
under `/v1/` and `/health` keeps its current meaning.

**Why.** A browser page can only reach the engine from the engine's own origin, because the server sends no CORS
headers. Today that forces a second process between the page and the engine -- `ui/serve-ui.py`, which relays
every single token. The engine does no extra work for it, but the relay costs its own microseconds per token and
is an extra thing a person has to start and understand. With this route the install is one command and
`http://127.0.0.1:8212/` is the whole product.

**Shape.** In `Net::parse`, after the three existing routes and before the 404: if the method is `GET` or `HEAD`
and the path does not begin `/v1/` or `/health`, map `/` to `index.html`, reject any path holding `..`, a
backslash or a colon, read the file from the directory, and reply 200 with a type by extension (`.html`, `.css`,
`.js`, `.svg`, `.png`, `.woff2`), `Cache-Control: no-cache`; 404 if it is not there. About fifteen lines, on the
network thread, never during a step. The files are a few tens of kilobytes and could as well be read once at
startup and held in memory.

## 2. Or CORS, if the files are not to be served

**Ask.** `Access-Control-Allow-Origin` on every reply, and a 204 answer to `OPTIONS /v1/*` carrying
`Access-Control-Allow-Methods: GET, POST, OPTIONS` and `Access-Control-Allow-Headers: content-type`.

**Why.** It lets the page be served from anywhere, including a file the person opens by hand.

**Caution.** `Access-Control-Allow-Origin: *` on a loopback server means any page the person visits in that
browser can drive their engine and read what it writes. Better to echo the request's `Origin` only when it is
`http://127.0.0.1:<port>` or `http://localhost:<port>`. Item 1 is the safer answer and should be preferred;
this one is the fallback.

## 3. `GET /v1/info`

**Ask.** One JSON object of what is loaded, known at startup, computed never:

```json
{
  "model": "Qwen3.5-2B",
  "weights": "own format, 3.5 bits",
  "size_bytes": 1110000000,
  "context": 1024,
  "slots": 8,
  "device": "NVIDIA GeForce RTX 5090",
  "draft": true
}
```

Every field optional; the page uses what is there.

**Why.** Two things the interface cannot do today. First, say what is running: the first screen can only print
the model id `slipstream` from `/v1/models`, which tells a person nothing about which model, which weight format,
or how large. Second, know the context before it is exceeded. `ENGINE_CTX` defaults to 1,024 and the whole
conversation goes in the prompt, so an ordinary exchange overflows quickly; with `context` the page can warn and
offer to trim before sending, instead of only reacting to `400 the prompt does not fit in the context`.

**Status.** The page already asks for this endpoint on every connect and carries on silently when it 404s, so
adding it needs no change here. Until then the first load logs one 404 in the browser console.

## 4. The engine's own timings in the usage frame (small, optional)

**Ask.** In the frame sent when `stream_options.include_usage` is set, alongside `usage`:

```json
"timings": { "prefill_ms": 11.4, "decode_ms": 401.6, "decode_tokens": 631 }
```

**Why.** The page measures the time to first token from the moment it writes the request to the moment the first
frame arrives, so the figure carries the socket and, until item 1, the relay. The engine knows what it actually
spent. This is cosmetic rather than necessary -- measured against the stand-in server, the page's own rate
reproduces the paced rate to within a token per second -- so it is worth doing only if the numbers are ever meant
to be quoted from the interface rather than from `bench/`.

## 5. Things that are fine as they are, noted so they are not changed by accident

- The chat path ends every prompt with `<think>\n` unless `enable_thinking` is false, so a reply begins inside a
  reasoning block and closes it with `</think>`. The interface splits on exactly that. If the convention changes,
  the fold in `app.js` changes with it.
- A streamed frame is written per produced token **except** where the token completes no UTF-8 character, so
  frames can be slightly fewer than tokens. The interface counts frames while the answer runs and takes
  `usage.completion_tokens` as the final figure, so nothing is wrong -- but the final `usage` frame is the only
  exact count there is, and it only arrives when the client asks for it.
- Dropping the connection cancels the slot. That is how *stop* works, and it wants no endpoint of its own.
- `/health` is answered on the network thread and costs nothing. The interface asks for it only while the engine
  is down, backing off to twenty seconds, and never while a request is in flight. Please keep it that cheap.
- `top_p` of 0 forces greedy decoding whatever `temperature` says. The interface sends temperature, top_p and
  top_k on every request rather than leaning on the defaults, so this surprises nobody, but it is a sharp edge
  for anyone writing a client against the API.
