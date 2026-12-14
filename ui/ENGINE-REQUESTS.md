# What the interface needs from the engine

Written from `ui/`, for whoever owns `engine/serve.cu` and `engine/net.h`. Kept as a record of what was asked,
what was built and what is deliberately not being asked for. Nothing here wants work inside a decode step.

## Done

**The engine hands out the interface** (`c004302`). `GET /`, `/app.css` and `/app.js` answer from three strings
read once at start; a request never names a file, so there is no path from the network to the file system. That
is better than what was asked for -- the original request described a directory and a traversal guard, and three
fixed names need no guard at all. The install is one command, and the relay process that used to sit between the
page and the engine is deleted.

**`GET /v1/info`** (`c004302`), measured from the running process rather than assumed:

```json
{"model":"slipstream","format":"s3p5h","hidden":2048,"layers":24,"vocab":248320,
 "context":1024,"slots":8,"device":"NVIDIA GeForce RTX 5090","multiprocessors":170,"memory_gb":31.8}
```

The first screen now says what is loaded, and `context` did more than expected: the page can state how much of
the context a conversation has spent and warn before it runs out, instead of only reacting to
`400 the prompt does not fit in the context`.

## Withdrawn

**CORS.** It was the fallback if the files were not to be served, and the files are served. It should stay
unbuilt: `Access-Control-Allow-Origin: *` on a loopback server lets any page the person happens to visit drive
their engine and read what it writes, and the fixed-name route gives the interface the same origin without that.
If a reason to allow another origin ever appears, echo only `http://127.0.0.1:<port>` and `http://localhost:<port>`
rather than `*`.

## Open, and honestly not needed

**The engine's own timings in the usage frame** -- `"timings": {"prefill_ms": …, "decode_ms": …}` alongside
`usage`. This is a *would like*, not a *need*, and it is the only thing left on the list.

The page measures the rate as the token count over the time between the first frame and the last, and the time to
first token from writing the request to the first frame. With the relay gone, that reproduces the stand-in
server's paced 1,571 tok/s as 1,570 to 1,575 -- within a quarter of a per cent -- so the figures on screen are
already honest about the engine rather than about the transport. The only thing engine-side timings would buy is
the right to quote the interface's numbers as the engine's, and `bench/` already holds that right. Build it if
it is nearly free; do not spend a session on it.

Nothing else is wanted. The API as it stands is enough for the interface to be what it should be.

## Standing notes: fine as they are, not to be changed by accident

- The chat path ends every prompt with `<think>\n` unless `enable_thinking` is false, so a reply begins inside a
  reasoning block and closes it with `</think>`. The interface splits on exactly that. If the convention
  changes, the fold in `app.js` changes with it.
- A streamed frame is written per produced token **except** where the token completes no UTF-8 character, so
  frames can be slightly fewer than tokens. The interface counts frames while the answer runs and takes
  `usage.completion_tokens` as the final figure -- the only exact count there is, and it arrives only when the
  client sets `stream_options.include_usage`.
- Dropping the connection cancels the slot. That is how *stop* works, and it wants no endpoint of its own.
- `/health` is answered on the network thread and costs nothing. The interface asks for it only while the engine
  is down, backing off to twenty seconds, and never while a request is in flight. Please keep it that cheap.
- `top_p` of 0 forces greedy decoding whatever `temperature` says. The interface sends temperature, top_p and
  top_k on every request rather than leaning on the defaults, so this surprises nobody here, but it is a sharp
  edge for anyone else writing a client.
- The engine chooses a different output head above sixteen streams. The API and the tokens are identical, so the
  interface neither sees it nor shows it. Recorded because it is the kind of thing a page would be tempted to
  display, and at one stream -- which is what this interface is -- there is nothing to display.
- Three fixed file names means the interface is three files. Anything it needs is inlined. A fourth file would
  need `engine/net.h` to change, which is a good reason not to want one.
