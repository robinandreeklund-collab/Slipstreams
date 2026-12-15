# What the interface needs from the engine

Written from `ui/`, for whoever owns `engine/serve.cu` and `engine/net.h`. Kept as a record of what was asked,
what was built and what is deliberately not being asked for. Nothing here wants work inside a decode step.

## Done

**The Qwen4 server hands out the interface too** (`f69da38`). `serve_q4.cu` now serves `index.html`, `app.css`
and `app.js` and answers `GET /v1/info`, looked for in the same three places and read once at start, as
`serve.cu` does it. Asked for because the page could switch only between models whose server also served the
page, so switching to Qwen4 would have left the reader looking at a connection error; the launcher refused that
switch by hand, which was honest but was not the same as it working. The alternative from this side was to put
something in front of the engine that served the page and passed requests through, which is a copy of every
token on the hot path for a cosmetic reason. It reports one field `serve.cu` does not, `drafter`, which the
page does not yet show: a field beside the model name is read as a claim about the engine, and what this one
asserts has not been written down anywhere I can read.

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

**The engine's own timings in the usage frame** (`bc263a6`): `ttft_ms`, `decode_ms` and `tokens_per_second`
inside `usage`, from two clock reads a request and none a token. Shown on a second, dimmer line under each
answer, labelled as the engine's, beside what the page itself observed -- not in place of it. It earned its
place sooner than expected: in a browser tab that is not on screen the browser delivers the stream in batches,
the first delivery is late, and the page's own window is therefore short enough to read 1,741 tok/s where the
engine's clock said 1,569. A figure that does not move with the measurement path is worth having next to one
that does.

**The same clock on the Qwen4 server** (`e1a3b35`). `serve_q4.cu` ended a stream with the three token counts and
nothing else, so on the one model with a drafter -- the model where the two clocks differ most -- the page could
only say what it had observed. It now sends `ttft_ms`, `decode_ms` and `tokens_per_second` in the same frame,
under the same names and from the same two clock reads as `serve.cu`. Checked from this side on a build from
main on 2026-12-15: a plain request reported `ttft_ms` 27.76, `decode_ms` 11.73 and 1,363.5 tok/s; the streamed
frame carried all three; and the page drew its second line, *by the engine's clock 679 tok/s, 33.1 ms to first
token*, beneath its own *as it arrived 1,306 tok/s, 58 ms*. The gap ran the other way here, with the page
reading nearly twice the engine's rate, because the browser tab was not on screen and the stream arrived in
batches -- which is the argument for printing both and calling each what it is.

## Withdrawn

**CORS.** It was the fallback if the files were not to be served, and the files are served. It should stay
unbuilt: `Access-Control-Allow-Origin: *` on a loopback server lets any page the person happens to visit drive
their engine and read what it writes, and the fixed-name route gives the interface the same origin without that.
If a reason to allow another origin ever appears, echo only `http://127.0.0.1:<port>` and `http://localhost:<port>`
rather than `*`.

## Open

### `serve.cu` does not say it has a draft head, or what turns it off

`serve_q4.cu` reports `drafter` in `/v1/info` and the page says so beside the model. `serve.cu` reports nothing of
the kind, and its drafting is also conditional in a way the Qwen4 server's is not: the pair pass runs only when the
request is alone *and* `sp.temp <= 0.0f` (`pair_want`, serve.cu:159). So the page's default temperature of 0.7 turns
it off, and neither the page nor the person at it can see that happen.

**What is needed:** a field in `/v1/info` that says both things -- whether a draft head is loaded, and that it runs
only for greedy requests. A string rather than a bool would carry it, for instance `"drafter":"greedy"` beside the
Qwen4 server's `"drafter":true`.

**Why it belongs in the engine:** only the engine knows whether `mtp.bin` was found and `SERVE_PAIR` left on. The
page can read `format` and guess which server it is talking to, but a guess printed beside a speed claim is worse
than saying nothing.

**What it is worth:** small but cheap. Today the panel states the rule as prose, which is right for both servers
but ages badly -- it is true of the engine as it stands on 2026-12-15, not of a field the page can read. With the
field, the page could say it only where it applies, and could stop saying it the day the gate goes.

### A repetition penalty in the sampler

`Samp` carries temperature, `top_p` and `top_k` and nothing else, so there is no way to damp a model that starts
repeating itself. Measured on the 2B at temperature 0.7 and `top_p` 0.95, context 8,192: asked to name an SI base
unit "in three words", the model produced 605 lines of reasoning, 49 of them distinct, one repeated 237 times, and
hit the reply limit at 8,155 tokens with no answer at all. The same question with `enable_thinking: false` was
answered in four tokens.

What the interface needs: one more field on `Samp` and one more key parsed beside `temperature` -- a presence or
repetition penalty over the tokens already produced. Either shape is fine; `repetition_penalty` (divide the logit
of a seen token) and `presence_penalty` (subtract a constant) are both conventional and the page can send either.

Why it belongs in the engine rather than the page: the page cannot stop a loop without dropping the connection,
which throws away the answer. The only place that can is the sampler, and the sampler already has the token
history it would need.

Why it matters now: this is the first thing a person meets in the Windows beta. A chat that sometimes produces no
answer at all, on an ordinary question, is a worse first impression than a chat that is slower. The beta ships
with a note telling people to turn reasoning off when it happens, which works, but it is a workaround for a
missing knob.

Not urgent, and not mine to size: a penalty touches the sampler kernel on the hot path, and the engine's whole
point is that nothing unnecessary happens there. If it costs a measurable amount per step it may not be worth it,
and that is a measurement rather than an opinion.

### Tool calling on the 2B and 9B servers

`serve_q4.cu` and `chat_q4.h` have the whole thing already: a `tools` array in the request, a `# Tools` block
encoded into the prompt, `<tool_call>` parsed back out of the stream, `tool_calls` in the response and a
`finish_reason` of `tool_calls`. `serve.cu` has none of it, so a chat that lets the model read a folder is a
Qwen4-only feature, and switching to the 2B or 9B would take the capability away mid-conversation.

This matters because the interface design puts a workspace folder at the centre of what the chat is for, and
everything above the engine — the tool host, the boundary, the approvals, the diffs — is page work that needs no
engine change at all. The protocol is the only missing piece, and it exists; it is on the other server.

I do not know how much of `chat_q4.h` transfers to the older chat path, and I am not going to guess at the cost:
the encode happens once per request, not per token, so my expectation is that it costs nothing in the decode loop,
but that is exactly the kind of expectation this project checks rather than assumes. If it is cheap, the chat gets
its largest feature on every model. If the two chat paths are too different for it to be worth it, say so and the
design will mark the folder as a Qwen4 feature rather than a missing one.

**Answered, 2026-12-14: queued, and not sized.** The engine side has it behind the Qwen4 speed work, which the
user set as the priority. That is not a judgement that the two chat paths are too far apart -- nobody has
costed it -- so this entry stays open rather than moving to Withdrawn. In the meantime the folder is described
everywhere as a Qwen4 feature, which is what it is, and not as a gap in the others.

## Standing notes: fine as they are, not to be changed by accident

- The chat path ends every prompt with `<think>\n` unless `enable_thinking` is false, so a reply begins inside a
  reasoning block and closes it with `</think>`. The interface splits on exactly that. If the convention
  changes, the fold in `app.js` changes with it.
- A streamed frame is written per produced token **except** where the token completes no UTF-8 character, so
  frames can be slightly fewer than tokens. The interface counts frames while the answer runs and takes
  `usage.completion_tokens` as the final figure -- the only exact count there is, and it arrives only when the
  client sets `stream_options.include_usage`.
- Dropping the connection cancels the slot. That is how *stop* works, and it wants no endpoint of its own.
- A prompt the Qwen4 server had already seen could lose its first run of up to 128 tokens when the server ran
  with a drafter, which produced a fluent answer to a question it had not fully read. Fixed on main in
  `50ceed4`; recorded because of what triggers it. *Again* re-sends a prompt the server has just seen, and a
  conversation re-sends a growing prefix of itself on every turn, so the chat is the shape of request that hits
  this hardest, not an unusual one. **The page cannot detect it.** A missing prefix produces no error, no short
  count and no stall: `prompt_tokens` is whatever the server decided to read, so the meter agrees with the
  server rather than with the conversation. An answer that reads as confident nonsense, especially to a repeated
  question, means rebuild the server from main before blaming the model or the page.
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
