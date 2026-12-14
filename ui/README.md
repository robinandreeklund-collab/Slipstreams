# The Slipstream chat interface

The face of the engine: the page a person opens after installing it. Three files that the server can hand out as
they are -- `index.html`, `app.css`, `app.js`, 45 kB together. No build step, no framework, no dependency,
nothing fetched from the web at runtime. Open it and it is already the thing.

## Running it

The engine hands out no files of its own yet (see [ENGINE-REQUESTS.md](ENGINE-REQUESTS.md)), so a small Python
script puts the page and the API on one origin, which is what a browser requires:

```
engine\serve.exe <packed dir> 8 8212
python ui\serve-ui.py
```

That opens `http://127.0.0.1:8700/` and passes `/v1/...` and `/health` through to the engine on 8212. Both are
loopback only. `--port`, `--engine 127.0.0.1:8212` and `--no-open` change the obvious things.

The day the engine serves this directory itself, delete `serve-ui.py` and open the engine's own port: the page
addresses the API relatively and will not notice the difference.

Without a GPU, `python ui\mock-engine.py` answers in the engine's place -- the same SSE bytes, the same
`</think>` convention, paced at the engine's measured 1,571 tok/s -- which is how the interface was built and
checked. `--rate` and `--ttft` slow it down enough to watch.

## What it expects from the engine

Only what `engine/serve.cu` already does:

| | |
|---|---|
| `POST /v1/chat/completions` | `messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `enable_thinking`, `stream: true`, `stream_options.include_usage` |
| server-sent events | `data: {...}` per token, `choices[0].delta.content`, `finish_reason`, a final `usage` frame, `data: [DONE]` |
| `GET /v1/models` | the model id, for the status line |
| `GET /v1/info` | optional. Absent, the page says less and carries on |
| cancelling | the page drops the connection; the engine's `drop()` cancels the slot |

Nothing else is asked of it. One request per message, no polling while a request is in flight, no warm-up call,
and the numbers on screen are computed from timestamps the page already has.

## What it decides, and why

**It should feel fast, not say it is fast.** The engine's one real distinction is a single stream, so the
interface shows the rate and the time to first token in one quiet mono line under each answer -- grey, tabular
figures, no badge and no colour, except that the rate is in the project's teal while it is still moving. A
finished conversation becomes its own log of what the engine did. Hovering is not required to see it, and nothing
about it shouts.

**Tokens arrive faster than a screen refreshes.** At 1,571 tok/s a token lands every 0.64 ms; a browser repaints
every 8 to 16 ms. Writing to the DOM per token would mean about 1,500 layouts a second, and the page would stutter
-- the engine would look *slower* than it is. Arriving pieces are therefore collected in a string and the DOM is
written once per animation frame. The wire is still token by token. Nothing can paint that often, and pretending
otherwise is what makes fast engines look slow.

**Markdown is rendered once, not once per frame.** Re-rendering the whole answer as it grows is quadratic. The
text is split at blank lines outside code fences into settled blocks, rendered once and never touched, and an open
tail, which is the only part re-rendered. The renderer is about 60 lines: headings, fenced and inline code, lists,
quotes, rules, tables, emphasis, links. It escapes first and allows only `http`, `https`, `mailto` and relative
links.

**The first screen is the engine's status.** Before a conversation exists there is the mark, the name, and one
line saying what is loaded. If the engine is not answering, that same line becomes the instruction -- the two
commands to start it -- and the page keeps looking, backing off to twenty seconds. The empty state is the
install's first diagnostic rather than a decorative void, and there are no invented suggestion cards.

**Reasoning is folded, not hidden.** The chat endpoint ends every prompt with `<think>`, so each reply begins
inside a reasoning block; the page splits on `</think>`, puts the reasoning in a closed fold and the answer below
it. While the model is still thinking, the last words of the thought run along the fold, so the wait is never dead
air, and the fold settles into *Thought for 2.5 s*. The setting turns thinking off at the engine.

**One conversation.** No sidebar of saved chats: this ships with a local engine that remembers nothing between
requests, and a list of conversations would promise storage that is not there. The current conversation is kept
in `localStorage` so a reload does not lose it, and *new* clears it.

**The palette and the type are the project's**, as on the site: cool near-neutrals, one teal accent, IBM Plex if
it is installed and the system face otherwise. Light and dark both built, following the system unless told
otherwise. Numbers are monospaced and tabular so a changing rate does not make the line wiggle.

## Known edges

- The live token count counts server-sent frames, and a token that completes no UTF-8 character produces no
  frame, so it can run a token or two short mid-answer. The final figure uses the engine's own
  `usage.completion_tokens` and is exact.
- The time to first token is measured from the moment the request is written to the moment the first frame
  arrives, so it includes the socket and, until the engine serves these files, the relay in `serve-ui.py`.
- The rate is what the page observed, not what the engine reports: it is the token count over the time between
  the first frame and the last. Where the transport delivers several frames in one read -- which the relay does
  near the end of an answer -- the window shortens and the figure reads a few per cent high. Against the
  stand-in server paced at 1,571 tok/s the page shows 1,570 to 1,640. `bench/` remains where the engine's
  numbers come from; item 4 of ENGINE-REQUESTS.md would let the interface quote the engine's own instead.
- The context holds the whole conversation and defaults to 1,024 tokens (`ENGINE_CTX`). The page cannot know the
  limit until the engine offers `/v1/info`, so it reacts to the 400 instead: it says what happened and offers to
  drop the oldest exchange and ask again.
- Tables, headings, lists, quotes and fences are rendered; footnotes, definition lists, images and inline HTML
  are not.
- `/v1/info` does not exist yet, so the first load logs one 404 in the browser console. That is the page asking a
  question the engine cannot answer yet, not a fault.
