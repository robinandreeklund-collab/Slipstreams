# The Slipstream chat interface

The face of the engine: the page a person opens after installing it. Three files the server hands out as they
are -- `index.html`, `app.css`, `app.js`. No build step, no framework, no dependency, nothing
fetched from the web at runtime. Open it and it is already the thing.

## Running it

One command, and the engine is the whole product:

```
engine\serve.exe <packed dir> 8 8212
```

Then open `http://127.0.0.1:8212/`. The server reads these three files once at start and answers `/`, `/app.css`
and `/app.js` from memory; the page talks to the API on its own origin, which is what a browser requires.

**This is why there are exactly three files.** A request never names one: three paths map to three fixed names,
so nothing can be traversed. Anything the interface needs -- the mark, the icon -- is inlined rather than
fetched. Adding a fourth file means changing `engine/net.h`, so do not add one lightly.

Without a GPU, `python ui\mock-engine.py` stands in for the engine on the same port: the same SSE bytes, the same
`</think>` convention, the same `/v1/info`, the same three files, paced at the engine's measured 1,621 tok/s.
That is how the interface was built and checked. `--rate` and `--ttft` slow it down enough to watch, `--context`
makes the context small enough to overflow on purpose.

## Seeing it on a machine that has no engine

`ui\build-demo.bat` builds `slipstream-chat-demo.exe`, a single file that carries the three pages inside it and
answers the same API with a canned reply, paced token by token at 1,621 tok/s. It needs no card, no weights, no
Python and no install: double-click it and the browser opens on the interface. It binds loopback only, as the
engine does, and tries ports 8212 to 8219 so it never fights with a real one.

It is a way to look at the interface, nothing more. **No number it prints is a measurement.** It runs no model;
the rate is a stopwatch handing out a stored answer, and the figure it was given is what the engine did on an
RTX 5090 at one stream. The engine's real numbers come from `bench/`, never from here, and the demo says so in
its own console and in `/v1/info`, which reports `no card: this is the interface demo`.

`ui\mock-engine.py` is the other stand-in, for working on the page itself. It answers the same bytes
`serve.cu` writes and paces them at a rate you choose, and it can be made to misbehave on purpose, so the parts
of the page that exist for failures can be checked without a card:

| | |
|---|---|
| `--stuck` | replies with the repeating take, which is what the loop warning is for |
| `--tool-call read\|list\|write` | asks for a file before answering, in the frames `serve_q4.cu` writes |
| `--rate`, `--ttft`, `--context` | pace it, and give it a window small enough to run out of |

Give it a port nothing else is on, and check which process answers after you restart it. On Windows two
servers can hold the same loopback port at once, and requests are then split between them with no error from
either: a stale copy of the page kept being served here long after its replacement had started, which looked
exactly like a bug in the page. `netstat -ano` and the pid is the way to tell.

`ui\embed.py` turns the three files into `demo-assets.h`, which the build script regenerates each time, so the
demo cannot drift from the page the engine serves. Neither the header nor the exe is committed: both
are build output, and both are made from the three files that are.

## What it expects from the engine

Only what `engine/serve.cu` does:

| | |
|---|---|
| `POST /v1/chat/completions` | `messages`, `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `enable_thinking`, `stream: true`, `stream_options.include_usage` |
| server-sent events | `data: {...}` per token, `choices[0].delta.content`, `finish_reason`, a final `usage` frame, `data: [DONE]` |
| the usage frame | `prompt_tokens`, `completion_tokens`, and `ttft_ms` and `tokens_per_second` where the engine clocks itself |
| `GET /v1/info` | model, format, shape, context, slots, card. Every field optional |
| `drafter` in `/v1/info` | `serve_q4.cu` only: a draft model is loaded, so a request that has the engine to itself runs as blocks the drafter proposed. The page says so beside the model, because it is the difference between two rates on one model. It is a claim about speed and nothing else: the proposals are verified exactly, so the tokens are the ones plain decoding would have given |
| `GET /v1/models` | the model id, for the status line |
| cancelling | the page drops the connection; the engine's `drop()` cancels the slot |

It also sends three fields that `serve.cu` does not read and `serve_q4.cu` does. Both servers take the request
apart field by field and never ask for what they do not implement, so sending them costs nothing on a server
that has never heard of them:

| | |
|---|---|
| `reasoning_effort` | `off`, `low`, `high`, `xhigh`. Validated by `serve_q4.cu`; the OpenAI names are mapped onto it there |
| `tools` | available with an open folder or connected MCP server. The chat assembles complete or fragmented `tool_calls` by index and returns `tool` messages with matching IDs |
| `delta.reasoning_content` | read as thinking. `serve.cu` opens `<think>` in the prompt and the model closes it in the content; `serve_q4.cu` puts reasoning on a channel of its own. The page reads both, because reading only the first makes the Qwen4 server look as though it thinks in silence |

Nothing else is asked of it. One request per message, no polling while a request is in flight, no warm-up call,
and the numbers on screen are computed from timestamps the page already has.

## What it decides, and why

**It should feel fast, not say it is fast.** The engine's one real distinction is a single stream, so the
interface shows the rate and the time to first token in one quiet mono line under each answer -- grey, tabular
figures, no badge and no colour, except that the rate is in the project's teal while it is still moving. Under
it, dimmer, the engine's own clock says the same two figures as the engine measured them. A finished
conversation becomes its own log of what the engine did, and of what the socket cost. Nothing about it shouts.

**One answer is one sample, and the panel says so.** The line under an answer says what that answer cost; it
cannot say whether it was a good one. The panel on the right holds the whole conversation: median, highest and
lowest for the arrival rate, for the engine's own rate and for the time to the first token, the number of answers
each figure rests on, and a run chart of one point per answer with the median dashed behind it. Drift as the
context fills is what a median hides and what the chart is there for. It never averages across answers' tokens,
because a long answer and a short one are not one measurement, and it never folds the two clocks together --
each keeps its own column, and when a server sends no clock the column says so rather than quietly borrowing the
other. With a single answer it says *the one answer* and no median, since a median of one is that one number
wearing a better word. Nothing is asked of the engine for any of it: every figure is read back off what the page
already recorded as each answer settled, and the only work done while an answer arrives is one short line of
text, written in a frame that was going to be painted anyway. Above 1,100 px the page makes room and the
conversation re-centres; below that the panel floats over the margin, and the button in the bar puts it away.

**Tokens arrive faster than a screen refreshes.** At 1,621 tok/s a token lands every 0.62 ms; a browser repaints
every 8 to 16 ms. Writing to the DOM per token would mean about 1,500 layouts a second, and the page would
stutter -- the engine would look *slower* than it is. Arriving pieces are therefore collected in a string and the
DOM is written once per animation frame. The wire is still token by token. Nothing can paint that often, and
pretending otherwise is what makes fast engines look slow.

**Markdown is rendered once, not once per frame.** Re-rendering the whole answer as it grows is quadratic. The
text is split at blank lines outside code fences into settled blocks, rendered once and never touched, and an
open tail, which is the only part re-rendered. The renderer is about 60 lines: headings, fenced and inline code,
lists, quotes, rules, tables, emphasis, links. It escapes first and allows only `http`, `https`, `mailto` and
relative links.

**The first screen is the engine's status.** Before a conversation exists there is the mark, the name, and one
line of what is loaded -- the weight format, the shape, the context, the slots, the card -- read from
`/v1/info`. If the engine is not answering, that same line becomes the instruction, the one command to start it,
and the page keeps looking, backing off to twenty seconds. The empty state is the install's first diagnostic
rather than a decorative void, and there are no invented suggestion cards.

**Reasoning is folded, not hidden.** The chat endpoint ends every prompt with `<think>`, so each reply begins
inside a reasoning block; the page splits on `</think>`, puts the reasoning in a closed fold and the answer below
it. While the model is still thinking, the last words of the thought run along the fold, so the wait is never
dead air, and the fold settles into *Thought for 2.5 s*. The setting turns thinking off at the engine.

**The context is said, not discovered.** The engine holds the whole conversation in its context and reports how
large it is, so once a conversation has used about half of it the keyboard hint under the box gives way to
*646 of 1,024 tokens of context*, and past 85 % it says the oldest exchange has to go soon. If a request
overflows anyway, the page says so where the answer would have been and offers to drop the oldest exchange and
ask again -- or, when one message is too long by itself, to take it back into the box.

**One conversation.** No sidebar of saved chats: this ships with a local engine that remembers nothing between
requests, and a list of conversations would promise storage that is not there. The current conversation is kept
in `localStorage`, with image data in IndexedDB, so a reload restores the conversation. *New* clears it.

**The palette and the type are the project's**, as on the site: cool near-neutrals, one teal accent, IBM Plex if
it is installed and the system face otherwise. Light and dark both built, following the system unless told
otherwise. Numbers are monospaced and tabular so a changing rate does not make the line wiggle.

## Files, and the window they have to fit in

A document reaches the model as text in the prompt and by no other route. Nothing is asked of the engine: it is
never told a file was involved. What the page owes in return is honesty about the cost, because on a
4,096-token window a document is not a detail.

- Every chip carries what the file will cost before it is sent.
- A file too large is **cut on purpose**, against the room genuinely left after the conversation and the reply
  limit, and the chip afterwards reads *first 2,746 of 25,000 tokens*. A prompt silently missing its last two
  thirds is worse than one that says where it stops.
- When the engine reports `"vision": true` in `/v1/info`, attach PNG, JPEG or WebP images using the paperclip,
  drag-and-drop or paste. The page shows previews and sends the original image bytes as OpenAI-style
  `image_url` data URLs. Each request can contain up to four images, including history, of at most 4 MiB each
  and 12 MiB combined. The engine counts their context tokens. If vision is unavailable, the page asks you
  to switch engines or remove image attachments from the draft. Earlier sent images stay in the conversation.
- Other files whose text cannot be read here are named in the prompt with a note that they could not be read.
- The header bar is the same arithmetic made visible: exact where the engine has counted, estimated only for
  what has been typed since, and the characters-per-token ratio behind that estimate is calibrated against the
  engine's own `prompt_tokens` rather than guessed at. It fills while an answer arrives, because the answer
  spends the same window, and it turns when the reply limit no longer fits in what is left.

## The folder the model works in

The browser can hold a real handle to a folder, so this is page work. Two layers, and they are not the same
thing.

The **boundary** is the chosen folder minus a never-list — `.git`, `.env`, keys, `node_modules` — and it is
enforced on every call before any handle is opened. A path that tries to climb out is refused by its shape, not
by checking where it lands. Nothing outside reaches the model whatever anyone clicks, and a refusal says why,
so the model stops asking rather than guessing around it.

The **approval** is judgement, and it is spent only on writes. Reading inside the boundary is silent on
purpose: a dialog on every read is one nobody reads by the tenth time, and then the one that mattered goes
through too. The write dialog shows what would be written and lets the scope be widened before the answer is
given, which is the difference between one dialog and twenty.

The default folder mode is read only. File tools require a tool-capable engine such as Qwen4 or Mistral 5.

## Local MCP tools

Start the inventory demo from the repository root with Python 3. Replace the origin with
the exact scheme, hostname and port shown in the chat address bar, without a trailing slash.

```sh
python ui/mcp_demo.py --origin http://127.0.0.1:8212
```

1. Open the chat on the same machine. In **Settings → Local MCP servers**, keep
   `http://127.0.0.1:8299/mcp` and click **Connect**. Look for `lookup_stock`.
2. Ask “Use mcp_lookup_stock to check stock for SKU A17. Reply with just the quantity.”
3. Review the endpoint, tool and arguments. **Allow once** runs the lookup and returns **42**.
   **Refuse** sends a refusal to the model. Disconnect in Settings or reload the tab to remove the tools.

Enter another URL and click **Connect** again to add a server. Each row shows the endpoint,
its aliases and a separate **Disconnect** button. If two tools share a name, look for the suffix on the
second alias, for example `mcp_lookup_stock_2`. The chat preserves alias ownership in its tool history.
Verify the endpoint and arguments in the approval dialog.

The browser is the MCP client for chat. Connect only to a trusted
local server. Its descriptions and results go to the configured model. Results are saved in chat history.
Folder permissions apply only to built-in tools. Each MCP invocation needs approval, including retries.
Stopping an already submitted request cannot undo its effects.

Use loopback [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)
endpoints. Allow the chat origin via CORS, including OPTIONS, POST, Content-Type, MCP-Protocol-Version
and Mcp-Session-Id. For stateful servers expose Mcp-Session-Id and allow DELETE for session cleanup.
The client accepts JSON or SSE responses, up to 64 tools per server, 1 MiB per response, 30 seconds per request and
6,000 characters per tool result. It uses text or falls back to structured data. Reconnect to refresh the list.
For stdio use the [native engine API](../engine/MCP.md#run-http-and-stdio-together). Browser connections
do not support remote endpoints, authentication or binary results.

Run `python -B -m unittest discover -s ui -p "test_mcp*.py" -v` for the demo and browser tests.
The browser test uses a temporary Chrome profile and simulated model frames. Set
`SLIPSTREAM_TEST_MISTRAL_PORT` to an existing local Mistral test server port to exercise live completions
instead. Only the test fixture approves the demo lookup for A17 automatically in live mode.

## Tested against the real Qwen4 server

On 2026-12-15 the page was run against `serve_q4.cu` built from main (`3ef6198`) with a drafter, rather than
against the mock, because a mock written from the server's own source only proves the source was read the same
way twice. Four things were confirmed on the wire:

- The server hands out this page itself: *interface from ui/ (94 kB)*, ready in 13.6 s.
- `/v1/info` reports `drafter: true`, and the page says so beside the model.
- Reasoning really does come on its own channel. In one 123-frame reply, 120 frames carried
  `reasoning_content`, **none** carried `content`, and `<think>` did not appear at all -- so a page reading only
  `content`, which this one did until today, would have shown an empty answer to a question the model answered
  correctly.
- A tool call arrives whole, in a single frame, with `finish_reason: "tool_calls"` beside it and `role` in the
  same delta -- the first frame of the reply, not a last one assembled from fragments. The mock emits exactly
  the same frame, which is the point of having run this: the mock was written from the server's source, and
  until it was checked against the server it only proved that source had been read the same way twice.

One measurement was 905 tok/s at a single stream with 38 ms to first token, while the server's own log reported
the drafter confirming 72.6 % of its guesses at 5.62 tokens a block.

That run showed one figure where every other server shows two: `serve_q4.cu` sent no clock in its usage frame,
so the page could say only what it had observed. It was filed, and the engine answered it the same day
(`e1a3b35`). Run again against a build of that commit, the usage frame carries `ttft_ms`, `decode_ms` and
`tokens_per_second` on both the plain and the streamed path, and the page draws the second line it draws
everywhere else: *by the engine's clock 679 tok/s, 33.1 ms to first token*, under its own *as it arrived 1,306
tok/s, 58 ms*. The page read nearly twice the engine's rate on that answer because the browser tab was not on
screen and the stream arrived in batches -- the known direction of that error, and the reason both lines are
printed and labelled.

## Known edges

- A confident answer to a question the model only half read is the one failure the page cannot see. Nothing in
  the stream distinguishes it: there is no error, no short count, and `prompt_tokens` reports what the server
  chose to read rather than what the conversation sent, so the meter agrees with the server. One cause is known
  and fixed (a Qwen4 server built before `50ceed4`, running with a drafter, could drop the first 128 tokens of a
  prompt it had seen before), and *again* is exactly the shape of request that triggered it. A second cause was
  found on 2026-12-15 and fixed in `896548d`: a 2B server built between `bbcf3fe` and that commit read the
  DeltaNet meta ring at the wrong width, and drafted text drifted from plain text -- the engine deciding on
  different words, with nothing on the wire to show it. Seen on two cards: 3 of 6 prompts on a 5090, 2 of 6 on a
  5060 Ti, and 6 of 6 identical on that card after the fix. If an answer reads
  as fluent nonsense, rebuild the server from main before suspecting the model.
- The page's default temperature, 0.7, turns drafting off on the 2B and 9B. `serve.cu` takes its pair pass only
  when `sp.temp <= 0.0f` and the request is alone (`pair_want`, serve.cu:159), so every sampled request decodes
  plainly; `serve_q4.cu` has no such gate and drafts whenever one request has the engine. The settings panel says
  so beside the temperature, and carries no number: what follows is this document's claim, not the page's.
  Measured on another machine on 2026-12-15 and not taken here -- a 5060 Ti, sm_120, the 2B at `s3p5h`,
  `serve.exe` built at `fab4a11`, 8 slots, 4,096 context, thinking off, 400 tokens, one request at a time, the
  rate read from the engine's own `usage`, three runs of each of three prompts: medians 434, 441 and 438 tok/s at
  0.7 against 594, 640 and 589 at 0.
- An earlier pair from that machine, about 440 against 600 to 680, was written here and then labelled as measured
  on a broken drafter. That label was wrong and is withdrawn: the build already carried the fix for the draft
  head's unnamed tiles, which its report had said and this file misread. It did still predate the meta-ring fix,
  so its *text* could drift from plain decoding, but its *rates* stand and the retaken pair above agrees with
  them. What the fix is worth was measured separately on the same card: without it, temperature 0 gave 373 to 391
  tok/s, below plain decoding -- a drafter whose guesses never hold costs more than no drafter at all.
- Choosing a folder needs `showDirectoryPicker`, which Chrome and Edge have and Firefox and Safari do not. Where
  it is missing the control says so instead of offering a button that cannot work.
- A repeating take is caught by counting whole lines, so a model that loops within a line is not caught. Twelve
  of the same line is the threshold; the measured failure repeated one line 237 times, so the margin is wide.
  The scan runs when a line closes rather than on the animation frame, so a hidden tab still catches it.
- A chain of tool calls stops after six rounds, and says so rather than going quiet.
- The live token count counts server-sent frames, and a token that completes no UTF-8 character produces no
  frame, so it can run a token or two short mid-answer. The final figure uses the engine's own
  `usage.completion_tokens` and is exact.
- An answer also carries the settings it was produced with, where they were not the defaults. Two answers in one
  conversation can differ by a factor of three for no reason visible in the text, and the reason is usually that
  the reply limit moved or thinking went off; a reader comparing them should not have to remember what the
  settings were twenty minutes ago. It is recorded when the request goes out, not when it settles, because the
  settings can be changed while an answer is still arriving. Nothing is printed when nothing is off default.
- Two measurements are shown for every answer, labelled, and neither stands in for the other. *As it arrived* is
  the token count over the time between the first frame and the last, which is what a person received. *By the
  engine's clock* comes from the usage frame (`ttft_ms`, `tokens_per_second`) and excludes the socket, so it
  reads a little better by construction. Quietly swapping to it would make the page look faster without the
  engine being faster.
- The page's own figure is usually right and occasionally flattering. Measured on 2026-12-14, when the engine's
  one-stream figure was 1,571 tok/s and the stand-in was paced to match it; the numbers below are that day's and
  are not restated when the engine gets faster. A plain client doing the same arithmetic
  reads 1,571 to 1,578 against a stand-in paced at 1,571, one frame per read -- within 0.6 %. In a browser tab
  that is not on screen, where the browser delivers the stream in batches, the first delivery is late and the
  window therefore short: the same answer has read 1,741 against the engine's 1,569. The engine's clock does not
  move, which is the argument for showing both. The measurement and the rule it gives are written up for the
  whole project in `bench/results/measuring-from-a-page.txt`; `bench/` is still where the engine's numbers come
  from.
- Tables, headings, lists, quotes and fences are rendered; footnotes, definition lists, images and inline HTML
  are not.
- The engine's default context is 1,024 tokens (`ENGINE_CTX`), which an ordinary exchange fills quickly. The
  page says where it stands rather than hiding it, but a larger context is the engine's to give.

## Switching between models

The models on this machine do not fit on the card together, and each one needs its own build of the server
because the dimensions are compile-time constants. So switching models means stopping one engine and starting
another, and the page cannot do that by itself.

`switch.py` does it. It listens on its own port, holds a table of the models on this machine, and starts and
stops engines on one engine port. The chat page finds it, shows a model button in its header, and asks it to
switch. The page still talks straight to the engine: the launcher is never in the request path and never sees a
token, so nothing about the engine's speed changes.

    cp models.example.json models.json          # then put your own paths in it
    python switch.py --start 2b

    [switch] listening on http://127.0.0.1:8210/
    [switch] engines are served at http://127.0.0.1:8212/ - open that for the chat
    [switch] 3 models: 2b, 9b, q4

Open the engine port, not the launcher port: the page is served by whichever engine is running. The model button
appears in the header only while the launcher answers, so a package that does not ship one - the released
Windows build, for instance - looks and behaves exactly as it did before.

`models.json` is not committed, because it holds paths from your own disk. `models.example.json` is the shape.

| field | what it is |
| --- | --- |
| `id`, `label`, `note` | what the menu shows |
| `binary`, `weights` | the server built for this model, and its packed directory |
| `slots`, `env` | passed to the engine; `env` is where `V2_Q` and `ENGINE_CTX` go |
| `args` | only when the server does not take `<weights> <slots> <port>` |
| `page` | `false` for a server that does not serve the chat page |
| `cwd` | only when the engine should be run from somewhere other than the directory above this one |

Two things it will not do, both on purpose. It will not stop an engine it did not start, so an engine you ran
yourself in a terminal is safe from it; it says so and refuses rather than taking the port. And it will not
switch to a model whose server does not serve the chat page, because the page would have nothing to load after
the switch - it says which one and why. A refused switch leaves the engine that is running alone.

That first refusal would otherwise trap you, and did: closing the launcher's terminal kills the launcher and
leaves the engine running, and the next launcher sees an engine it has no record of starting, refuses it - and
you cannot switch again until you find the process and kill it yourself. So the pid of each engine started here
is written to `.switch-state.json`, and a later run takes a process back only when it is the one in that file
and it still holds the port. An engine someone else started is never adopted, which is the whole point.

The launcher's own page, at its port rather than the engine's, does the same from outside the chat. That is the
way in when nothing is running at all: with no engine up there is no chat page to open, because the engine is
what serves it.

Both show the seconds passing while a model loads, because the wait is not always short. Measured here with the
packs already in the file cache, the 2B came up in 2.1 s and the 9B in 3.3 s, the second including stopping the
2B. **Those are warm figures.** A first read of a 29 GB pack off disk is a different thing entirely, and it is
the case a progress figure is for; it has not been measured here, because evicting that much from the file cache
costs more than the number is worth. The waiting was tested against a stand-in that takes a known time instead.

The engine's own output goes to `engine-<id>.log` beside the launcher, so a model that fails to load can be read
about rather than guessed at - the launcher quotes its last line back at you, says how much of the card was free
at that moment, and says where the rest of the log is. The memory figure is read after the failure, not before:
this does not predict whether a model will fit, because it does not know what a model needs.

A switch stops the engine that is running before it starts the next, so a failed start used to leave the machine
with nothing running - and with no engine there is no chat page either. Whatever was there is put back, once,
and the message says so. Refusals that happen before anything is stopped, which is most of them, leave the
running engine strictly alone.
