# The chat, designed as a finished product

This is a proposal, not a description. Most of what is below is not built. It is written down as one
complete design rather than a list of ideas so that the parts can be argued with, and so that each one
says what it would actually cost.

Every claim here about what the engine does or does not do was read out of the engine source, not
remembered. Where a number appears it was measured, and it says which run it came from.

## The three findings that shaped it

**The folder needs no new engine protocol.** The largest feature in this design is a model that can read
and work in a folder you choose. `serve_q4.cu` and `chat_q4.h` already implement the whole protocol for
it: a `tools` array in the request, a `# Tools` block encoded into the prompt, `<tool_call>` parsed back
out of the stream, `tool_calls` in the response and a `finish_reason` of `tool_calls`. Everything above
that — the thing that runs the tools, the path boundary, the approvals, the diffs — is page work and
touches nothing on the hot path. `serve.cu` implements none of it, which is the one gap, filed in
ENGINE-REQUESTS.md.

**4,096 tokens is the binding constraint, so it is drawn rather than hidden.** A context meter is a
first-class element of this design, not a detail in a settings panel. A 41-page PDF is about six times
the window. The thinking block is charged to the same window and is the part that runs away. A design
that lets people attach documents without showing them the budget is a design that produces confident
answers from two thirds of a document with nobody told which third is missing.

**Nothing animates the stream.** At the one-stream rate of 1,621 tok/s a token lands every 0.62 ms. A
150 ms fade would have 240 tokens inside it at once. Text appears; it does not fade in, slide up or type
itself, because the engine is already typing it faster than the screen refreshes. Any per-token
animation is a promise the hardware cannot keep, and it makes a fast engine look slow.

## The screens

**The chat.** A conversation column with the model and the context meter in the header, and a panel down
the right saying what is in the current answer: which files were read, how the window was spent, which
settings are not at their default, and what the model may and may not touch. Thinking arrives folded,
with its duration and token count on the fold. Each answer carries its own rate, time to first token and
token count — this engine's numbers are the reason to use it, so they are shown rather than buried.

**Folder access.** Two layers, deliberately not one. The *boundary* is technical and silent: outside it
nothing is readable, whatever the model asks and whatever anyone clicks. The *approval* is human
judgement, and it is asked for rarely enough that it still gets read. Reads inside the boundary are
silent by design; writes show their diff and wait. The grant's scope is editable at the moment of
approval, so a request for one file can be widened to its folder before Allow is clicked. A `never`
list (`.git`, `.env`, keys) is not a preference and no approval overrides it; the model is told those
paths exist and are closed, so it stops asking rather than guessing around them.

**Settings.** The full inventory, grouped by what it affects, each row marked by what it would take to
build. The test for a setting earning its place is that it changes an answer you can see, or that it
says no to something.

**Files and the window.** Documents, images, and the budget drawn to scale. Document text is pulled out
in the page and put in the prompt; the engine never learns a file was involved, so this needs no engine
change at all. When something does not fit, the page says what it dropped. Never a silent truncation.

**Motion.** One easing curve, three durations (120 ms, 200 ms, 320 ms), at most 8 px of travel. The only
thing that moves during an answer is the cursor. Motion is spent on the three state changes that are
genuinely slow or genuinely consequential: switching model, a tool asking permission, and the context
bar filling.

**What it would take.** The build order, and the honest ledger below.

## What has been built since this was written

The first three steps of the order below are built and in the page: the window drawn and calibrated, the
repetition warning, documents with an honest trim, and the folder with its boundary and its write approval.
Writing arrived with step three rather than after it, because the approval and the diff turned out to be the
same work as the boundary. Two protocol gaps closed on the way: the Qwen4 server puts reasoning on a channel of
its own, which the page had been dropping, and it returns tool calls whole rather than as fragments.

The folder is a Qwen4 feature, not a gap in the other two. Tool calling on the 2B and 9B is filed and queued
behind the Qwen4 speed work, and nobody has costed it, so this design does not assume it is coming. What else
is still only here, on paper: a repetition penalty, filed, and vision, which needs a different model rather
than a server field.

## The ledger

Runs today, unused by the page:

- Full tool calling, on Qwen4 (`serve_q4.cu`, `chat_q4.h`)
- `reasoning_effort`, validated as `xhigh | high | low | off`, with the OpenAI names mapped on
- `preserve_thinking` and `chat_template_kwargs`
- `/v1/info`, which is enough to name a model without being told

Page work only, no engine change:

- Document text in the prompt
- The context budget drawn to scale
- Noticing the model has gone in circles and offering to stop
- The thing that runs the tools, holds the boundary and writes the patches — the single largest piece of
  work in this design, and none of it is engine work

Needs the engine:

- The Qwen4 server serving the chat page (filed, accepted)
- A repetition penalty in the sampler (filed; its cost on the hot path is unmeasured)
- Tool calling on the 2B and 9B servers (filed; queued behind the Qwen4 speed work, and not costed)
- Images. No model here can see, and no server field would change that. The design says so rather than
  drawing a button that lies.

## The order to build it in

Each step is usable before the next one starts.

1. **The window, drawn.** Context meter, reasoning effort, the loop warning. No engine work, and it
   fixes the thing most likely to go wrong today.
2. **Documents.** Drop a file, see what fits, be told what was trimmed. Still no engine work.
3. **The folder, read only.** The tool host with writing switched off. Qwen4 only until the request
   above is answered. The boundary is built before anything is allowed to use it.
4. **Writing, with a diff.** Only once reading has been lived with for a while and the prompts have
   proved rare enough to still be read.

## What is deliberately not here

No repetition penalty is assumed. No vision is implied. No second model held resident — the models on
this card do not fit together, which is why switching reloads. No setting that exists only to look
configurable.
