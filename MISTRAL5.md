# Mistral 5 Nano in Slipstream: where it stands

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`
(95.2B parameters, 6.7B active a token; 63.3 GB in four shards; Mistral 5 Ecosystem Open-Weight License).
State of 2026-12-21. The sections below are a log in the order of the work: each says what was true at its date, and a
later one may replace it. "What is there" and "Commands" are kept current.

## What is there

| Part | File | Proof |
|---|---|---|
| Tokenizer (Tekken) | `engine/tok.h`, `tools/make_tok.py` | 17,504 strings, 1,135,042 tokens, 0 mismatches against `mistral_common` 2.0.0rc1 (`tools/tok_suite.py`) |
| Chat protocol | `engine/chat_m5.h` | 3,000 conversations, 448,742 tokens, 0 mismatches; 6,581 assistant turns read back, 0 mismatches (`tools/check_chat_m5.py`) |
| Reference forward pass | `tools/m5_ref.py` | written from the published reference implementation's source; gives correct, sensible text on the real weights |
| Packer | `engine/pack_m5.py` | `m5.bin` 8,897,626,112 bytes, 1,193 tensors, 37 s; all tensors and all 14,848 experts equal the reference's decoding, 79,340 checks, 0 failed (`tools/check_pack_m5.py --all`, 706 s) |
| Engine | `engine/m5.cu` | rounding off: 912 of 912 first choices as the reference; rounding on: inside the reference's own spread ("The rule for a build") |
| Server | `engine/serve_m5.cu` | `/v1/completions` and `/v1/chat/completions`, streamed. ONE REQUEST AT A TIME: requests that arrive together wait in a queue |
| Writing with drafts (`--spec`, off unless given) | `engine/m5.cu`, `engine/copy_draft.cuh` | the release's own MTP block and a copy of earlier text; the text is the one written without drafts |
| More than 2,048 positions | `engine/m5.cu` | "Past 2,048 positions", at the end |

The routed experts (49.6 GB, MXFP4) are not copied to a new file: the pack holds an index into the release's shards. The
server locks them in host memory at its start (47.9 GB) and keeps the most used of them on the card.
Not there: images, and more than one request at a time.

## The fixed prompts

Ids in `<packed dir>/fixed-prompts.txt`: three chat requests at reasoning effort low ("What is the capital of France?
Answer in one short sentence.", "Write a Python function that returns the n-th Fibonacci number.", "Vad heter Sveriges
huvudstad?") and the plain continuation of "The capital of France is".

Reference, greedy, CPU: " Paris. It is the largest city in France and one of the most populous" for the continuation;
the chat requests open `[THINK]` and reason correctly about the question, in terse English, also for the Swedish one.
About 8 to 10 s a token.

## Engine against reference (RTX 5090, 2026-12-19 20:15 to 20:24)

Build: `nvcc -O3 -std=c++17 -arch=sm_120 -fmad=false <flags of m5-dims.txt> -I engine -o m5.exe engine\m5.cu`, about 10 s.

| Test | Result |
|---|---|
| Tiny synthetic release (`tools/m5_tiny.py`), rounding off | 212 tensors within 1e-5, the same greedy tokens |
| Tiny, rounding on | the same greedy tokens; tensors drift apart from the second greedy step |
| Real model, rounding off (`--no-bf16 --no-act-quant --no-kv-quant`), continuation prompt, 6 + 16 tokens | 6,239 tensors within 1e-3 (typically 1e-6), the same experts chosen, 16 of 16 greedy tokens equal |
| Real model, rounding on, the four prompts | equal greedy tokens up to the first difference: 14 of 16, 34 of 48, 6 of 40, 27 of 40 |

Every one of the four differences is at a near tie: the reference's margin between its first and second choice there was
0.06, 0.18, 0.23 and 0.13 logits, and the engine's logits are 0.1 to 0.4 from the reference's at the same context.
Why: tokens 0 and 1 are bit-identical through the layers. At token 2, four of 3,072 values of the first norm land one
BF16 step away (a sum in another order than PyTorch's), and from there the roundings of the following layers flip.
That is noise at the level of the model's own rounding, not an error of arithmetic; a CPU reference in PyTorch cannot be
matched token for token with the rounding on, and neither can the published GPU kernels.

Time a token about 0.5 to 0.8 s (41 s for 28 + 48 tokens, loading included); 8.6 GB on the card at most (sampled every 5 s).

## The measure with the rounding on (2026-12-19, 22:05 to 22:17)

Token-for-token equality holds with the rounding off and cannot hold with it on, so with it on the proof is a measure:
over a forced text (`tools/m5_measure_text.txt`, our own, 912 tokens with the start token: English prose, Swedish,
Python, arithmetic, a recipe) every position's logits from two runs are compared by `tools/measure_m5.py`.
These numbers are the engine against our reference, not against the published implementation.

| Comparison | Equal first choice | KLD mean | KLD median | KLD max | Margin where they differ (median, largest) |
|---|---|---|---|---|---|
| Reference, 8 threads, against reference, 1 thread (the floor) | 865 of 912, 94.85 % | 0.00958 | 0.00308 | 0.50 | 0.159, 1.08 |
| Engine against reference, 8 threads | 870 of 912, 95.39 % | 0.00951 | 0.00401 | 0.13 | 0.137, 0.646 |
| Engine against reference, 1 thread | 869 of 912, 95.29 % | 0.00969 | 0.00395 | 0.31 | 0.077, 0.611 |

The engine is on the floor: the reference differs from itself, run with another number of threads, as much as the
engine differs from the reference. Nothing in this measure points to an error left in the engine.

By kind of text, equal first choice and mean KLD, engine against reference and then the floor (the parts are small,
so a few points between them is chance):

| Kind | Positions | Engine | Floor |
|---|---|---|---|
| English prose, first part | 290 | 95.2 %, 0.0102 | 95.9 %, 0.0089 |
| Swedish | 155 | 96.8 %, 0.0137 | 91.6 %, 0.0123 |
| Python and its explanation | 159 | 94.3 %, 0.0073 | 95.6 %, 0.0060 |
| Arithmetic | 104 | 98.1 %, 0.0044 | 98.1 %, 0.0040 |
| Recipe | 103 | 98.1 %, 0.0053 | 97.1 %, 0.0038 |
| English prose, last part | 101 | 90.1 %, 0.0141 | 90.1 %, 0.0247 |

Times: reference 5 min 11 s with 8 threads and 6 min 41 s with 1 thread (CPU, low priority), engine 358 s
(0.39 s a token, 9 s to load).

    python -I tools/m5_ref.py --release <release> --ids <ids of the text> --keep-weights --threads 8 --all-logits --dump-only logits --dump <ref8>
    python -I tools/m5_ref.py ... --threads 1 ... --dump <ref1>
    m5.exe <packed> --ids @<file of ids> --all-logits --dump-only logits --dump <engine>
    python -I tools/measure_m5.py <ref8> <engine>

With the rounding off in both (`--no-bf16 --no-act-quant --no-kv-quant`, 22:22 to 22:28, reference 5 min, engine
352 s): the same first choice at 912 of 912 positions, KLD 0.00000 at every one (below 5e-6), in every kind of text.
Largest difference in the logits 5.4e-4 (relative 1.7e-5), in the final normed state 3.2e-3 (relative 2.2e-5). So
what separates the two runs with the rounding on is the rounding's own flips and nothing else.

## Speed of this first version (2026-12-19, 22:48 to 23:04)

This version exists to be right, not fast: one token at a time, sums in double precision, the routed experts copied
from the release's files for every token. The numbers say where it stands, nothing more. One stream, greedy, rounding
on, RTX 5090, nothing else running; the command-line tool, not a server.

| What | Result |
|---|---|
| Writing, the four fixed prompts, 64 tokens each, three rounds, time after the first token | median 2.54 tokens/s, 2.48 to 2.61 (rounds 2 and 3 alone: median 2.55; round 1 was 1 to 3 % slower and began while another job used the CPU) |
| Reading a prompt of 912 tokens | 2.88 tokens/s (316 s); 2.0 to 2.3 on prompts of 6 to 28 tokens |
| From start to the first token, 28-token prompt | 20 to 23 s: 8.2 to 10.4 s to load `m5.bin` and set up, 12 s for the prompt |
| Memory on the card at most | 8.7 GB with 1.1 GB of other use (7.20 GB of weights) |

The three rounds wrote the same tokens for every prompt.

Where a token's 398 ms go (`--time`, prompt 1, 92 tokens; each stage then waits for the card):

| Stage | ms a token | Share |
|---|---|---|
| Expert products (280 experts, two products each) | 139 | 35 % |
| Experts from the files to the card (0.94 GB a token; file cache warm) | 106 | 27 % |
| GDP mixers (32) | 73 | 18 % |
| Shared experts (28) | 23 | 6 % |
| Head (262,144 rows) | 17 | 4 % |
| Routers and latent projections | 16 | 4 % |
| Sparse attention (8) | 10 | 2 % |
| Dense feed-forward (4) | 7 | 2 % |
| Rest | 5 | 1 % |

## How unevenly the experts are used (from the 912-token run, `tools/m5_experts.py`)

The card has room for about 45 % of the routed experts (230 of 512 a layer). A chosen expert that is not there has
to come from host memory, 3.3 MB each. Counted on the forced text's 912 tokens, 280 choices a token:

| Share of experts, most used first | Share of the choices they take, by layer: smallest, median, largest |
|---|---|
| 20 % | 45 %, 73 %, 82 % |
| 30 % | 58 %, 85 %, 92 % |
| 45 % | 74 %, 94 %, 98 % |
| 60 % | 85 %, 98.5 %, 99.9 % |

Choices a token that are not on the card with 45 % kept there, mean and 90th percentile:

| How the kept set is chosen | Not on the card | At an assumed 20 GB/s |
|---|---|---|
| By use in this same text (the answer is in the question) | 24.5 (8.7 %), p90 47 | 4.1 ms, p90 7.9 |
| On the first half, tried on the second | 71.3 (25.5 %), p90 160 | 11.9 ms, p90 26.7 |
| On the other kinds of text, tried on: prose, Swedish, recipe | 40 to 49 (14 to 17 %) | 6.6 to 8.1 ms |
| ... tried on arithmetic | 62.9 (22.5 %) | 10.5 ms |
| ... tried on code | 125.2 (44.7 %) | 20.9 ms |
| The most recently used kept, second half | 29.3 (10.5 %), p90 53.5 | 4.9 ms, p90 8.9 |
| ... by kind: Swedish 18.8, recipe 22.5, arithmetic 24.9, prose 26 to 35, code 40.7 | 6.7 to 14.5 % | 3.1 to 6.8 ms |

A fixed set chosen beforehand fits the text it was chosen on and misses badly on another kind (code: 45 %); keeping
the most recently used holds 7 to 15 % for every kind. With the 5 to 8 ms estimated for everything else, bringing the
missing experts over at 20 GB/s gives about 78 to 101 tokens/s for the recently-used rule and 50 to 59 for the fixed
set tried on new text. So 125 to 200 tokens/s is not reached by copying alone; it needs the missing experts'
products done where the weights are (on the CPU), or fewer bytes an expert.

This is a small sample: 912 tokens of one mixed text, in which a layer leaves 4 to 195 of its 512 experts unused.
A measure to stand on needs tens of thousands of tokens of real chats, with the model's own thinking, across languages
and code, and the transfer rate measured on this machine instead of assumed.

## Towards speed

Every step is tried with the measure before a speed is counted: rounding off 912 of 912, rounding on at the floor.

### Step 1: float32 sums in the products, experts kept on the card (2026-12-20, 00:09 to 00:20)

Build option `-DM5_FLOAT_SUMS` (the double build stays the exact form). The card keeps as many experts a layer as
fit with 2 GB left free (245 of 512 here, 22.9 GB); a chosen expert without a place replaces the one used longest ago.

| Check | Result |
|---|---|
| Tiny model, 5 places a layer so that experts are replaced, double and float32 | 212 tensors within 1e-5 and 1e-4 of the reference, the same greedy tokens |
| Real model, double sums with the cache, rounding on, 912 tokens | the same bits as the build without the cache |
| Real model, float32 sums, rounding off | 912 of 912, KLD 0.00000; logits within 1.5e-3 (relative 4.8e-5) |
| Real model, float32 sums, rounding on | 875 of 912 (95.94 %), KLD mean 0.01023, median 0.00409 (floor 94.85 %, 0.00958) |
| Writing, four prompts, 64 tokens, two rounds | median 12.3 tokens/s, 11.2 to 14.5 (was 2.54; forecast 6 to 12) |
| Reading the 912-token text | 17 to 19 tokens/s (was 2.88) |
| Memory on the card at most | 30.6 GB |

A token's 102 ms now: experts to the card 58 (19.5 % of the choices in a 92-token run that starts with an empty
cache, 1.06 ms an expert, which is 3.1 GB/s from the mapped files), expert products 19, GDP 10, routers 4,
attention 3, shared experts 2, head 1, rest 5. Over the 912-token text 9.9 % of the choices are brought over.

### Steps 2 and 3: experts page-locked in host memory, the card filled at the start, a token's experts in two kernels (2026-12-20, 01:24 to 01:32)

`--lock-experts` reads every routed expert into page-locked host memory at the start (47.9 GB, 4 to 11 s with 8
threads); `--expert-use <file>` keeps a record of how often each expert is chosen and fills the card's places from it.
The ten experts of a token are two kernel launches instead of fifty, with the same order of additions.

| Check | Result |
|---|---|
| Tiny model against the reference, rounding off, both builds | 212 tensors within 1e-4, the same greedy tokens |
| Real model, 912 tokens, rounding on and rounding off | the same bits as step 1, both |
| The four prompts' output | the same as step 1 |
| Writing, four prompts, 64 tokens, two rounds | median 20.7 tokens/s, 20.0 to 21.2 (step 1: 12.3; forecast 17 to 28) |
| Reading a prompt of 24 to 28 tokens | 20 to 21 tokens/s |
| From start to the first token | 20 to 22 s, of which 19 to 21 s loading (locking the experts and filling the card) |
| Memory | 30.6 GB on the card at most, 47.9 GB of host memory locked |

A token's 52 ms: expert products 23, GDP 10, rest 7, routers 4, attention 3, shared experts 2, experts to the card
1.9 (7.5 % of the choices, 0.09 ms an expert: 38 GB/s from locked memory), head 1. Copying a missing expert from
locked memory is cheap enough; doing its products on the CPU instead is not needed.

### Step 4: the 4-bit codes decoded without a table (2026-12-20, 01:34 to 01:41)

The decoder of the experts' 4-bit codes kept its eight values in a local array, which each call wrote to the thread's
memory; they are now the bytes of one constant. The five largest logits are found in one pass.

| Check | Result |
|---|---|
| Tiny model against the reference, both builds | 212 tensors within 1e-4, the same greedy tokens |
| Real model, 912 tokens, rounding on and rounding off | the same bits as step 1, both; the four prompts' output the same |
| Writing, four prompts, 64 tokens, two rounds | median 32.5 tokens/s, 30.7 to 33.8 (steps 2 and 3: 20.7; forecast 28 to 40) |
| Reading the 912-token text | 29 to 31 tokens/s |

A token's 32 ms: GDP 9.4, expert products 6.7 (in 4.8, out 2.0), routers 4.3, rest 4.1, attention 2.9, shared
experts 2.0, experts to the card 1.4, head 0.8, dense 0.5.

### Step 5: float32 sums in the remaining kernels, eight threads a hidden row of an expert (2026-12-20, 01:45 to 01:52)

The norms, the GDP state, the attention and the indexer take their sums in the build's sum type as the products do,
and an expert's first product splits each row over eight threads. This changes orders of addition, so it is judged
by the measure, not by bits.

| Check | Result |
|---|---|
| Tiny model against the reference, both builds | 212 tensors within 1e-4, the same greedy tokens |
| Real model, 912 tokens, rounding off | 912 of 912, KLD 0.00000; logits within 1.2e-3 (relative 3.7e-5) |
| Real model, 912 tokens, rounding on | 872 of 912 (95.61 %), KLD mean 0.00852, median 0.00387 (floor 94.85 %, 0.00958) |
| Writing, four prompts, 64 tokens, two rounds | median 44.9 tokens/s, 42.5 to 45.6 (step 4: 32.5; forecast 40 to 55) |
| Reading the 912-token text | 40 to 43 tokens/s |

A token's 22 ms (26 with the clocks): GDP 8.2 (six products in 4.2, state 3.3, out 0.6), routers 3.8, expert
products 3.6, rest 3.3, attention 2.4, shared experts 2.1, experts to the card 1.2, head 0.8, dense 0.5. A kernel
launch costs 7.6 microseconds on this machine and a token makes about 1,100 of them.

### Step 6: graphs (2026-12-20, 01:54 to 02:01)

The kernels between two points where the host has to act (choosing a layer's experts; a sparse attention block) are
captured once as a CUDA graph and launched as one: 37 graphs a token instead of about 1,100 launches. The same kernels
in the same order.

| Check | Result |
|---|---|
| Real model, 912 tokens, rounding on and off; the four prompts' output | the same bits as step 5 |
| Writing, four prompts, 64 tokens, two rounds | median 49.5 tokens/s, 46.4 to 50.3 (step 5: 44.9; forecast 55 to 70, not reached) |

The forecast took the launches to cost 8 ms of a token's 22; the graphs gave back 2. A wait for the card that spins
instead of sleeping was tried and gave nothing.

### Step 7: the GDP state with several threads a row (2026-12-20, 02:04 to 02:11)

A row of the state was one thread's loop of 128; it is four threads now, and the sums of squares are 16 parts.
Orders of addition change, so the measure judges.

| Check | Result |
|---|---|
| Tiny model against the reference, both builds | 212 tensors within 1e-4, the same greedy tokens |
| Real model, 912 tokens, rounding off | 912 of 912, KLD 0.00000; logits within 1.4e-3 (relative 4.4e-5) |
| Real model, 912 tokens, rounding on | 863 of 912 (94.63 %), KLD mean 0.01060, median 0.00400 (floor 94.85 %, 0.00958) |
| Writing, four prompts, 64 tokens, two rounds | median 53.7 tokens/s, 51.4 to 55.2 (step 6: 49.5; forecast 53 to 56) |

With the rounding on, the builds so far have given 95.39, 95.94, 95.61 and 94.63 % against the same reference run, and
the reference against itself 94.85 %: every change of an order of addition draws again from the same spread. One run
of the reference against itself is one draw of the floor, not its width; more draws are needed before a difference
of half a point can be read.

A token's 18.6 ms (with the clocks 22): GDP 5.8 (six products in 3.7, state 1.6, out 0.6), routers 3.8, expert
products 3.3, rest 2.9, attention 2.3, shared experts 2.1, experts to the card 1.2, head 0.8, dense 0.5.

### Step 8: the products read their rows in words (2026-12-20, 03:17 to 03:29)

A warp a row; a thread loads four E4M3 or BF16 weights, or eight FP4 ones, in one word with the inputs beside them,
and a row's sum is 32 parts added by a fixed tree. All linear products and both products of the experts.

| Check | Result |
|---|---|
| Tiny model against the reference, both builds | 212 tensors within 1e-4, the same greedy tokens |
| Real model, 912 tokens, rounding off | 912 of 912, KLD 0.00000; logits within 1.1e-3 (relative 3.4e-5) |
| Rounding on, by the rule | 912 tokens 95.37 % mean of five (span 94.63 to 95.50); 2,645 tokens 98.19 % mean of four (span 98.19 to 98.30, at its lower edge): accepted |
| Writing, four prompts, 64 tokens, two rounds | median 57.7 tokens/s, 54.8 to 58.4 (step 7: 53.7; forecast 62 to 80, not reached) |

The forecast assumed that the products were held back by the number of loads a weight; reading in words gave 7 %,
so they are not. Measured the same night: a small kernel inside a graph costs 0.8 microseconds on the card, so the
1,100 kernels of a token are 1 to 2 ms; and seen from the host a token of 18 ms is 14 ms of waiting for the card and
1 to 2 ms of choosing, placing and bringing experts. A token has 0 to 15 % chance of needing no expert brought, and
brings to 4 to 12 of its 28 layers.

### Step 9: what was left outside the kernels (2026-12-20, 03:30 to 04:15)

Every change here gives the bits of step 8, over the 912-token text with the rounding on and off, and the same text
on the four prompts. `--bench` times each kind of kernel by itself, warm and cold; `--host-time` a token from the host.

| Change | What it was |
|---|---|
| A router's logits, the table of chosen experts, the embedding and the head's logits pass through host memory that the card reads and writes (mapped, page-locked) | a copy call from the card costs 55 microseconds on this machine, waiting for the card 16; a token made 28 such calls and more |
| The host learns that the logits are there from a count in that memory, and the card goes on with the shared expert meanwhile | the shared expert does not depend on the choice |
| FP4 codes decoded with a 32-bit shift | the 64-bit shift held the experts' two products at 2.3 ms a token; now 1.1 |
| Activations quantised by a warp a block of 32 | one thread looped over the 32 values |
| Products of one input in one launch (the six of a GDP mixer; router and down; the attention's three) | a short product leaves the card half idle while it starts and ends |
| The experts' places on the card shared by all layers | experts brought: 8.4 to 5.7 % on the 912-token text, 8.1 to 6.6 % on the worst prompt |
| Sparse attention blocks inside the graphs; the position is read from a cell on the card | they were launched kernel by kernel |

| Check | Result |
|---|---|
| Real model, 912 tokens, rounding on and off; the four prompts' output | the same bits as step 8 |
| Writing, four prompts, 64 tokens, two rounds | median 92.8 tokens/s, 82.3 to 96.1 (step 8: 57.7; forecast 72 to 80, made before the last four changes) |
| Reading the 912-token text | 72 tokens/s |

A token's 10.8 ms seen from the host: 7.5 to 8 waiting for the card, 0.7 to 2.7 choosing experts and bringing the
missing ones (87 microseconds each), 0.4 launching 29 graphs. On the card, cold: the GDP mixers' products 2.4 to 3.0
(3.95 GB of BF16 a token; the head reads at 1.7 TB/s), the head 0.95, the experts' products 1.1, shared expert with
router, down and up 1.25, attention 1.2 at 670 positions, the GDP state 0.75.

### Step 10: the attention over the positions in three kernels (2026-12-20, 04:19 to 04:34)

The scores were made by 16 blocks, a thread a position; now a warp reads a position's key once and makes the product
with all 16 queries. The softmax is a launch of its own, and the values are mixed by four threads a dimension.

| Check | Result |
|---|---|
| Tiny model against the reference, both builds | 212 tensors within 1e-4, the same greedy tokens |
| Real model, 912 tokens, rounding off | 912 of 912, KLD 0.00000; logits within 9.5e-4 (relative 3.1e-5) |
| Rounding on, by the rule | 912 tokens 94.85 % mean of five (span 94.63 to 95.50), KLD 0.0106 (span 0.0085 to 0.0107); 2,645 tokens 98.52 % mean of four (span 98.19 to 98.30), KLD 0.0064: accepted |
| Writing, four prompts of 6 to 28 tokens, 64 tokens, two rounds | median 92.4 tokens/s, 80.0 to 96.3 (step 9: 92.8; forecast 95 to 102, not reached: so few positions weigh nothing) |
| Writing 100 tokens after a prompt of 1,824 | 85.9 tokens/s (step 9: 74.3; forecasts 86 to 92 and 75 to 82) |
| Reading the prompt of 1,824 tokens | 92.3 tokens/s (step 9: 85.2) |

### Step 11: over HTTP, one request at a time (2026-12-20, 09:36 to 09:38)

`engine/serve_m5.cu` is the engine of `m5.cu` as it is, behind the network thread, the JSON reader, the tokenizer and
the chat protocol the other servers use (`net.h`, `json.h`, `tok.h`, `chat_m5.h`): `/v1/completions`,
`/v1/chat/completions`, streamed or whole, `/health`, `/v1/models`, `/v1/info`. A reply's thinking goes out as
`reasoning_content`, its text as `content`, its tool calls as they are written. Greedy unless a temperature above
zero is named; then the host draws from the logits. Every prompt is read from its first token; a request that
arrives while another is written waits. `m5.cu` got a reset for a new text and nothing else.

    nvcc -O3 -std=c++17 -arch=sm_120 -fmad=false -DM5_FLOAT_SUMS <flags from m5-dims.txt> -I engine -o engine\serve-m5.exe engine\serve_m5.cu
    serve-m5.exe <packed dir> [port] [--expert-use <file>]

| Check | Result |
|---|---|
| The command built from the same source, 912 tokens, rounding on | the bits of step 10 |
| The server without a network (`--ids`), four prompts, 64 tokens | the command's tokens, all four |
| Over HTTP, the same four twice | the same text both times |
| Writing over HTTP, 64 tokens, the server's clock | a prompt's first time 89.6, 76.2, 83.4, 81.1 tokens/s; its second time 100.6 to 101.4 (forecast 88 to 92: missed both ways) |
| First token, 24 to 28 prompt tokens, the server's clock | 243 to 430 ms the first time, 209 to 263 ms the second; 6 prompt tokens: 70 and 54 ms (forecast 330 to 450: too high but for the very first request) |
| A client's clock, started once the connection is up | 10 to 12 ms above the server's |
| Ready after start | 21.6 and 22.8 s |

A prompt's second time brings no expert to the card: 100 tokens/s is the speed without that, not a gain. The
command's 92 lies between for the same reason.

### Step 12 and 13: the prompt read in batches (2026-12-20, 10:58 to 11:09)

Step 12 of the plan (no head for the positions of a prompt) was already so and fell away.

A prompt is read up to 32 positions at a time (widths 32, 16, 8, 4, 2; what is left a token at a time). The token
path is untouched and the batch is new code beside it: a product reads and decodes a word of the weight once for up
to 8 positions, each with a sum of its own in the same order as before; the convolution's history and the GDP state
take the positions in their order inside one launch; a position of a sparse attention block sees the keys up to its
own; every position chooses its own experts. A batch is used only while no position has more than 2,048 to see.
`--no-batch` reads a token at a time, `--batch-max N` bounds the width.

| Check | Result |
|---|---|
| small model, batched against a token at a time, rounding on and off, both builds | the same bits |
| 912-token text, rounding on and off, all 912 positions in batches | the bits of step 10 |
| the four fixed prompts, 64 tokens | the tokens of step 10 |

The same bits as an accepted build, so no new measure. Speeds, forecast written before in brackets:

| | Before | Now |
|---|---|---|
| reading 1,824 tokens | 90.5 tok/s | 229 and 231 tok/s [250 to 400] |
| the same at width 4 / 8 / 32 | | 171 / 196 / 224 tok/s |
| first token over HTTP, 24 to 28 prompt tokens, second time | 209 to 263 ms | 71 to 91 ms [100 to 180] |
| first time after a start (every width captures its graphs once) | 243 to 430 ms | 99 to 390 ms |
| writing over HTTP, second time | 100.6 to 101.4 tok/s | 101.0 to 101.7 tok/s |

From the widths: a batch costs about 6 ms and each position in it about 4.3 ms more.

How fast a new question runs (four new questions of 512 tokens, per 64 tokens, tok/s): 81 83 87 84 87 89 89 84;
86 88 90 90 91 94 92 95; 81 82 87 84 84 89 82 87; 87 91 88 89 91 94 91 92. A new question does not reach 100 within
512 tokens [forecast: 95 to 100 within 128 to 256, wrong]. With the card filled at the start from a record of eight
other questions instead of the measure text: 85 to 92 on average against 84 to 91, about 1 tok/s [forecast 3 to 6,
wrong]. What is missing is places (6,860 of 14,336 experts fit), not a better record. The server now writes the
record after every request; `--use-fixed` reads it and never writes it, for runs whose questions must not shape the
next start.

### Step 14: whole numbers of 8 bits as an option, NOT accepted yet (2026-12-20, 11:14 to 11:42)

`--gdp-i8` and `--head-i8`, off unless asked for and never the default: the GDP mixers' seven BF16 matrices, or the
head, are re-coded on the card at the start as whole numbers of 8 bits with a float32 scale per row and 32 columns
(1.125 bytes a weight: the mixers 2.22 GB in place of 3.94, with the head 3.12 in place of 5.56). No weight file is
written or read for it. The reference codes the same way (`--gdp-format i8`, `--head-formats i8`); on the small
model engine and reference agree to 1e-6 in every tensor, batched and a token at a time.

| Check | mixers | mixers and head |
|---|---|---|
| rounding off, 912 tokens, against the reference with the same coding | 910 of 912, KLD 0.00006 | 910 of 912, KLD 0.00006 |
| rounding on, 912 tokens, mean over the five reference runs (span 94.63 to 95.50) | 94.96 %, KLD 0.0092 | 94.96 %, KLD 0.0093 |
| rounding on, 2,645 tokens, mean over the four (span 98.19 to 98.30) | 98.39 %, KLD 0.0076 | 98.49 %, KLD 0.0076 |
| writing over HTTP, second time (unchanged build in the same slot: 101.1 to 102.7) | 111.9 to 114.0 [110 to 116] | 115.5 to 116.3 [116 to 124] |
| the same, first time after a start (unchanged: 81.4 to 88.7) | 90.5 to 102.7 | 94.6 to 106.0 |

With rounding on both variants are inside the span on the first text and above it on the second. With rounding off
the rule asks for 912 of 912 and gets 910, and the difference is traced (12:03 to 12:09): engine and reference
agree to 1.5e-4 in the logits up to position 511; at position 512, in expert layer 6, the reference chooses expert
108 and the engine expert 424. Their keys (sigmoid of the router's logit plus the router's bias) are 0.178577930
and 0.178577870 in the reference, 6e-8 apart, four steps of a float32: places 10 and 11 of 512. Everything later
follows from that one choice. The proof is `--force-experts`, a check that gives the engine the reference's ten
experts for every layer and position: the file changes the choice at that one place and nowhere else, and the
engine then gives 912 of 912 against the reference, the logits within 2.6e-4. So the two differ in one choice
between two experts that are equal to seven digits, and in nothing else. The rule is not changed by this: the
option stays an experiment, the speeds above are measured in a mode that is not accepted, and whether a traced
difference of this kind is to count is the user's to decide. It also says what 912 of 912 on one text is worth for
the accepted build: no such tie happened to fall in that text.

### What a position in a batch costs (2026-12-20, 12:01 to 12:03)

`--time-batch`, the long new text of 1,824 tokens, ms a position, with a wait after every part (so the sum is a
little over the real time: 145 and 227 tok/s against 171 and 224 without the clocks). Forecast in brackets.

| Part | width 4 | width 32 |
|---|---|---|
| experts brought to the card (5.8 % of the chosen) [2.0 to 3.0] | 1.41 | 1.42 |
| GDP state [0.4 to 0.7] | 1.08 | 0.88 |
| the experts' two products [0.8 to 1.1] | 0.92 | 0.69 |
| GDP products | 0.71 | 0.53 |
| router and projections | 0.71 | 0.26 |
| shared expert | 0.69 | 0.28 |
| attention | 0.48 | 0.14 |
| dense layers, GDP out, the rest [0.2 to 0.4 with the host] | 0.88 | 0.22 |

The forecast had the fetch too high and the state too low, and did not have the products at all: at width 32 the
weights are read once, so the 0.5 ms a position of the GDP products is arithmetic, not memory. A round of the
drafter is a batch of four: about 5.5 ms a position here with the experts in place, against the 1.5 to 2.3 ms a
further position may cost for the drafter to pay as it does in the engine this is set against.

### The drafter of the release, measured in the reference (2026-12-20, 11:14 to 11:18)

The release has a drafter of its own (the tensors `mtp_*`: one block with sparse attention and 512 experts of its
own, 1.71 GB, depth 3). It is read from Mistral's code in `tools/m5_mtp.py`, whose head says how a round goes; the
trunk state it takes is the one after the final norm. It keeps keys and values of its own for every position, so it
runs once on every position of a prompt as well. Nothing of it is in the engine.

How often the trunk would take its drafts, every position of a text taken as the start of a round (trunk states
from the engine, step 13's build). A deeper draft is counted where the ones before it stood and the text went on
with them.

| Text | draft 1 | draft 2 | draft 3 | tokens a round, of 4 |
|---|---|---|---|---|
| the model's own answer to prompt 1, 256 tokens | 78.4 % | 67.3 % | 61.9 % | 2.64 |
| own answer 2 | 82.4 % | 78.9 % | 73.8 % | 2.95 |
| own answer 3 | 65.1 % | 58.8 % | 49.0 % | 2.22 |
| own answer 4 | 67.8 % | 61.3 % | 54.7 % | 2.32 |
| model-written text, 668 positions (first part of the second measure text) | 89.7 % | 84.7 % | 75.5 % | 3.23 |
| the 912-token text, not the model's own (deeper drafts on an easier subset) | 56.1 % | 55.3 % | 58.9 % | 2.05 |

What that is worth is not measured. Estimated from the widths above: a round is a batch of four positions (23.4 ms
today), the head for them and three steps of the drafter (about 5 to 8 ms together, estimated), so about 30 ms for
2.2 to 3.2 tokens: 75 to 107 tok/s against 101 without. As the engine stands the drafter gains nothing; it pays
when a further position in a batch costs much less than the 4.3 ms it costs today.

### Step 15: the GDP state without the waits, the same bits (2026-12-20, 12:34 to 12:43)

What a step multiplies the state with (the normalised keys and query, the decay, the betas) depends on the inputs
alone, so `k_gdp_pre` makes it for every position and head at once and `k_gdp_rec` runs the recurrence with a row's
columns in registers and no barrier, every number by the old kernel's operations in its order (`--gdp-old` gives the
old kernel). The 912 text with rounding on: the logits equal bit for bit, so the build is accepted as the same bits.
Rounding off on the long text, which had not been run before (four parts, 2,645 positions, each against a reference
of the same coding): the accepted format 2,645 of 2,645, the 8-bit option 2,645 of 2,645. The proof of the accepted
build now rests on 3,557 positions, and the 8-bit option's one difference stays the one at position 512 above.

Reading a new long text of 1,824 tokens: 261 tok/s (224 to 231 before; forecast 260 to 280). Ms a position after
the step, width 32 and width 4, with the clocks on:

| Part | width 32 | width 4 |
|---|---|---|
| experts brought to the card | 1.38 | 1.37 |
| the experts' two products | 0.69 | 0.91 |
| GDP products | 0.51 | 0.73 |
| GDP state (0.88 and 1.08 before; forecast 0.15 to 0.30 and 0.2 to 0.35) | 0.23 | 0.52 |
| router and projections | 0.26 | 0.73 |
| shared expert | 0.26 | 0.63 |
| attention | 0.14 | 0.51 |
| dense layers, GDP out, the rest | 0.25 | 0.79 |
| all but the fetch | 2.34 | 5.0 |

The forecast for width 4 was missed: there the two launches a layer weigh more than the recurrence.

### Step 16: 8 bits the default, the rule's addition, the GDP state of a single token (2026-12-20, 13:34 to 13:52)

THE RULE'S ADDITION, the user's decision of 2026-12-20 (given through the lead session): a build is also accepted
when, with rounding off, every position that differs from the reference is traced to a choice of experts whose keys
are equal to the last digits of a float32, and the engine with the reference's choices forced gives 100 %. With
that, whole numbers of 8 bits in the GDP mixers and the head are THE DEFAULT (3.12 GB in place of 5.56 GB); the
release's 16 bits are behind `--gdp-bf16 --head-bf16`. It is not a format of the release: a scale per row and 32
columns, made on the card at the start from the release's BF16.

The checks for the default, GDP mixers and head together:
- rounding on: the same bits as step 14's measured run, so its measure stands: 94.96 % (93.86 to 95.39), KLD
  0.00926 on the 912 text, inside the reference's own span; 98.49 % (98.37 to 98.68), KLD 0.00760 on the long text,
  above it.
- rounding off, 912 text, against a reference with the same coding: 910 of 912; with the reference's choices
  forced 912 of 912, and the file changed the choice at one place, layer 6 position 512 (keys 6e-8 apart).
- rounding off, long text, four parts: 668 of 668, 667 of 667, 664 of 664, 646 of 646: 2,645 of 2,645 (parts 3 and 4
  run at 15:24; the first try fell on a full disk, not on the engine).

`k_gdp1`, the state of one token in one launch with three barriers (the four norms at once, the row in registers):
the same bits as the old kernel on the 912 text one token at a time, which are the batched read's bits.
`-DM5_E4TAB`, a table for the E4M3 values in place of the bit work: the same bits and no gain (121.6 to 122.2
against 121.2 to 122.1; forecast 1 to 3 more): the decode is not what the E4M3 products wait for. Left out.

Over HTTP, one request at a time, tok/s, the card alone (13:44 to 13:47):

| | asked again | a new question |
|---|---|---|
| the default: 8 bits, k_gdp1 | 121.2 to 122.1 | 92.8 to 112.0 |
| with the old state kernel (`--gdp-old`) | 113.9 to 115.9 | 88.7 to 107.9 |
| 16 bits (`--gdp-bf16 --head-bf16`), k_gdp1 | 103.9 to 105.9 | 82.5 to 90.6 |

Forecast: 118 to 122 and 98 to 108. The other engine's own number is 204.

### Step 17: a round that can be taken back, and pieces of up to 512 positions (2026-12-20, 15:23 to 15:30)

For the drafter (its kernels are another session's work, the agreement is in the notes): `final_state`, `head_top1`,
`embedding`, `expert_at`, and `mark` / `verify` / `keep`: a round of four positions read as one batch, of which the
first k stay. The GDP state and the convolution's history are saved after every position of such a round (100 MB),
so taking positions back is a copy of 25 MB and not a second read. `--round-test` reads the 912 text in 364 rounds
of four, keeps 1, 2, 3, 4, 1, ... of them and reads the 546 others again: the logits are bit for bit those of the
text read straight.

`--batch-max` up to 512 (the default stays 32; the scratch memory follows the switch): the 912 text in pieces of up
to 512 gives the bits of batches of 32. Reading the new long text of 1,824 tokens:

| width | tok/s | experts brought |
|---|---|---|
| 32 | 287 (261 before 8 bits were the default) | 4.6 % |
| 128 | 240 | 4.6 % |
| 512 | 204; 313 with the clocks on, which turns the graphs off | 7.0 % |

Forecast: 300 at 128 and 340 to 380 at 512. Missed twice over. A graph is captured for every width and bucket,
and a wide piece has so few launches a position that the capture costs more than the graph gives: graphs are off
from width 64 (after this measurement, not measured again yet). And the fetch does not fall with the width up to
512: a layer of a piece of 512 wants nearly all of its 512 experts, half of them are not on the card, and they push
out other layers' (19.5 fetches a position against 13 at width 32). It falls first when a piece is some thousands of
positions, where the same fetches are shared by more of them. All but the fetch at 512: 1.80 ms a position (2.34
at 32): GDP products 0.46, the experts' two products 0.64, router and projections 0.20, shared expert 0.17, GDP
state 0.12, attention 0.09, dense 0.07, the rest 0.05.

### Where the other engine's factor comes from: bytes read (2026-12-20)

Counted in bytes of weights read, a single token reads 4.4 GB (GDP mixers 2.0 GB as 8 bits, the E4M3 linears 0.7,
the head 0.8 as 8 bits, ten experts in 28 layers 0.94) and a round of the drafter, four positions together, 7.3 GB
(the same once, the experts four times): 1.64 times a single token. The other engine's own numbers (204 tok/s
without the drafter, 1.3 to 2.2 times that with it) put its round at 1.45 to 1.7 times a single token with the
acceptance measured above. So it is at the floor of memory in every part, and the drafter pays here only as each
part of a token reaches its own floor; the batched path alone is no way round that. As this engine stands a further
position in a batch of four costs 5.5 ms where 1.5 to 2.3 would be needed.

How unevenly the experts are used (the record of 42,197 positions that fills the card at a start; 14,336 experts):
the 6,860 that have a place cover 90.8 % of the choices if they are the most used ones, 7,600 cover 93.3 %, 9,000
cover 96.7 %; 99 % of the choices need 10,600 experts and 1,131 are never chosen. Measured, with the places kept by
last use, 5.8 % of the choices on a new long text are brought to the card, 16 experts a position, at the speed of
the bus (1.4 ms a position). The rare experts are therefore not a tail of half a percent: about 6 % of all choices
fall outside the card as long as half the experts are in host memory.

### A guess about the other engine's expert products, marked as a guess (2026-12-20)

With rounding on, the release quantises what goes into an expert product: an E4M3 value times a power of two for
every 32. An E4M3 value is a whole number of steps of 2^-9 up to 448, which is 18 bits; an FP4 weight is a whole
number of half steps up to 12. Inside a group of 32 the product is therefore a sum of whole numbers that fits 27
bits, exact in an int32 and independent of the order. What it does not fit is the 8-bit tensor cores: those take an
8-bit activation. A reading of the other engine's documents (not checked here, read through an agent) says it
computes the experts on 8-bit tensor cores against the MXFP4 bytes. If that reading is right, its activations
cannot be the release's 18-bit ones, and it would be using another quantisation of the activations than the
release defines; its own likeness figure would then be the measure of that. This is a guess from one sentence of a
reading: there may be a split of the activation, or a detail not in the documents, that makes it exact. Nothing
here is to be stated as a fact about that engine until its code or documents are read directly.

### A reading of another engine's documents, not a fact checked here

The speed this work is set against is another engine's own: Basalt 0.9.0, 204 tok/s on one RTX 5090 without a
drafter. Its documents were read on 2026-12-19 (the documents, not the source). My note from that reading says its
weights are kept as released with the experts in MXFP4 and the attention, the shared expert, the dense layers and
the head in MXFP8; that is my note's wording, not a quotation, and the page is not fetched again for this. In the
release as it is read here (tools/m5_ref.py, from Mistral's code) the GDP mixers' matrices and the head are BF16
without a scale. If the note is right, that engine's 204 tok/s and its 97.32 % are measured with 8 bits where this
engine reads 16, and the comparison in speed that is like for like is the one with `--gdp-i8 --head-i8`. Its
likeness is given against Mistral's own code with BF16 activations; my note has neither the text it was measured on
nor the method, so its 97.32 % and the numbers of this file are not on the same text or the same reference and are
not set beside each other.

### Where it stands (2026-12-20, 04:35)

| | |
|---|---|
| Writing, one stream, short prompts | 92 tokens/s (80 to 96 by prompt; the slow one brings 7 % of its experts) |
| Writing after 1,824 tokens | 86 tokens/s |
| Reading a prompt | 72 to 92 tokens/s, token by token: there is no batched read yet |
| Start | 17 to 27 s: 47.9 GB of experts page-locked in host memory (4 to 11 s), the card filled from the record of use |
| Card | 30.6 GB at the peak of 32: 8.9 GB of the model, 22.9 GB for 6,860 of the 14,336 experts, 2 GB left free |
| Host | 47.9 GB page-locked while it runs |
| Likeness | rounding off: 912 of 912 first choices; rounding on: inside the reference's own spread on both texts |

Not built: a server (the engine is a command that reads token ids), the drafter, more than 2,048 attended positions
inside the graphs (beyond that the indexer's choice goes through the host, as before step 9), vision. What a token
still costs is mostly memory read: 3.95 GB of BF16 in the GDP mixers and 1.6 GB in the head, at 1.3 to 1.7 TB/s.

### What a smaller format would cost: measured in the reference only (2026-12-20, 08:50 to 09:28)

No weight file and no engine is changed by this. `tools/m5_ref.py --gdp-format fp8|fp4|i8|i8g16|fp8g16` re-codes the GDP mixers'
BF16 linears as the release codes its other weights (a power-of-two scale per row and 32 columns; E4M3, or E2M1 with
each value to the nearest of eight), and `--head-formats fp8,fp4` puts the same final state through the head
re-coded. One pass a format over both texts, eight threads, set against the reference runs by the rule.

| Format | 912 tokens: mean of five | KLD | 2,645 tokens: mean of four | KLD | Bytes read a token | The products, ms a token |
|---|---|---|---|---|---|---|
| the span of the reference against itself | 94.63 to 95.50 % | 0.0085 to 0.0107 | 98.19 to 98.30 % | 0.0060 to 0.0084 | | |
| GDP in BF16 (as released) | | | | | 3.95 GB | 2.4 to 3.0 (measured) |
| GDP in 8 bits | 94.39 % (94.19 to 94.63) | 0.0122 | 98.02 % (97.96 to 98.07) | 0.0082 | 2.04 GB | 1.2 to 1.5 |
| GDP in 8 bits, E4M3, a scale per 16 columns | 94.14 % (93.09 to 95.29) | 0.0113 | 97.91 % (97.88 to 97.96) | 0.0093 | 2.10 GB | |
| GDP as whole numbers of 8 bits, a scale per 32 columns | 95.15 % (94.96 to 95.61) | 0.0102 | 98.14 % (97.92 to 98.34) | 0.0078 | 2.10 GB | 1.3 to 1.6 |
| GDP as whole numbers of 8 bits, a scale per 16 columns | 94.65 % (93.86 to 95.39) | 0.0109 | 98.31 % (98.22 to 98.41) | 0.0080 | 2.22 GB | 1.35 to 1.7 |
| GDP in 4 bits | 90.81 % (89.80 to 91.56) | 0.0431 | 96.11 % (96.03 to 96.14) | 0.0251 | 1.05 GB | 0.65 to 0.8 |
| head in BF16 (as released) | | | | | 1.61 GB | 0.95 (measured) |
| head in 8 bits, against BF16 on the same pass | 98.46 % | 0.0011 | 99.62 % | 0.0003 | 0.83 GB | 0.5 |
| head in 4 bits, against BF16 on the same pass | 91.89 % | 0.0239 | 97.73 % | 0.0054 | 0.43 GB | 0.25 |

- GDP in 8 bits lies just under the span on both texts (0.24 and 0.17 points; its KLD above the span on the first
  text, inside on the second): by the rule it is not the model as released, by a little. In 4 bits it is far outside.
- The error of 8 bits is the format's, not the scale's (second run, 09:38 to 10:11, forecasts written before it).
  E4M3 keeps three bits of a value whatever its scale, 2.7 % of it wrong at the root mean square; a finer scale
  changes nothing (forecast: unchanged; so it was). A whole number of 8 bits times a scale of its own per group
  (`i8`; not a format of the release; the scale counted as 16 bits) is five times closer, and both its variants lie
  where a new draw of the reference lies: one inside the span on both texts, the other inside on the first and
  0.05 points (one position) under on the second; the KLD inside the span or within 0.0002 of it. Forecast 94.8 to
  95.2 % and 98.15 to 98.30 %; measured 95.15 and 94.65 %, 98.14 and 98.31 %.
- The head is set against BF16 on the very same pass, where nothing else differs: 8 bits moves 14 of 912 and 10 of
  2,645 first choices; 4 bits moves 74 and 60. Against the two reference runs of the other thread group the head
  in 8 bits gives 94.74 and 95.07 % on the first text (BF16 on that pass: 94.85 and 95.39 %), in 4 bits 89.36 %.
- The times of the smaller formats are bytes at the rate measured for BF16 (1.3 to 1.7 TB/s), not measurements:
  no kernel for them is written. At 10.8 ms a token, GDP in 8 bits would be worth about 13 % and the head about 4 %.
- The numbers per position of every pair are kept outside the repository (`format/pairs/*.npz`, by
  `tools/m5_pairs.py --save`); the logits are removed.

## The rule for a build (2026-12-20)

With the model's rounding on, a changed order of addition moves first choices at positions where two tokens are
nearly tied, in the reference as in the engine. What the reference does against itself is therefore the floor.

**The floor.** The reference was run over the 912-token text with 1, 2, 4, 8 and 16 threads. The thread counts fall
in two groups that share orders of addition: 1 against 2 agree at 97.59 %, and 4, 8 and 16 among themselves at 96.82
to 98.03 %. Only the six pairs between the groups are independent draws:

| Text | Independent pairs | Equal first choices | KLD mean |
|---|---|---|---|
| 912 tokens, forced (`tools/m5_measure_text.txt`) | 6 | 94.63 to 95.50 %, mean 95.16 | 0.00846 to 0.01074 |
| 2,645 tokens, written by the model itself | 4 (1 and 2 threads against 8 and 16) | 98.19 to 98.30 %, mean 98.26 | 0.00599 to 0.00843 |

The second text is the four fixed prompts (chat template, the model's own thinking) continued greedily by the engine
for 640 tokens each and then forced. One position of 912 is 0.11 points and the chance error of a share near 95 % is
about 0.7 points; over 2,645 positions near 98 % it is about 0.3. The second text decides. On it 1 against 2 threads
agree at 99.17 % and 8 against 16 at 99.85 %; the four pairs between the groups are the floor.

**The rule.** A build is accepted if
1. with the rounding off every first choice equals the reference's (912 of 912), and
2. with the rounding on, its mean over all reference runs lies within the span of the independent pairs, in equal
   first choices and in KLD mean, on both texts. A single run may lie one position outside the span.

A build under the span is stopped until the difference is explained. A change that gives the same bits as an accepted
build needs no measure.

**What the measure does not say.** The reference is this repository's reading of Mistral's code (`tools/m5_ref.py`),
run on the processor. It is not Mistral's own run: an error shared by the reading and the engine is not seen here.

| Build | 912 tokens: mean of five (lowest to highest) | KLD mean | 2,645 tokens: mean of four | KLD mean | Against step 7: 912 / 2,645 tokens | Writing, tokens/s |
|---|---|---|---|---|---|---|
| first engine (75f1a85) | 95.44 % (95.29 to 95.61) | 0.0098 | not run | | 95.18 % / not run | 2.5 |
| step 1 | 95.11 % (94.52 to 95.94) | 0.0102 | not run | | 94.96 % / not run | 12.3 |
| step 5 (steps 2 to 4 and 6: the bits of a neighbour) | 95.42 % (94.96 to 96.05) | 0.0097 | not run | | 94.96 % / not run | 44.9 |
| step 7 | 94.83 % (94.63 to 95.29) | 0.0098 | 98.46 % (98.22 to 98.75) | 0.0074 | | 53.7 |
| step 8 | 95.37 % (94.52 to 95.83) | 0.0096 | 98.19 % (98.07 to 98.30) | 0.0073 | 94.41 % / 98.37 % | 57.7 |
| step 9 | the bits of step 8 | | the bits of step 8 | | | 92.8 |
| step 10 | 94.85 % (94.30 to 95.29) | 0.0106 | 98.52 % (98.34 to 98.71) | 0.0064 | 94.52 % / 98.34 % | 92.4 |

A build against another build agrees as two reference runs of different groups do (94.4 to 95.2 % and 98.3 to 98.4 %):
each is a new draw, none moves away from the others.

`tools/m5_pairs.py` prints the pairs.

## Commands

Build (the flags of `<packed>/m5-dims.txt`; the server is a program of its own):

    nvcc -O3 -std=c++17 -arch=sm_120 -fmad=false -DM5_FLOAT_SUMS <flags> -I engine -o m5.exe engine\m5.cu
    nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -fmad=false -DM5_FLOAT_SUMS <flags> -I engine -o serve-m5.exe -lws2_32 engine\serve_m5.cu

The server is built for `compute_120a`/`sm_120a`, not `-arch=sm_120`: its reading of long prompts needs that target.

Serve on 127.0.0.1, port 8213 unless another is given; `ENGINE_CTX` is the context in tokens (8,192 unless set):

    serve-m5.exe <packed> 8213 --expert-use <file> --spec

`--expert-use` names the record of which experts are used, read at the start and written after each request (`--use-fixed`:
never written).

Pack, check and compare:

    python -I tools/make_tok.py <release> <packed>
    python -I engine/pack_m5.py <release> <packed> --threads 2 --low-priority
    python -I tools/check_pack_m5.py <release> <packed> --all
    python -I tools/m5_ref.py --release <release> --ids <ids> --greedy 16 --keep-weights --dump <ref dir>
    m5.exe <packed> --ids <ids> --greedy 16 --dump <engine dir>
    python -I tools/compare_m5.py <ref dir> <engine dir>

## Open points of the reference

The reference is a reading of the published source, with no independent run of that source to check it against.
Settled by the runs above: the 8-bit weights are rounded at load (the stored 16-bit values are not on the grid), the
MXFP4 packing, the order of reads and writes in a block. Not settled, because an error there still gives sensible
text: whether the experts' hidden values are quantised again before the second product, a few rounding points
(residual factors, K/V cache, softmax), ties in the top-k beyond 2,048 tokens, and the drafter's input.

## Step 18: wide pieces measured, the memory's ceiling, and the head's logits written on the card

**Reading, new long text of 1,824 tokens, no clocks, CUDA graphs off from width 64.** Batches of up to 32: 320 tok/s;
128: 351 tok/s; 512: 247 tok/s (experts brought for 4.6 %, 4.6 % and 7.0 % of the choices). The forecast for 512
(320 to 330) was wrong: without a staging area for the experts that are missing, 512 loses on the crowding. 128 is
the default now (`--batch-max`); the bits on the 912-token text are those of step 14.

**The memory's ceiling, measured with a program of its own (not the engine).** Reading 2 GB and doing next to
nothing with it: 1.70 TB/s. A kernel in the form of the engine's products (a warp a row, a product a byte):
1.54 to 1.69 TB/s; the same over 32 MB that stay in the card's cache: 3.2 TB/s. The engine's own product kernel,
copied, at the head's size (262,144 rows of 3,072 with the scales in an array of their own): 538 us = 1.68 TB/s
at 128, 256 and 512 threads a block. Loads of 16 bytes, loads asked for ahead and the scales in the same stream as
the weights all give the same 538 to 545 us. **The kernel's form is at the ceiling**; what was slow in the engine
was around it.

**Tried and off.** The read and the norm of a position in one launch (`--merge`): the same bits, no quicker
(115 to 120 against 120 to 122 tok/s). Loads asked for ahead inside the product kernel (`-DM5_AHEAD_ON`): slower
(the head 0.82 -> 1.87 ms). The machine code shows no local memory in it, as I first guessed, but more registers
(R37 -> R68), so about half as many warps in place.

**The head's logits.** The head's kernel wrote its 262,144 logits row by row into memory of the host that the card
sees. Written on the card and brought over in one copy of 1 MB (`--head-mapped` for the old way): the head
830 -> 615 us, the bits of step 14 both a token at a time and in batches, and over HTTP 124.0 to 126.2 tok/s on a
question asked again against 122.0 to 122.5 with the old way in the same run.

**A correction.** `--bench`'s line "cold: gdp, seven products" launches every matrix by itself, 224 launches; the
engine in use launches 64 (six matrices in one launch, then wo). The 2.05 ms of that line is the bench's form, not
the engine's, and the table of a token by part that was built on it is too high by an amount not yet measured.

**Bytes a token.** A written token reads 5.45 GB of weights (GDP 2.22, head 0.90, experts 0.94, E4M3 0.88,
attention 0.21, dense 0.30). At the ceiling that is 3.2 ms; the engine takes about 8.0 ms a token.

## Step 19: a trace of a written token, the small kernels, and whether the card can fetch an expert itself

**The GDP products are at the ceiling in use.** A token's GDP products (2.22 GB) as the engine launches them, 64
launches in a captured graph: 1,435 us = 1.55 TB/s; the same bytes in two launches, no seams: 1,312 us. Programmatic
edges (the next kernel placed while this one runs) give 23 to 36 us. The bench's 2,048 us is 224 launches and is
reproduced exactly by the probe in that form.

**A trace of 150 written tokens** (Nsight Systems, the kernels inside the graphs recorded; 9.74 ms a token against
8.0 without the tracer). 1,012 launches a token; kernels 7.92 ms, the card idle 1.82 ms, of which 1.0 ms before
`k_table`: 28 times a token the card waits for the host to choose the experts. Kernel time a token, us:
`k_lins` 1,578; small `k_lin` 1,507 (156 launches); `k_rms` 703 (129 x 5.4); `k_exp1` 544, `k_exp2` 538; the head
543; `k_lnorm` 534 (16 x 33); `k_gdp1` 407; `k_pow2fp8` 398; `k_ilog` 354. About 3.8 of the 8.0 ms read no weights.
The engine's own clocks (`--time`) are of no use for this: with a wait after every part they add up to 13.1 ms.

**The small kernels.** (a) The same values: the FP8 quantiser takes a warp a group (22.4 -> 1.8 us for four groups)
and the indexer's logits a thread a head (10.9 -> 3.9 us). The bits of step 14, a token at a time and in batches.
Over HTTP, a question asked again: 122.6 to 126.9 -> 133.9 to 134.4 tok/s.
(b) `-DM5_TREE_SUMS`, another order of additions: a block's sum by a tree. `k_lnorm` 34.5 -> 9.5 us, `k_rms`
3.8 -> 3.3. Rounding off: 912 of 912 on the 912-token text (also with the reference's choices forced) and
2,645 of 2,645 on the long text. Rounding on, against the reference runs, the accepted build beside it in the same
run: 95.86 % (95.50 to 96.49), KLD 0.00980, against 94.96 % (93.86 to 95.39), KLD 0.00926; the long text 98.36 %
(98.19 to 98.49), KLD 0.00758, against 98.49 % (98.37 to 98.68), KLD 0.00760. Against the accepted build itself
its first choices agree at 95.18 %: with the rounding on, a last bit is worth as much as the difference between
two reference runs. Over HTTP 139.1 to 143.6 tok/s on a question asked again.

**The tree is the default on the branch; `-DM5_CHAIN_SUMS` builds the form before it.** This rests on a reading of the
rule that is the lead session's, not the rule's letter: the span is a floor. With the rounding off the build agrees
with the reference at every position of both texts without forced choices, and with the rounding on its means lie
under the span on neither text (they lie above it on both), where the letter says "within". Two things said plainly:
the text a question gets can differ from the build before (95.18 % equal first choices against it), and the 912 of
912 with the rounding off is luck on a margin of 6e-8 in layer 6 at position 512, which this order of additions
happens to resolve the reference's way; it is not an improvement. The bits to compare a later build with are from now
on this build's, not step 14's.

**Experts in place, counted.** From the reference's own choices on the 912-token text against the places filled at
the start: 58.0 % of the layers have all ten experts in place, 11.8 of 28 layers a token miss, 0.1 % of the tokens
miss nowhere; of a round of four positions 21.5 % of the layers. In use, three questions of 200 tokens: 2.8, 6.9 and
3.6 % of the choices brought, 5.9, 12.4 and 7.6 layers a token. The host's choosing takes 12 to 22 us a layer beside
the copies.

**Can the card fetch an expert itself?** A kernel copying from page-locked memory of the host that the card sees:
47.5 GB/s for one expert (70 us), 52 to 53 GB/s for 10 and for 40; `cudaMemcpyAsync` 53 to 56 GB/s. The forecast
(8 to 25) was wrong. Above every threshold counted beforehand (20 to 28 GB/s), so the design in which the card
chooses and fetches, one graph a token, goes on: first the proof that the card's choice is the host's to the bit.

## Step 20: the card chooses, places and fetches the experts; the routed experts on a second stream

**The host's memory at the start.** Every start held the experts' file pages in the working set beside their
page-locked copies: 96.1 GB, 10.4 GB of the host's memory left free. A copied expert's file pages now leave the working
set: 51.5 GB, 55 GB free, the same tokens written; the locking takes 6.3 s against 4.1.

**The card's own choice and places** (`k_pick`, `k_place`, `k_fetchl`; `--card-experts`). The choice is the host's to
the bit: 125,132 choices of ten over both measure texts, none with another expert, score or weight. The experts'
page-locked memory is asked for with the mapping, and a kernel copies an expert from it at 47.5 GB/s (one) to
53 GB/s (ten or more), against 53 to 56 GB/s for `cudaMemcpyAsync`. With `--place-check` the tables are read back
after every layer: with all 7,532 places and with 20 a layer (every round replaces), a token at a time and in batches,
no table wrong, no fetched expert with other bytes than the host's, the logits the default's bits.
In the single row of a token's kernels this was SLOWER than the host's choice: 133.4 tok/s against 143.3, and 137
against 141 after the choice was rewritten (ten rounds of the largest key; 9.8 us, the places 2.0 us, an empty fetch
0.8 us). Reading a prompt in batches of 128 it was quicker: 397 to 412 tok/s against 333 to 368.

**Beside the mixer** (`--side`, `--side-pick`). The order of the other engine's source (read, nothing taken): the
router, the latent projection and its quantising first on the main stream; the fetch, the experts' two products,
their norm and the projection up on a second stream beside the mixer and the shared expert; the streams meet before
the layer's write. `--side`: the choice is the main stream's last kernel before the fork; `--side-pick`: the side's
first. The side has its own scratch for a product's quantised input; nothing else is written by both. The default's
bits over the 912-token text, with and without graphs, and the same ten texts over HTTP. A question asked again:
141.2 to 142.5 tok/s (default), 149.4 to 155.8 (`--side`), 159.6 to 166.4 (`--side-pick`); a new question 101 to 122,
122 to 149, 126 to 156. A trace of 150 tokens (default / `--side` / `--side-pick`), us a token: no kernel running
1,312 / 632 / 1,089; kernels beside each other 0 / 1,533 / 1,917; the experts' products slow by a fifth to a third
when they share the card (`k_exp1` 19.1 -> 23.8 us). Between two tokens the default spends 203 us: 34 to the copy
of the logits, 20 in the copy, 150 until the next token's first launch.

Also: the places lie in one block when the card gives it (the default's bits, the same speed); `--card-read` (the
card's tables for the prompt, the host's for the written tokens, the tables crossing in 141 us) kept the bits and the
writing speed but is off: in direct runs the 63 tokens after a prompt came at 78 tok/s against 106 with the same
number of experts fetched (757 against 756), which is not explained.

## Step 21: the side stream as the default; one residual step in one launch

**The default.** Where the experts are page-locked (the server always, `m5.exe` with `--lock-experts`) the card
chooses, places and fetches the experts and a token's routed experts go on the second stream with the choice as its
first kernel (step 20's `--side-pick`). `--row` is the path before it, kept as what the default is checked against.
If the mapping of the experts' host memory is refused, or the places are too few, a line in capitals says so and the
token goes in the row.

**One residual step** (`k_step`, the default; `--no-step`: as before). A write into the streams waits for the read
that follows it, and the two go in one launch: the waiting write, then one or two reads each through its norm. A
block's head is one launch where it was five, the mixer's write with the read before the FFN one where it was three:
809 launches a token against 1,009. One block of 1,024 threads, three values a thread; the squares lie in shared
memory and the first 256 threads add them in `k_rms`'s order, so the norm's sum is the same to the bit. A waiting
write is issued by itself wherever a stored graph begins or ends.
Bits: the tree build's over the 912-token text for `--row`, the default, `--step` with and without graphs and with
the prompt in batches, and `--row --step`; the same ten texts over HTTP. By themselves: a write and two reads 6.0 us
(9.4 as three kernels), a write and a read 4.5 (5.3). A question asked again over HTTP, in one slot: `--row` 141 to
143 tok/s, the default without the step 162 to 167, with it 170 to 173 (two of ten at 161 and 165); a new question
124 to 157 without, 147 to 162 with.

**The pause inside a reply.** Each trace of 150 tokens holds one gap of 23 to 96 ms. With the gaps listed by the
launches around them it lies between `k_embed` and the token's first kernel, where the token's graph is opened: a
graph being captured (the attention's bucket doubles and the graphs are keyed on it; the cause is read from the
place, not yet shown by a count). Not yet removed.
Without it, the default spends 180 us between the copy of the logits and the next token's first launch, 38 us before
that copy, and under 20 us a token in all other gaps.

**The pause, shown and removed.** Every capture of a graph is now told with its time and the attention's bucket. In
300 written tokens after a prompt of 28 a graph was captured after 256 tokens, when the bucket went from 256 to 512:
36.6 ms, and the longest wait between two tokens was 42.6 ms there (median 5.96). The graphs stay in the server
between requests, so a size is captured once in its life. The server now captures a written token's graphs for every
bucket up to the context at its start, by one token of each on an empty state (22 graphs in 208 to 361 ms; the start
24.6 to 25.5 s against 24.0 to 26.7 without, inside its own spread); the count of the experts' use and the place
tables are put back and the 61 to 73 places whose expert was replaced get theirs again. With it: no capture while
writing, the longest wait 7.1 ms, the tree build's bits for the first text after the start, the same ten texts as
with `--cold-graphs`. A trace of 150 tokens: no gap over 0.26 ms; 6,015 us a token.

**The built default.** `--no-step` 162 to 167 tok/s on a question asked again, the default 175.3 to 175.5 (three of
ten at 167 to 169).

**What a narrow batch costs** (912 positions, no head): a token at a time 5.71 ms; a batch of 2 10.74 ms (5.37 a
position); of 4 16.28 ms (4.07); of 8 27.5 ms (3.44). By the bytes read a batch of 4 would cost 1.5 tokens; it costs
2.85. A drafter's round of one token and three drafts would take the batch of 4, four heads and three draft steps,
over 18.5 ms, for at most 4 tokens and 2.2 to 3.2 by the reference's count: no quicker than 6 ms a token. The narrow
batch has to become cheap before the drafter can give anything.

**The first choice on the card.** With the fix (a batch's head says where its logits are) `--card-pick` gives the
host's 300 words on two prompts and the same ten texts over HTTP (first of two rounds compared). A question asked
again: 177.4 to 177.8 tok/s against 174.7 to 175.1 in the second round. Not the default yet. Single waits of 15 to
26 ms with no graph captured occur with either choice; unexplained.

**The writing speed at depth** (100 words; the longer texts are one text repeated): after 1,024 positions 152.0
tok/s, after 2,048 120.1, 2,600 119.6, 4,096 105.7. Past 2,048 positions the indexer's choice is a sort on the host
and the attention blocks are outside the graphs. `k_imask` makes that choice on the card (the default; `--host-mask`
the old way): written, not built.

**Where a narrow batch's time goes** (traced, us a batch of 2 / of 4, no head): the products k_linsb 4,540 / 6,665,
fetching missing experts 1,674 / 3,337, the two expert products 1,639 / 2,909, k_rms 629 / 634, no kernel running
under 0.8 ms. The products fit 2.4 ms + 1.06 ms a position: the weights are already read once for the whole batch,
so the guess that they were read more than once was wrong. The fetches are 0.83 ms a position, and nothing runs
beside them in a batch, where a token has them on the side stream.

**Experts shared between neighbours** (2,645 recorded positions): 2, 3 and 4 in a row use 85.4, 77.3 and 71.8 % as
many different experts as they choose: 1.60, 2.17 and 2.69 GB against 1.87, 2.81 and 3.74.

**The indexer's choice on the card** (`k_imask`, four launches over stretches of 4,096 positions): against the host's
stable sort on nine made cases (4,096, 16,384, 65,536 positions; spread scores, a part-filled last stretch, few values
with many equal and minus zeros) no position differs; 10.3 to 12.9 us at 4,096 and 16,384, 14.9 to 16.4 at 65,536, a
layer. The whole engine over 2,600 positions, every logit: the same bits as with the host's sort (`--host-mask`).
Writing 100 words, the same words either way: after 1,024 positions 149.2 tok/s (152.0 with --host-mask, where the
host's sort does nothing yet); after 2,600 153.7 against 118.0; after 4,096 145.2 against 107.6.

**Why 1,024 positions are slower than a short prompt** (traces of written words, the same build): 6,533 against 6,015
us a token. Fetching missing experts 776 against 296 us a token, the value mix of the attention 151 against 43, the
choice and places 529 against 462. The long text's words bring in more experts that are not on the card; the
attention's own growth is about 150 us. The fetches run on the side stream, so not all of their 480 us reach the clock.

**The batched product by itself** (wq of a GDP block, 8 bits, 3,072 x 3,072): 1, 2, 4, 8 positions take 8.9, 12.6,
20.0, 31.8 us on 256 rows that stay in the cache, 9.2, 12.9, 20.3, 32.9 on the whole matrix, and per matrix the same
over 32 blocks' matrices that no cache holds. A position costs 3.7 us whether the weights come from the cache or from
the memory, and whether there are 256 rows or 3,072: it waits neither for the memory nor for the arithmetic, but for
one warp's chain of steps, a position after the other. A loop of fixed length a width lets the positions' chains run
side by side with the sums in the same order.

**The first choice on the card over HTTP, again.** Ten requests, kept a piece at a time, with the host's choice and
22 graphs captured ahead, the card's with 22, the card's with 6, the host's with 6: no request differs in any piece.
The other text seen once before is not reproduced; its files were deleted, so its cause is unknown. A question asked
again: 177.0 to 177.8 tok/s with the card's choice, 174.4 to 175.5 with the host's. The host's stays the default.

**Narrow batches: the experts on the side stream** (`--side-batch`). 1,024 positions in batches of 4 and of 2 and 64
written words after them: every logit the bits of a token at a time. 912 positions, no head, two runs: batches of 2
185.4 and 185.7 tok/s, with the side 220.5 and 226.7 (10.8 ms a batch to 8.8 to 9.0); of 4 243.1 and 243.3, with the
side 284.5 and 288.0 (16.4 ms to 13.9 to 14.1); of 8 289.0 and 292.9, with the side 338.4 and 345.1.

**An expert read once for several positions** (`--share-experts`): the same bits, and slower: batches of 4 236.1 and
236.2 tok/s against 243.1 and 243.3, with the side 270.4 and 275.2 against 284.5 and 288.0; of 2 177.5 and 181.5
against 185.4 and 185.7. In the text read, of 7,168 layers of batches of 4, 3,603 have an expert all four chose and 30
none shared. The first position's warp does the others' sums one after the other: the chain the batched product waits
on, now in the experts. The run meant to test shared experts missing from the card (84 places) fell back to the row
path, which needs more places than a layer has experts: that case is not tested.

**Slow words.** Three runs of the same 300 words: the longest wait 7.4, 18.8 (word 103) and 20.6 ms (word 274). Other
words each run; the host had launched everything within 0.1 ms and waited 18.6 and 20.4 ms for the head: the card was
late, not the host. The card's memory stayed at 30.2 GB.

**The expert places simulated** on the recorded choices of the long text (the places as the engine starts and keeps
them, a tick a layer a position), misses a position: the engine's rule (the place used longest ago) 8.61 in positions
1,024 to 1,124 and 2.03 in 2,545 to 2,645; with 3 and 5 more places a layer 8.28 and 7.97, 2.00 and 1.99; keeping the
most used 43.2 and 18.0; the best possible rule, knowing which experts come next, 2.02 and 0.89. More places give
little; a better choice of what leaves could give up to four times fewer misses after 1,024 positions.

**The batched product of fixed width** (`--lin-width`). The loop over a batch's positions of a fixed length and
unrolled, each position's sum the same products in the same order: 0 of 98,304 to 786,432 results differ from the
counted kernel at 1, 2, 3, 4 and 8 positions on every GDP block's wq, and 1,024 positions in batches of 2, 4 and 8 and
64 written words after them give every logit of a token at a time. The 32 blocks' wq (339.7 MB): 426, 541, 780, 1,184
us at 1, 2, 4, 8 positions before, 267, 271, 374, 532 after. 912 positions, no head, the side on, two runs: batches
of 2 224.0 and 226.6 tok/s, 262.1 and 262.2 with it; of 4 292.6 and 291.6, 343.8 and 345.8; of 8 345.0 and 354.9,
392.0 and 416.0. A trace with both: a batch of 4 10.74 ms (k_linsbt 4.28, k_fetchl 3.33, k_exp1 and 2 3.01, k_rms
0.68 of kernels summing to 14.7 ms, the side's beside the rest), a batch of 2 7.39 ms (3.53, 1.70, 1.73, 0.68).

**The router's input recorded** (`--router-record`, a record): 2,645 positions of the long text, 28 layers, 455 MB as
BF16; none of the 227,512,320 values was not BF16 already. With it the next layer's router run on it, a guess one
layer ahead, and the host's own choice, in 60 s.

**The drafter in the engine, a token at a time** (`--mtp`, `--mtp-check`), against tools/m5_mtp.py given the engine's
own trunk states. Rounding off: the first step's state within 4.8e-7 of the largest value (1.6e-6 at the worst
position), not the same bits (the sums' order); the drafts at depth 1, 2, 3 the facit's at 282 of 283, 281 of 282,
280 of 281. Rounding on: 283 of 283, 281 of 282, 272 of 281 on the own answer; 909 of 911, 896 of 910, 877 of 909 on
the 912-token text. Its experts share the places: 0.27 to 0.47 of a step's ten were not on the card and were fetched.

**The drafter on the trunk's own greedy text** (300 answer tokens each, every position a round, n drafts fixed):

| question | draft 1 | draft 2 | draft 3 | words a round, n = 1 | n = 2 | n = 3 |
|---|---|---|---|---|---|---|
| conversation: why the sky is blue | 68.7 % | 53.9 % | 44.5 % | 1.69 | 2.06 | 2.22 |
| conversation: a week in Japan | 57.6 % | 46.2 % | 40.5 % | 1.58 | 1.84 | 1.95 |
| JSON, three books | 73.4 % | 72.5 % | 68.4 % | 1.73 | 2.27 | 2.63 |
| a Python function over a CSV | 79.1 % | 71.5 % | 70.8 % | 1.79 | 2.36 | 2.76 |

(draft 2 and 3: of the rounds where the drafts before stood.)

**The drafter on the other engine's three Mistral prompts, in its conditions** (conv and prose drawn at 0.6, top-k 20,
top-p 0.95, seed 1, 1,200 tokens; struct greedy until its end token; each token drawn with the draw of its own index,
so a draft stands exactly when it equals the row's pick; every position a round, drafts 7 deep):

| text | answer | drafts 1 to 7 stood (each of those before) | words a round, n = 1, 2, 3 | n = 7 |
|---|---|---|---|---|
| conv | 1,200 | 64.0 57.1 52.1 53.3 48.8 40.7 41.7 % | 1.64, 2.01, 2.20 | 2.38 |
| prose | 1,200 | 59.9 46.0 37.7 31.5 23.1 22.2 0 % | 1.60, 1.88, 1.98 | 2.02 |
| struct | 6,639 (ended) | 99.0 89.9 84.7 57.7 43.3 34.3 36.8 % | 1.99, 2.88, 3.63 | 4.35 |

A copy of earlier text (no weights), simulated on the same answers: on struct, with matches of 3 tokens or more and up
to 15 drafts, 4.02 words a round alone, 4.76 where it matched and the drafter's three elsewhere, 5.41 the better of
the two each round; with matches of 8 or more 2.34, 4.07, 4.27. On conv and prose it adds nothing (2.08 to 2.23 against
the drafter's 2.20; 1.93 to 1.98 against 1.98). The drafter's experts not on the card: 0.02 to 0.08 of a step's ten.

**The screened head** (`--screen`; the drafter's first choice from a 2-bit copy of all 262,144 rows, made on the card at
load, and the 8-bit head on the best 64): 298 us against the full head's 616 us a draft step. Of that, the 2-bit products
232 us (214 MB, 0.92 TB/s: half the card's bandwidth, so the decoding is the bound), the best 64 in three sorts 33, 16
and 16 us, the 8-bit rows and the pick 5 us. The same first choice as the full head in 99.81 % (conv), 99.51 % (prose)
and 99.92 % (struct) of the drafts, and words a round unchanged to two places on all three answers (prose 1.87 to 1.88
at n = 2). The chance of each draft against how often it stood is in the log of the slot (part d's table).

**Writing with drafts, first version** (`--spec`: the drafter a step at a time with the screened head, the copy of
earlier text, the drafts a round by expected tokens a millisecond; the window's head still a row at a time with the
logits to the host; each part waited for by itself). The same text as without drafts in all six runs. Tokens/s from the
first written token to the last, without drafts and with:

| text | without | with | words a round | ms a round: drafter, screened head, batch, head, pick, rows, rest |
|---|---|---|---|---|
| conv (0.6) | 150.7 | 126.6 | 1.63 | 0.80, 0.71, 8.30, 0.97, 0.54, 0.16, 1.39 (12.87) |
| prose (0.6) | 157.4 | 125.3 | 1.38 | 0.73, 0.61, 7.30, 0.73, 0.51, 0.11, 1.06 (11.05) |
| struct | 150.4 | 214.2 | 3.55 | 1.47, 1.08, 9.73, 2.50, 0.27, 0.78, 0.73 (16.55) |

Struct without the copy 215.7, with 3 drafts always 213.9. The window of two rows was taken once in every run: its
first use captured its graphs (95 to 130 ms), the rule's cost of it stayed there and it never took it again. On struct
the round grows from 15.5 ms (positions 1,300 to 2,600) to 16.9 ms (5,400 to 6,700): the drafter's steps and rows
1.3 + 0.7 to 1.7 + 1.0 ms, the batch 9.4 to 10.2 ms.

**Writing with drafts, second version** (the windows' graphs warmed, costs that skip a lone capture, the guard, the
window's head as one batched product with the best logits of each row on the card, the drafter's rows of a round as
one batch). The same text as without drafts in every run; the batched rows gave the same drafts and the same count
standing in all 198 rounds of a check against a row at a time (rows 0.60 to 0.19 ms a round).

| text | without | with | words a round | windows of 1, 2, 4 | ms a round |
|---|---|---|---|---|---|
| conv (0.6) | 151.6 | 177.1 | 1.52 | 215, 546, 29 | 8.57 |
| prose (0.6) | 158.4 | 183.0 | 1.46 | 223, 592, 5 | 7.99 |
| struct | 150.8 | 282.8 | 3.34 | 73, 95, 1820 | 11.81 |

On struct the copy took 950 of 1,988 rounds and wrote 3,279 words. Conversation written greedily without drafts:
156.4 tokens/s against 151.6 drawn.

**Over HTTP, the other engine's three prompts in its conditions** (the server; /v1/completions with the prompt's ids,
streamed; the server's clock). Without drafts, the best logits of a row on the card: conv 159.1, prose 166.2, struct
152.9 tokens/s; with all logits to the host as before: conv 154.2, struct 152.7, the same texts. With drafts (`--spec`),
the same texts: conv 174.7, prose 179.0, struct 225.7. In the server the rounds of prose and struct stayed at the
window of two rows (758 and 3,342 rounds, no copy), where the command's struct took the window of four and the copy:
what the rule learned on the request before carried over. (A first run of this measurement was void: a server was
not stopped and the next two loaded beside it.)

## Past 2,048 positions (2026-12-21)

The model's sparse attention lets a position attend 2,048 earlier ones, chosen by an indexer. Up to 2,048 positions that is
all of them.

**A fault, corrected.** With `--spec`, a window of two or four rows past 2,048 positions attended every position, without
the indexer's choice: the written text could differ from the one without drafts. A continued chat and the same chat read
cold differed in 2 of 12 turns. Since `029e509` each row of a window takes its own indexer weights, choice and mask, as a
token by itself does. Compared step by step (`--win-check`: query, weights, scores, mask, output) no window differs from its
rows taken one at a time; the texts with fixed windows are those without drafts, and the 12 turns are equal.

**The chosen keys only** (`--attn-list`, the default; `--no-attn-list` takes it off). The scores are computed for the chosen
2,048 keys and not for every position, and from 8,192 positions the values are summed over that list, in the same order of
addition. The same bits: at 12K positions 0 of 78,496 token attentions differ from the masked form (`--attn-check`), and 0
of 440 windows at 12K and 0 of 303 at 32K (`--win-check`).

| positions | ms a round, masked | ms a round, `--attn-list` | words a round | whole run, s |
|---|---|---|---|---|
| 11,760 | 12.08 | 11.41 | 1.63, 1.63 | 2.96, 2.80 |
| 15,984 | 13.41 | 12.66 | 1.76, 1.76 | 2.28, 2.15 |
| 32,368 | 16.65 | 12.91 | 1.57, 1.42 | 3.16, 2.73 |

One run each, 300 to 400 words, the command and not the server; the text is the same in both columns.

**The drafter over its chosen keys** (`--mtp-sparse`, off). It can change the drafts, never the text. With a fixed window a
round is quicker (12K positions: 12.88 to 12.33 ms with two rows, 18.68 to 17.87 with four), but with the engine choosing
the window the 12K run took 3.09 s for 2.96. Off until that is measured further.

**The writing speed over HTTP** was last measured before the correction above, at `15f2ed2` with `--spec --mtp-graph`
(the graph is the default since), `ENGINE_CTX` 8,400, tokens/s by the server's clock, one run (struct two): conv 174.2,
prose 183.1, struct 264.7 and 263.7. The texts were those without drafts. Conv and prose stay under 2,048 positions; struct
is 6,640 tokens long, so most of it was written in the faulty form, which was quicker (15.10 ms a round against 15.91 for
four rows on another text): its number is not one for the present code.

**Switches for checks and measurements, not for use:** `--win-check`, `--win-rows`, `--attn-check`, `--spec-fixed`,
`--spec-record`, `--spec-log`, `--pause-test`, `--mtp-check`, `--round-test`, `--pick-check`, `--place-check`, `--place-clock`
and the `--bench` family. **Tried, not quicker, left off:** `--exp-v2`, `--exp-group`, `--exp-tile`, `--pick-warp`,
`--pick-two`, `--draft-skip`.

## A prompt in wide pieces (`engine/m5_prompt*.cuh`, 2026-12-21)

The server reads a prompt of 384 tokens or more in pieces of up to 16,384 positions, layer by layer. (`--long-read <n>`:
from n tokens. `--no-long-read`: every prompt by the token path, a token or a batch at a time.) While it reads, it borrows
expert places from the card for its buffers and brings every expert that has no place through two of them, one filled
while the other is in use. The places are then left empty and filled again as experts are chosen.

**What it is equal to.** Itself, bit for bit, whatever the size of its pieces. Not the token path: the sums are taken in
another order, so the two differ by the model's own rounding noise. Over the 2,645 tokens the first choice is the same at
2,597 to 2,600 positions, 98.19 to 98.30 %, mean KLD 0.0061 to 0.0071; independent runs of the reference agree with each
other at 98.19 to 98.30 %, 0.0060 to 0.0084 ("The rule for a build"). A reply after it can therefore differ from one after
`--no-long-read`, a word here and there. With and without `--spec` it is the same reply.

**The card's memory.** The places leave `ENGINE_MEMFLOOR` MB (2200) of the card unused, counted with every program on it
as the driver counts it. What other programs take after the start is not followed.
