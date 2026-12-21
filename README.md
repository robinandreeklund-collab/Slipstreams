# Slipstream

An LLM inference engine written from scratch for one GPU generation. Hand-written CUDA kernels, no framework in the
hot path, one captured CUDA graph per decode step, and its own weight format that the tensor cores multiply directly.

The goal is the fastest inference we can reach on a single RTX 5090 (sm_120), for one request and for hundreds at
once, measured against other engines on the same model and the same machine.

> Research code. Everything stated here is measured; the full log of measurements, dead ends and decisions is in
> [ANALYSIS-AND-MVP-PLAN.md](ANALYSIS-AND-MVP-PLAN.md).

## Contents

- [What it is](#what-it-is)
- [Status](#status)
- [Results](#results)
- [How it works](#how-it-works)
- [The weight format](#the-weight-format)
- [How correctness is checked](#how-correctness-is-checked)
- [Build and run](#build-and-run)
- [The interface](#the-interface)
- [Repository layout](#repository-layout)

## What it is

| | |
|---|---|
| **Hardware** | One NVIDIA RTX 5090, 32 GB. The kernels are written for sm_120 and nothing else. |
| **Models** | Qwen3.5-2B and Qwen3.5-9B (complete), Qwen4-35B-A3B (the target, in progress), Mistral 5 Nano (95B, experts partly in host memory; first version). |
| **Engine** | A decode step is a fixed chain of kernels captured as one CUDA graph. All streams take their step together and share one read of the weights. |
| **Weights** | Either an MLX 4-bit checkpoint read as is, or Slipstream's own format: 3 to 4 bits per weight, coded from the float original. |
| **Server** | OpenAI-compatible HTTP, own tokenizer, continuous batching, streaming, greedy or seeded sampling. |
| **Interface** | A chat page the server hands out itself: three files, no build step, no framework. |
| **Method** | Every piece is checked against an independent implementation before it is timed, and every design decision has a microbenchmark behind it in `bench/`. |

## Status

| Model | Engine | Own format | Server |
|---|---|---|---|
| Qwen3.5-2B | done | done | done |
| Qwen3.5-9B | done | done | done |
| Qwen4-35B-A3B | done for text, checked on the real weights | 4 bits, calibrated through the engine: KL 0.065 to the float model, 91 % top-1 on held-out text | done (greedy decoding, DFlash2 block drafter) |
| Mistral 5 Nano | done for text | no: the release's own numbers | done, one request at a time |

Still missing for Qwen4: images and video. A request with a `temperature` is drawn with it, `top_p`, `top_k` and `seed`,
drafted as a greedy one is and about as fast; a request that names no temperature is greedy.

## Results

All numbers are from one RTX 5090 under Windows 11, greedy decoding unless stated.

### Throughput through HTTP

Slipstream with its own format at 3.5 bits, tokens per second at 1 / 8 / 32 / 64 concurrent requests, measured with
`bench/loadgen.cpp`. The KL column is against the float original, with the MLX 4-bit file of the same model beside it
for scale.

| Model | Loaded from disk | KL, own format | KL, MLX 4-bit | 1 | 8 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | 1.11 GB | 0.096 | 0.178 | 1,621 | 7,099 | 18,064 | 26,309 |
| Qwen3.5-9B | 4.07 GB | 0.188 | 0.249 | 361 | 2,451 | 5,753 | 8,891 |

What the table does and does not say:

- **One request on 2B.** A lone greedy request is decoded by passes over the known token and a draft of the next
  one from the model's own draft head (`mtp.*`, packed by `tools/pack_mtp.py`); a draft that holds gives two
  tokens in one pass, and the tokens are the same as without drafts. Without it (`SERVE_PAIR=0`) the figure is
  961, so the drafts are worth 56 %. 9B does not have this yet.
- **Size.** Everything the engine reads: the coded matrices (0.83 GB and 3.48 GB) plus the embedding table, which
  is still taken from the MLX file (0.29 GB and 0.57 GB). On 2B the output layer shares the embedding in the MLX
  file and is coded separately in the own format, which is why the own format is not smaller there.
- **Quality.** 2B: KL on 5,120 positions of text that neither pack has seen (160 documents); the next token agrees
  with the float model's on 86.0 % of the positions for the own format and 81.3 % for MLX 4-bit, and the paired
  difference in KL is 0.081 +- 0.007. The own-format file is the pack calibrated on 39,445 positions
  (`s3p5h`). 9B: the same measurement, on 5,120 held-out positions - KL 0.188 for the own format at 3.5 bits
  against 0.249 for MLX 4-bit, a paired difference of 0.061 +- 0.011, with the next token agreeing with the float
  model's on 84.2 % of positions against MLX's 84.0 %. Both models are therefore measurably closer to the float
  original than the MLX 4-bit file is, in a smaller file, on text neither pack has seen. The earlier 9B figure of
  0.089 came from 288 positions the calibration had seen and was optimistic; this one replaces it.

Slipstream also reads the MLX 4-bit file as it is: through HTTP 664 tok/s (2B) and 198 tok/s (9B) at one request, and
on 9B 1,679 / 4,235 / 5,065 at 8 / 32 / 64. Inside the process, without HTTP, that file runs at 1,289 tok/s (2B) and
319 tok/s (9B) for one stream.

### By concurrency, through HTTP

`bench/loadgen.cpp`, 256 tokens per request. Each cell is tokens per second / time to first token.

| Concurrent requests | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Slipstream 2B, own format 3.5 bits | 1,502 / 2.8 ms | 6,700 / 5.3 ms | 17,629 / 10.4 ms | 25,876 / 13.1 ms | 29,502 / 25.9 ms |
| Slipstream 9B, own format 4.0 bits | 329 / 7.3 ms | 2,219 / 15.7 ms | 5,282 / 31.6 ms | 8,776 / 38.5 ms | 9,526 / 71.3 ms |
| Slipstream 9B, MLX 4-bit | 198 / 22.7 ms | 1,679 / 29.1 ms | 4,235 / 44.7 ms | 5,065 / 65.8 ms | |

### Own format against MLX 4-bit

Qwen3.5-9B. Quality is measured against the float original on 288 positions; speed is inside the process.

| Weights | File | KL to the original | Same top-1 | 64 streams | 128 streams |
|---|---|---|---|---|---|
| MLX 4-bit (4.5 bits per weight) | 5.04 GB | 0.141 | 87.8 % | 5,369 tok/s | 5,753 tok/s |
| Own format, 3.5 bits | 3.48 GB | 0.130 | 89.2 % | 9,053 tok/s | 10,238 tok/s |
| Own format, 4.0 bits | 3.98 GB | 0.058 | 93.8 % | 8,860 tok/s | 9,944 tok/s |

Smaller, closer to the original, and about 1.7 times faster at 64 streams. Packing with calibration data (work in
progress) brings the 3.5-bit file to KL 0.089 and the 4.0-bit file to 0.038.

### Latency and saturation

| | Qwen3.5-2B | Qwen3.5-9B |
|---|---|---|
| Time to first token, 900-token prompt | 33 ms | 95 ms |
| The same prompt fed one token per step | 965 ms | 3,177 ms |
| Time to first token, 16,384-token prompt | 0.47 s | 1.38 s |
| Time to first token, 32,000-token prompt | 1.28 s | 3.82 s |
| Peak throughput, 256 streams, in process | 34,800 tok/s | 11,800 tok/s |
| Peak throughput, 256 streams, through HTTP | 31,000 tok/s | 10,500 tok/s |

Sampling (temperature, top_p, top_k, seed) costs 3 to 8 % per step, and a seeded request repeats exactly whatever
else is in the batch.

### Qwen4-35B-A3B

The real weights in the own format at 4 bits (17.3 GB of coded matrices), answering through HTTP. Measured
2026-12-21 on 63f06f7 with `bench/loadgen.cpp`: a different prompt per request, 256 tokens each, greedy, median of three runs,
16 slots at context 2048. Tokens per second in total / time to first token:

| Concurrent requests | No drafter | Server with the DFlash2 drafter |
|---|---|---|
| 1 | 466 / 6.5 ms | 873 / 5.2 ms |
| 2 | 762 / 7.2 ms | 1,139 / 9.2 ms |
| 4 | 1,169 / 8.8 ms | 1,553 / 9.8 ms |
| 8 | 1,746 / 10.9 ms | 2,133 / 11.3 ms |
| 16 | 2,404 / 15.9 ms | 2,891 / 18.9 ms |

With 32 slots or fewer every request drafts (`ENGINE_LANES`; with more slots, eight at a time): one launch checks every
request's guesses, and the drafter proposes all their next blocks in one batch. With different prompts the requests choose
different experts, so the more requests, the more of the experts a step reads.

**The next turn of a conversation (2026-12-19).** A conversation that goes on is not read again: the server keeps the state
where the last reply began. Time to the first token over HTTP, a log with a question about it and then a second question, eight
slots, `ENGINE_LONG=262144`, with the drafter; the median of six conversations:

| Conversation so far | Read cold | Next turn |
|---|---|---|
| 51,000 tokens | 1.58 s | 15.1 ms |
| 130,000 tokens | 4.26 s | 15.1 ms |
| 260,000 tokens | 9.46 s | 18.1 ms |

The ids of a long message are kept, so a conversation's length costs next to nothing; what is new is read in one launch,
which also picks the first token; and that token is sent before the drafter has finished. The replies are the same, token
for token, as from a server that takes none of these shortcuts. `ENGINE_STAMPS=1` prints where the time of a request went.

The reply itself is also part of the next prompt, written differently from how it was generated. It is read between the turns,
once the server has been idle for 10 ms, so a long reply no longer delays the question after it:

| The reply before | Read when the question comes | Read ahead |
|---|---|---|
| 1,000-1,900 tokens | 59-73 ms | 11-12 ms |

A question that comes while the reply is being read waits for what is left of it; another conversation waits for one launch. With
fewer than 400 tokens left to read (`ENGINE_AHEADMIN`) the reply is read with the question instead, so a question that comes soon
after a short reply does not wait for a launch that has just begun. Over 56 agentic turns, the median to the first byte is 32-34 ms
when the question comes 20-30 ms after the reply (47-49 ms without this rule), and 32 ms when it comes after 200 ms (30 ms).
`ENGINE_AHEAD=0` turns it off.

Qwen3.5-2B and 9B do the same in the own format. Time to the first token of the next turn, over HTTP:

| | 2B, read again | 2B, kept | 9B, read again | 9B, kept |
|---|---|---|---|---|
| After a reply of 800-1,900 tokens | 20-61 ms | 4-5 ms | 73-265 ms | 10-26 ms |
| After a short reply | 20-45 ms | 4-5 ms | 78-132 ms | 10-15 ms |
| A conversation of 15,000 tokens | 432-455 ms | 7-11 ms | 1,294-1,347 ms | 15-24 ms |

Every reply is the one a full read gives, alone and with eight at once. The MLX file read as it is keeps nothing: its
sums are floats and depend on how the prompt was cut.

**One stream, longer replies (2026-12-19).** One request over HTTP, 512 tokens
asked (the last reply ends after 138), greedy, best of four (`bench/one_stream.py`), with the weights calibrated through the engine (KL 0.065 to the
float model, 91 % top-1 on held-out text):

| Reply | No drafter | With the DFlash2 block drafter |
|---|---|---|
| A short story | 463 tok/s | 631 tok/s |
| How a transformer picks a token | 463 tok/s | 774 tok/s |
| A Python function | 463 tok/s | 1,146 tok/s |
| `def quicksort(arr):` continued | 461 tok/s | 1,417 tok/s |

The table of 2026-12-15 was also too low for a reason of its own: the script's clock started before it connected, and Python on
Windows takes about 17 ms to connect when the connection has a timeout. It now connects first.

The drafter proposes seven tokens, the model checks them in one launch and keeps the prefix it agrees with, so every
reply is the same text with and without it (the hashes are compared in the run, and between the runs). What decides the rate is how much
of a text the drafter can call. The step was 2.31 ms at every position of the context on 2026-12-15; the floor at the card's bandwidth is 0.82.
`bench/results/q4-where-we-stand.txt` has each change with its measurement.

What the table does and does not say:

- **Quality.** Calibrated through the engine, the file is at KL 0.065 to the float model and agrees with its next
  token on 91 % of held-out positions.
- **Context.** Every figure in the table was taken at a 1,024-token context, which `bench/serve-bench.ps1` now pins
  rather than inherits. The server's own default is **4,096**, because a reasoning model cannot answer inside 1,024:
  asked for one sentence about CUDA graphs, the 2B spent all 1,005 tokens the smaller context leaves and produced
  nothing after its thinking block. 4,096 costs 0.33 GB more at eight slots, measured, and removes that
  floor - though not reliably: the same question has been answered in 1,699 tokens and has twice here run to 2,400
  and 3,800 without closing its thinking block at all, with nothing repeated. `enable_thinking: false` answers it in
  31. So the shipped default and the measured configuration differ on purpose, the table says which it is, and a
  reasoning model's token budget is the model's property rather than this engine's.
- **Drafting on 2B.** The 2B figures are with its draft head: on this prompt it leaves 1.958 tokens per pass, so
  1,621 tok/s is a 1,208 microsecond step emitting almost two tokens. With the head off (`SERVE_PAIR=0`) the same
  request is 961.
- **What the prompt does to the rate.** The continuation measured above repeats itself -
  " Paris.\n\nThe capital of France is London.\n\nThe capital of France is Berlin." - which is the text a draft
  head predicts best, and 1.958 tokens a pass is near the structural ceiling of 2. Three recorded chat answers on
  the same card, at the same 1.19 to 1.20 millisecond step, run 1,435 to 1,534 tok/s because they accept 1.71 to
  1.84 (`bench/results/chat-recording-rates.txt`). The step does not move; the tokens a step do. Read 1,621 as this
  engine's rate on predictable text and about 1,500 as its rate on an argument.
- **Same prompt in every request.** The client sends one prompt to all concurrent requests, so with greedy decoding
  they choose the same experts and Slipstream reads each expert once for eight of them. With different prompts the
  engine alone ran 32 streams at 2,433 tok/s in the build of that day, where this run shows 2,900.
- **Prompts.** A prompt goes in beside the decoding: a launch carries one column per decoding request and up to 128
  consecutive prompt positions of the requests that are starting, with the same arithmetic as one token per step
  (the tokens are identical). Fed one token per step, the same server measures 174 / 516 / 1,020 / 2,865 tok/s and
  255 / 358 / 374-382 / 515-526 ms.

The engine alone, without HTTP and without the drafter, a different prompt in every stream (2026-12-17):

| Streams | Per step | Throughput |
|---|---|---|
| 1 | 2.2 ms | 452 tok/s |
| 8 | 4.6 ms | 1,748 tok/s |
| 16 | 6.8 ms | 2,367 tok/s |
| 32 | 9.7 ms | 3,287 tok/s |
| 64 | 14.3 ms | 4,475 tok/s |
| 128 | 27.2 ms | 4,707 tok/s |

128 streams fit on the card only with `Q4_G16=0`, the older form of the DeltaNet state, and a short context (256 here).

The floor for one stream is 1.10 ms per token (1.98 GB of weights read per token at the card's memory
bandwidth), so the step is twice that. The model is ready 20 seconds after start: the n-gram table of 41 GB
stays in its files and the host looks up the 16 rows a token needs.

### Mistral 5 Nano

95.2B parameters, 6.7B active a token. The release is 63 GB, so it does not fit the card: 49.6 GB of routed experts lie
page-locked in host memory, the card holds as many as there is room for and fetches the rest as they are chosen. The
engine multiplies with the release's own numbers; nothing is coded again.

One stream over HTTP with `--spec`, the RTX 5090 at its own clocks, the middle of three runs that gave the same text:

| Written text | Tokens | Tokens/s | The three runs |
|---|---|---|---|
| Conversation, temperature 0.6 | 1,200 | 178.5 | 175.1 to 179.2 |
| Prose, temperature 0.6 | 1,200 | 185.2 | 182.7 to 186.0 |
| Structured text, greedy | 6,640 | 251.6 | 251.2 to 264.6 |

| Prompt | First token after |
|---|---|
| 1,304 tokens | 0.50 s |
| 4,425 tokens | 0.54 s |
| 15,064 tokens | 0.96 s |
| 31,744 tokens | 1.98 s |

The prompts are one run each. All of it is from the build of commit 4585967. The most card memory was 30,537 MiB, all
programs together.

The details, step by step, are in [MISTRAL5.md](MISTRAL5.md).

## How it works

**One graph per step.** Tokens, positions and all state live on the device, so a decode step is the same chain of
kernels every time. It is captured once as a CUDA graph and launched once per token. A kernel inside the graph costs
0.8 microseconds to start on this machine (`bench/gridsync.cu`), so the step time is the kernels' own latency. That
figure is awaiting a retake on a quiet host: a second card of the same architecture measures 0.40 microseconds a
node, flat from 64 to 1,024 nodes, and the launch share of a step was corrected from a third to about 18 % when the
first measurement here turned out to have been taken while the machine was packing a model (see
`bench/results/what-a-launch-costs.txt`, where every number carries the same mark, and `bench/quiet-machine.ps1`,
which refuses to measure above 12 % processor or 5 % card load). If 0.40 is what a quiet host gives here as well,
the launch share is half of 18 %.

**All streams share one read of the weights.** A matrix product is `y[stream] = W x[stream]` for every stream in the
batch at once, so the weights cross the memory bus once per step regardless of how many requests are running.

**Integer tensor cores.** Activations are rotated, scaled so that the largest is 127 and rounded to int8. Weights
are decoded from their codes into unsigned bytes inside the kernel and multiplied with `mma` (u8 x s8, 32 columns per
instruction). Sums are exact integers, so a request gets the same tokens whether it runs alone or in a batch of 256.

**Continuous batching.** The server keeps a fixed number of slots. Requests join and leave between steps, prompts
are ingested in chunks of up to 256 columns that carry several requests at once.

**Qwen4 specifics.** Four residual streams with learned gates between layers, 256 routed experts per layer with
eight chosen per token, sparse attention with a learned index, and a hashed n-gram embedding of 160 million rows.
The router runs on the device and writes a job table, so the host never sees a choice; streams that chose the same
expert share one read of it. The n-gram table (41 GB) stays in host memory, mapped for the device.

## The weight format

Slipstream codes weights from the float original into tiles that the product kernel reads directly. There is no
decompression step and no intermediate float matrix: the bytes in the file are the bytes the kernel multiplies.

The format builds on published work. The trellis code inside each tile is [FITQ](https://github.com/Morrowmake/fitq)'s
(t3p5 / t4), used under the Apache-2.0 licence, as `engine/qformat.py` says. Rotating the weights with a Hadamard
transform before coding them with a trellis was introduced by [QTIP](https://arxiv.org/abs/2406.11235) (NeurIPS 2024).
What is Slipstream's own is the container - which weights form a tile and how its words are laid out for the
kernel - and the search that packs each row.

### The idea

| Step | What | Why |
|---|---|---|
| 1. Rotate | Columns are multiplied by a fixed vector of signs and passed through a Walsh-Hadamard transform in blocks of up to 4,096 columns | Spreads outliers, so every weight of a row has about the same size |
| 2. Scale | Each row gets one float scale | The rotated row then fits a fixed integer grid |
| 3. Code | The scaled weights are coded with a trellis code at 3, 3.5 or 4 bits per weight | A trellis code spends its bits on the sequence, not on each weight alone, and reaches a lower error than rounding at the same size |

At run time the input vector takes the same rotation (once per vector, shared by every matrix that reads it), is
rounded to int8, and the product is an integer sum:

```
y[row] = (sum(code[row][k] * x8[k]) - centre * sum(x8)) * x_scale * row_scale[row]
```

### Codes

| Name | Bits per weight | Bytes per tile | Squared weight error |
|---|---|---|---|
| `t3` | 3.0 | 3,072 | |
| `t3p5` | 3.5 | 3,584 | |
| `t4` | 4.0 | 4,096 | 0.51 % |

### Tiles

A tile is 16 rows by 512 columns, laid out for one warp: each of the 32 lanes owns 256 weights (two rows, 128
columns each) as 16-byte words, a few coarse words that hold the trellis path and fine words that hold two more bits
per weight. A lane decodes four weights with a few multiplications and masks, so decoding costs little more than
reading.

```
matrix [N rows][K columns]  ->  [N / 16][K / 512] tiles  ->  [words][32 lanes][16 bytes]
```

Rows are padded to a multiple of 16 and columns to a multiple of 512.

### Files

A packed model is a directory:

| File | Content |
|---|---|
| `q-<tag>.bin` | Every coded matrix, one after the other |
| `q-<tag>.txt` | Manifest: `name offset size` per entry |
| `q4-dense.bin`, `q4-dense.txt` | What stays as floats: embeddings, norm weights, small tables (Qwen4) |
| `dims.txt` | The model's dimensions as compiler flags; the engine is built for one model |
| `tok.bin` | The tokenizer table |

Each matrix has three manifest entries:

| Entry | Type | Content |
|---|---|---|
| `<name>.Q` | bytes | The tiles. The code is read from the size |
| `<name>.R` | float32 `[N]` | Row scales, with the code's unit folded in |
| `<name>.G` | float32 `[K]` | The sign vector of the rotation |

Matrices that read the same vector share their sign vector, so the vector is rotated and rounded once. In Qwen4 the
256 experts of a layer are one matrix, expert `e` being a range of rows.

### Packing a model

```
python engine\pack_q.py  <float model dir> <packed dir> <tag>          Qwen3.5
python engine\pack_q4.py <float model dir> <packed dir> <tag>          Qwen4 (resumable)
```

The encoder (`tools/trellis_enc.cu`) runs on the GPU. `engine/qformat.py` is the format in plain Python: it codes,
decodes and is what the reference implementations use.

## How correctness is checked

Nothing is timed before it matches an independent implementation.

| What | Against | Result |
|---|---|---|
| Qwen3.5 engines | A numpy reference (`ref/qwen35_ref.py`) and TensorFold's output | Same tokens on the reference prompts |
| Server under load | Each request run alone | Identical tokens, whatever else is in the batch |
| Qwen4 reference (`tools/q4_ref.py`) | transformers, on the real checkpoint | Same tokens, residual norms within 1.3e-6 |
| Tokenizer (`tools/tok_suite.py`) | The models' own tokenizers, 13,742 strings each for Qwen4 and Qwen3.5 | 1.1 million tokens each, 0 mismatches |
| Tokenizer, text that never splits | The plain merge rule, 1,440 pieces; and the time for 100 kB | 0 differ; at most 20 ms |
| Qwen4 chat protocol | The model's chat template, 3,000 conversations | 500,983 tokens, 0 mismatches |
| Qwen4 engine (`engine/q4.cu`) | The reference with the engine's integer arithmetic, layer by layer on the same input | Median relative difference 6e-8, all generated tokens equal |
| Qwen4 batching | 40 streams with different prompts against runs alone | Identical tokens |

## Build and run

Windows, MSVC 2022 build tools, CUDA 13.5. `nvcc` drives the host compiler, so run `vcvars64.bat` from the
build tools in the shell first, or every command below ends in `nvcc fatal : Cannot find compiler 'cl.exe' in
PATH`. The 2B weights in this format are published at
[raess1/Slipstream-Qwen3.5-2B](https://huggingface.co/raess1/Slipstream-Qwen3.5-2B) (2.0 GB), so a machine can run
the engine without packing anything itself. For another card - what to install, how to prove the engine computes the
right thing there, what to measure and which knobs to sweep - see
[RUNNING-ON-ANOTHER-CARD.md](RUNNING-ON-ANOTHER-CARD.md). Note that the products are Ampere instructions: sm_80 or
newer is required, and Turing (sm_75) cannot build the engine at all.

**Qwen3.5 from an MLX 4-bit checkpoint**

```
nvcc -O3 -std=c++17 -arch=sm_120 -I engine -o engine\v2.exe engine\v2.cu
python engine\pack.py <MLX 4-bit model dir> <packed dir>
engine\v2.exe <packed dir> <new tokens> <streams, multiple of 8> <prompt token ids...>
```

**The server**

```
nvcc -O3 -std=c++17 -arch=sm_120 -I engine -o engine\serve.exe engine\serve.cu
python tools\make_tok.py <model dir with tokenizer.json> <packed dir>
engine\serve.exe <packed dir> <slots> [port, default 8212]
```

The tokenizer has a test suite of its own, which needs the processor only: the ids against the model's tokenizer, text that
never splits, and that the code is plain 64-bit x86, for AMD and Intel alike. It has been run on an AMD processor.

```
python tools\tok_suite.py <model dir> <packed dir> [<model dir> <packed dir> ...]
```

**Qwen4**

```
python engine\pack_q4.py <model dir> <packed dir> t4
nvcc -O3 -std=c++17 -arch=sm_120 <flags from dims.txt> -I engine -o engine\q4.exe engine\q4.cu
engine\q4.exe <packed dir> t4 --tokens a,b,c --new 32 [--streams n]
engine\q4.exe random t4 --tokens a,b,c --new 32 [--streams n]        (random weights, for timing)
engine\q4.exe <packed dir> t4 --docs docs.txt --logits out.bin         (float32 logits after every position; one document per line)
engine\v2.exe <weights dir> 1 <streams> --docs docs.txt --logits out.bin   (the same for 2B and 9B; streams at least the document count)
```

**The Qwen4 server**

```
nvcc -O3 -std=c++17 -arch=sm_120 <flags from dims.txt> <flags from the drafter's dims.txt> -I engine -o engine\serve-q4.exe engine\serve_q4.cu
engine\serve-q4.exe <packed dir> <tag> <slots> [port, default 8212]
```

The tag names the weight file inside the packed directory, `q-<tag>.bin`, so a directory packed with more than one
layout can be served either way. The server hands out `ui/` and answers `GET /v1/info` as `engine\serve.exe` does.
`ENGINE_CTX` sets the context of every slot, default 2,048. A prompt alone is read `ENGINE_WIDE` tokens a launch, default
4,096. `ENGINE_LONG=131072` gives the first slot that much instead,
for one long conversation beside short ones: with eight slots of 8,192 it takes 27.8 GB of the card, the drafter
included. `usage.prompt_tokens_details.cached_tokens` is the number of prompt tokens a request did not have to read again.

How a prompt's launches are chosen (Qwen4). A launch costs its whole width, however many of its columns hold a token. A lone prompt's
rest is read in the cheapest way by times measured on an RTX 5090 (2026-12-19), from the launch to the first token, drafter loaded:

| Columns | 8 | 32 | 80 | 128 | 256 | 384 | 512 | 640 | 768 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ms | 6.5 | 8.6 | 11.5 | 13.2 | 19.1 | 17.2 | 19.6 | 22.4 | 26.1 | 31.2 | 57.5 | 104 |

What is just over a width goes as that width and a narrow launch for the rest: a prompt of 1,046 tokens got its first byte over HTTP
after 39.4 ms instead of 58.5, one of 2,112 after 69.4 instead of 105.4. The widths 384, 640 and 768 take 128 MiB more of the card.
On another card the order may differ. `ENGINE_SPLIT=0` is the old rule: the narrowest width that takes them all, without those three.

When several requests are new, the shortest prompts are read to their end first. The price is paid by the longest: with 16 new
questions beside 16 that write, the mean first word came after 110 ms instead of 147, and the last one's after 326 instead of 248.
`ENGINE_SJF=0` gives each the same share, as before.

`ENGINE_DRAFTER=<packed drafter dir>` loads a draft model, and the
server proposes blocks for up to `ENGINE_LANES` requests at a time, default as many as there are slots, at most 32 (8 with more than 32 slots; 0: only for one that is alone; a lane takes 38 MB). The drafter's flags have to be
on the command line that builds the server: without them it does not compile.

A request among others sends a guess to be checked when the drafter gives it, with those before it, at least 0.5, and 0.4 when more
than eight requests are at work: a column costs less the wider the launch is. `ENGINE_LTHR=<share>` sets both. 0.4 against 0.5
(2026-12-20, 20 sets of prompts, 95 % interval, all tokens / wall time): everyday +1.9 ± 0.3 % at 16 streams, +1.5 ± 0.3 % at 24,
+1.1 ± 0.3 % at 32, where an earlier test of 18 other sets gave +0.2 ± 0.4 %; reasoning +1.3 ± 0.4 % at 16, +1.4 ± 0.9 % at 32; tool
calls at 16 no difference shown. At eight or fewer it was not shown to gain, so truetok, which asks 1, 4 and 8 at a time, does not
see this. 0.3 loses 2 % on everyday at 2, 4 and 32.

A round's time has steps: with eight requests 8 columns take 5.1 ms, 10 take 6.0, 16 take 7.1 and 18 take 7.9, where the kernels for few
columns end. With two to eight requests at work the weakest guesses are left out when the round then gives more tokens a millisecond, by
tables of those times (an RTX 5090's, for 2, 4 and 8 requests) and of how often a guess holds. `ENGINE_STAIRS=0` checks every guess over the
threshold. On against off (2026-12-20, 24 sets of prompts, 95 % interval), at 2, 4 and 8 streams: everyday +1.1 ± 0.6, +1.6 ± 0.5 and
+1.5 ± 0.3 %; reasoning +2.0 ± 0.9, +2.7 ± 0.7 and +3.3 ± 0.9 %; agentic turns +2.6 ± 0.8 % at 4 and +2.3 ± 0.8 % at 8; tool calls +1.4 ± 1.2 %
at 4, no difference shown at 8. The replies are the same. Together with the kernels for few columns reaching 32 of them, truetok's own requests,
sent at once and replayed 80 times with each version: 1,353 → 1,385 tok/s at 4 (+2.4 ± 0.4 %) and 1,882 → 1,947 at 8 (+3.4 ± 0.3 %); one at a
time no difference shown. A single such burst differs by some 34 tok/s at 4 and 45 at 8 (standard deviation), so one run does not show it.
The experts' products in their form for few columns up to 32 of them, the same test again: 1,393 → 1,425 at 4 (+2.3 ± 0.2 %) and 1,957 → 2,005 at 8
(+2.4 ± 0.1 %). `tools/burst_pair.py` is that test, for two servers and a folder of thirteen requests.

Tool calls draft with weights of their own when there are any: `ENGINE_TOOLDRAFT=<packed drafter dir>`, or the folder
`<drafter dir>-tools` when it exists (empty: off), holds a second set for the same drafter, trained on tool calls. The two sets
change places on the card (135 MB) when a request with tools begins, alone or among others; the reply is the same with either.
Request by request, one at a time over HTTP against the MTP head (mean of the pairs, 95 % interval): BFCL +26.9 ± 2.7 %, agentic turns
+12.4 ± 3.3 %, everyday +0.15 ± 0.15 % (2026-12-19, commit 52c9a6c). The MTP head is not loaded beside such a set.
The weights: [drafter-tools-1](https://github.com/robinandreeklund-collab/Slipstreams/releases/tag/drafter-tools-1); put the files in
`<drafter dir>-tools` and the server finds them. `tools/drafter/` has the scripts that made them. Without a set, requests with
tools draft with the MTP head.

Tool calls: the model writes every argument as text, so the tool's JSON schema decides its type (`True` for a boolean is
`true`, `12345` for a string stays a string). With `"stream": true` a call goes out as it is written: the name, strings as
they grow, any other value when it is whole. `tools/check_call_types.py` checks both.

Room for the answer: a chat reply that still reasons when `ENGINE_RESERVE` tokens are left (default 1,024, at most
`ENGINE_RESERVE_SHARE` = 50 % of what it may write; 0: off) has its reasoning closed there, so that it answers instead of
running out. **This changes such replies**, and the server says at start that it is on. `ENGINE_RESERVE_SAY` is text to put before the close.

Short replies (Qwen4): a chat request that allows at most `ENGINE_BRIEF` tokens (default 2,048, reasoning included; 0: off), brings
no tools and says nothing of how much to reason is run at the model's **low** reasoning effort instead of high. **This changes such
replies**: at high effort the reasoning often takes the room of the answer, which is then cut off. `reasoning_effort` or
`enable_thinking` in the request goes before it. Requests with tools keep high effort, because at low one a reply that needs several
calls now and then leaves one out.
On questions of our own (2026-12-16), high against low: 240 writing tasks with a checkable demand 72.5 % against 81.2 %, 240 MATH
problems 83.3 against 85.4, 240 MMLU-Pro STEM questions 90.8 against 90.4, 40 programming tasks 34 right against 33.

A reply that ends while it still reasons is returned with that text as its `content` too (Qwen4): the model now and then writes its
whole answer there, and the client would otherwise get an empty one.

**Clock tuner** (tried on Windows with an RTX 5090)

Finds the highest core and memory clock offsets at which every reply is still the same as at the card's own clocks:

```
python -I tools\clocks\helper.py                                          (as administrator, in its own window)
python tools\clocks\tune.py engine\serve-q4.exe <packed dir> <tag>        (search, about 25 minutes, then back to the card's own clocks)
python tools\clocks\tune.py engine\serve-q4.exe <packed dir> <tag> --hold 225 2000        (keeps a setting until Ctrl-C)
```

Only the helper needs administrator rights. It sets the two offsets and nothing else, at most +300 MHz core and +3,000 memory,
and puts the card back when the tuner stops asking. Greedy replies are the same at every clock, so one that differs is a fault
of the card, and the search steps back from it. **An overclock can still crash the driver, with everything that runs on the
card, or give wrong results without a sign:** save your work first, and run your own long job at a setting before trusting it.

On our RTX 5090 (2026-12-16) with Qwen4-35B-A3B, the same engine and the whole truetok suite, one run each:

| | Card's own clocks | Core +225, memory +2,000 |
|---|---|---|
| Quality | 87.4 % | 87.4 %, every one of 1,892 tasks with the same outcome |
| One stream | 1,070 tok/s | 1,111 tok/s |
| Four / eight at once | 1,188 / 1,697 tok/s | 1,290 / 1,724 tok/s |
| Cold prefill | 31,797 tok/s | 32,638 tok/s |
| Mean power | 399 W | 417 W |

Other figures in this file are at the card's own clocks.

Model dimensions are compile-time constants. `dims.txt` in a packed directory holds the flags for that model; the
defaults are Qwen3.5-2B.

**Mistral 5 Nano**

```
python -I tools/make_tok.py <release dir> <packed dir>
python -I engine/pack_m5.py <release dir> <packed dir>
python -I tools/check_pack_m5.py <release dir> <packed dir> --all
nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -fmad=false -DM5_FLOAT_SUMS <flags from m5-dims.txt> -I engine -o engine\serve-m5.exe engine\serve_m5.cu
engine\serve-m5.exe <packed dir> 8213 --spec
```

The packed directory is 9 GB and points into the release's files, so keep the release where it was packed from. The
packer needs no GPU. `ENGINE_CTX` is the longest text, prompt and reply together (8192 unless set).

| Flag | What |
|---|---|
| `--spec` | Write with drafts: the release's own MTP block, and a copy of earlier text. The same text as without. |
| `--long-read <n>` | Read prompts of `n` tokens or more in wide pieces; 384 unless given. |
| `--no-long-read` | Read every prompt by the token path, whatever its length. |
| `--expert-use <file>` | Fill the card at the start with the experts used most so far, and keep that record. |

Limits of this version:

- One request at a time. Others wait in a queue; nothing is batched.
- Nothing is kept between requests: every prompt is read from its first token, a continued chat too.
- The experts take 50 GB of page-locked host memory. It was run on a machine with 128 GB.
- The experts fill what is left of the card, less a margin of 2600 MB. What other programs hold at the start is counted;
  a program started after the server takes from the margin, and when it is used up Windows moves memory out and the
  engine slows down. `set ENGINE_MEMFLOOR=<MB>` before the start changes the margin: more leaves room for other
  programs, less puts more experts on the card (100 MB is about 30 of its some 7,200).
- Text only.
- A prompt read in wide pieces is added up in another order than by the token path, so the two are equal within the
  model's own rounding noise and not bit for bit, and now and then a word differs. Over 2,645 positions the first
  choice was the same at 98.2 to 98.3 %. For scale: on another text, of 912 positions, two runs of the reference with
  different numbers of threads agree at 94.9 %.

## The interface

The engine comes with a face. `engine/serve.exe` hands out `ui/` itself, so there is one command and no second
process:

```
engine\serve.exe <packed dir> 8 8212
```

Then open `http://127.0.0.1:8212/`. Three files -- `ui/index.html`, `ui/app.css`, `ui/app.js`, 45 kB together --
read once at start and answered from memory. No build step, no framework, no dependency, nothing fetched from
the web. A request never names a file: three paths map to three fixed names, so there is nothing to traverse.

It is a chat window, in light and dark, that works in a narrow window as well as a wide one. What makes it this
project's rather than any other's is where the numbers are. Under every answer, in one grey line, is the rate and
the time to first token as the page received them, and under that, dimmer, the same two as the engine's own clock
measured them -- the second excludes the socket, so it reads a little better, and the two are labelled rather
than silently merged. While an answer streams, the rate ticks live. The first screen, before anything is asked,
says what is loaded: the weight format, the shape, the context, the slots and the card, from `GET /v1/info`. If
the engine is not running, that same line becomes the command that starts it.

Tokens arrive faster than a screen can refresh -- at 1,571 tok/s one lands every 0.64 ms, against a repaint every
8 to 16 ms -- so the page collects what arrives and writes the DOM once per animation frame. The stream is still
token by token; the painting cannot be, and a page that tried would stutter and make the engine look slow.

`ui/README.md` has the rest, and `ui/mock-engine.py` stands in for the engine so the page can be worked on
without a GPU.

## Repository layout

| Path | What |
|---|---|
| `engine/v1.cu` | Single-stream engine for Qwen3.5 |
| `engine/v2.cu` | Many-stream engine for Qwen3.5: the product kernels, the own format, prompt ingestion |
| `engine/serve.cu` | The HTTP server on `v2.cu` |
| `engine/serve_q4.cu` | The HTTP server on `q4.cu`: slots, the model's chat protocol, reasoning and tool calls in the reply |
| `engine/net.h` | The network thread both servers share |
| `engine/q4.cu` | The Qwen4 forward pass |
| `engine/m5.cu`, `engine/serve_m5.cu`, `engine/m5_prompt*.cuh` | Mistral 5 Nano: the forward pass, its HTTP server, the reading of long prompts |
| `engine/tok.h`, `engine/chat_q4.h`, `engine/chat_m5.h`, `engine/json.h` | Tokenizer, the chat protocols, JSON |
| `tools/drafter/` | The drafter's second weight set, for tool calls: data, training, packing |
| `engine/pack.py`, `engine/pack_q.py`, `engine/pack_q4.py` | Packers: MLX 4-bit, own format for Qwen3.5, own format for Qwen4 |
| `engine/pack_m5.py`, `tools/m5_ref.py`, `tools/check_pack_m5.py` | Mistral 5 Nano: packer, reference, check of the pack |
| `engine/qformat.py` | The weight format in Python |
| `ref/` | Numpy reference of Qwen3.5 and reference token files |
| `tools/` | Reference and checks for Qwen4 (`q4_ref.py`, `q4_truth.py`, `check_chat.py`), quality evaluation, the trellis encoder |
| `tools/clocks/` | The clock tuner: `tune.py` searches and checks, `helper.py` sets the offsets as administrator |
| `ui/` | The chat interface the server hands out: three files, plus a stand-in server for working without a GPU |
| `bench/` | Microbenchmarks behind the design decisions, the load generator, results in `bench/results/` |
| `ANALYSIS-AND-MVP-PLAN.md` | The full log: every measurement, decision and dead end, in order |
