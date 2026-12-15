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
| **Models** | Qwen3.5-2B and Qwen3.5-9B (complete), Qwen4-35B-A3B (the target, in progress). |
| **Engine** | A decode step is a fixed chain of kernels captured as one CUDA graph. All streams take their step together and share one read of the weights. |
| **Weights** | Either an MLX 4-bit checkpoint read as is, or Slipstream's own format: 3 to 4 bits per weight, coded from the float original. |
| **Server** | OpenAI-compatible HTTP, own tokenizer, continuous batching, streaming, greedy or seeded sampling. |
| **Interface** | A chat page the server hands out itself: three files, no build step, no framework. |
| **Method** | Every piece is checked against an independent implementation before it is timed, and every design decision has a microbenchmark behind it in `bench/`. |

## Status

| Model | Engine | Own format | Server | Compared against |
|---|---|---|---|---|
| Qwen3.5-2B | done | done | done | TensorFold 1.4.2 |
| Qwen3.5-9B | done | done | done | TensorFold 1.4.2, TensorRT-LLM 1.3.0 |
| Qwen4-35B-A3B | done for text, checked on the real weights | packed at 4 bits, uncalibrated: top-1 against float 88.3 % against the stock build's 94.7 % on the same positions | done (greedy decoding) | TensorFold 1.4.2 |

Still missing for Qwen4: sampling in the server, images and video, drafting with the MTP head, long context, and a
quality measurement of the packed weights.

## Results

All numbers are from one RTX 5090 under Windows 11, greedy decoding unless stated.

### Against TensorFold 1.4.2

Engine plus weight format on each side, both through HTTP: Slipstream with its own format at 3.5 bits, TensorFold
with the MLX 4-bit file. Tokens per second at 1 / 8 / 32 / 64 concurrent requests.

| Model | Engine and weights | Loaded from disk | KL to the float original | 1 | 8 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | Slipstream, own format 3.5 bits | 1.11 GB | 0.096 | 1,621 | 7,099 | 18,064 | 26,309 |
| | TensorFold, MLX 4-bit | 1.06 GB | 0.178 | 712 | 3,585 | 5,928 | 6,060 |
| Qwen3.5-9B | Slipstream, own format 3.5 bits | 4.07 GB | 0.188 | 361 | 2,451 | 5,753 | 8,891 |
| | TensorFold, MLX 4-bit | 5.04 GB | 0.249 | 251-260 | 1,348-1,401 | 2,465-2,493 | 2,464-2,470 |

What the table does and does not say:

- **Client.** Slipstream is measured with `bench/loadgen.cpp`, TensorFold with `bench/bench.py`. The two
  clients have not been compared on the same server, so read the lead at one request (1.35 to 1.4 times) with that
  in mind; the lead at 32 and 64 is far outside what a client can change.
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

The same MLX 4-bit file in both engines, Slipstream through HTTP as well: at one request TensorFold is faster
(2B: 664 against 712 tok/s, 9B: 198 against 251-260), from 8 requests Slipstream is (9B: 1,679 / 4,235 / 5,065
against 1,348-1,401 / 2,465-2,493 / 2,464-2,470). Inside the process, without HTTP, Slipstream runs that file at
1,289 tok/s (2B) and 319 tok/s (9B) for one stream.

### Against TensorRT-LLM 1.3.0, through HTTP

Both servers measured with the same client (`bench/loadgen.cpp`), 256 tokens per request. TensorRT-LLM serves the
unquantized 9B model. Each cell is tokens per second / time to first token.

| Concurrent requests | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Slipstream 2B, own format 3.5 bits | 1,502 / 2.8 ms | 6,700 / 5.3 ms | 17,629 / 10.4 ms | 25,876 / 13.1 ms | 29,502 / 25.9 ms |
| Slipstream 9B, own format 4.0 bits | 329 / 7.3 ms | 2,219 / 15.7 ms | 5,282 / 31.6 ms | 8,776 / 38.5 ms | 9,526 / 71.3 ms |
| Slipstream 9B, MLX 4-bit | 198 / 22.7 ms | 1,679 / 29.1 ms | 4,235 / 44.7 ms | 5,065 / 65.8 ms | |
| TensorRT-LLM 9B, bf16 | 94 / 27.7 ms | 688 / 55.2 ms | 2,543 / 73.1 ms | 4,610 / 115.1 ms | did not run |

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
| Peak throughput, 256 streams, in process | 34,800 tok/s | 11,800 tok/s |
| Peak throughput, 256 streams, through HTTP | 31,000 tok/s | 10,500 tok/s |

Sampling (temperature, top_p, top_k, seed) costs 3 to 8 % per step, and a seeded request repeats exactly whatever
else is in the batch.

### Qwen4-35B-A3B

The real weights in the own format at 4 bits (17.3 GB of coded matrices), answering through HTTP. Both servers
measured with `bench/bench.py`, 256 tokens per request, greedy. TensorFold runs its own file of the same model,
`TFQ-4.05` (4.05 bits). Tokens per second in total / time to first token:

| Concurrent requests | Slipstream, own format 4 bits | TensorFold 1.4.2, TFQ-4.05 |
|---|---|---|
| 1 | 188 / 32 ms | 20-21 / 286 ms |
| 4 | 566 / 54-63 ms | 44 / 691-700 ms |
| 8 | 1,048 / 105-113 ms | does not load |
| 32 | 2,901-2,903 / 321-332 ms | does not load |

**One stream since then (2026-12-15).** The table above is the first server. One request over HTTP now, 512 tokens
asked, greedy, best of three (`bench/one_stream.py`), with the weights calibrated through the engine (KL 0.065 to the
float model, 91 % top-1 on held-out text):

| Reply | No drafter | With the DFlash2 block drafter |
|---|---|---|
| A short story | 427 tok/s | 545 tok/s |
| How a transformer picks a token | 427 tok/s | 730 tok/s |
| A Python function | 429 tok/s | 1,005 tok/s |
| `def quicksort(arr):` continued | 423 tok/s | 1,179 tok/s |

The drafter proposes seven tokens, the model checks them in one launch and keeps the prefix it agrees with, so every
reply is the same text with and without it (the hashes are compared in the run, and between the runs). What decides the rate is how much
of a text the drafter can call. TensorFold publishes about 226 tok/s without a drafter and 462 to 637 with this one
on the same card. The step is 2.31 ms at every position of the context; the floor at the card's bandwidth is 0.82.
`bench/results/q4-where-we-stand.txt` has each change with its measurement.

What the table does and does not say:

- **Quality is not compared yet.** TensorFold states a KL of 0.035 to the float model for its file. The Slipstream
  file has a squared weight error of 0.51 % per matrix and gives the float model's answer on the test prompt, but
  its KL has not been measured, and it was packed without calibration.
- **Context.** Every figure in the table was taken at a 1,024-token context, which `bench/serve-bench.ps1` now pins
  rather than inherits. The server's own default is **4,096**, because a reasoning model cannot answer inside 1,024:
  asked for one sentence about CUDA graphs, the 2B spent all 1,005 tokens the smaller context leaves and produced
  nothing after its thinking block. 4,096 costs 0.33 GB more at eight slots, measured, and removes that
  floor - though not reliably: the same question has been answered in 1,699 tokens and has twice here run to 2,400
  and 3,800 without closing its thinking block at all, with nothing repeated. `enable_thinking: false` answers it in
  31. So the shipped default and the measured configuration differ on purpose, the table says which it is, and a
  reasoning model's token budget is the model's property rather than this engine's.
- **Drafting, and it is not symmetric.** Slipstream's figures are with its draft head: on this prompt it leaves
  1.958 tokens per pass, so 1,621 tok/s is a 1,208 microsecond step emitting almost two tokens. With the head off
  (`SERVE_PAIR=0`) the same request is 961. TensorFold's first request of a prompt runs with drafts from its MTP head
  and reaches 29-31 tok/s, but repeated requests resume from its prompt cache and decode without drafts, which is
  what the table shows. So the 2.28 times at one request is our drafting against their caching, and the like-for-like
  without drafts on either side is 961 against 712, or 1.35 times. Both are in the table's own terms; neither should
  be quoted as the other. (The sentence here used to read "Slipstream does not draft yet", which was true when the
  table was first measured and became false at cc6a00c.)
- **What the prompt does to the rate.** The continuation measured above repeats itself -
  " Paris.\n\nThe capital of France is London.\n\nThe capital of France is Berlin." - which is the text a draft
  head predicts best, and 1.958 tokens a pass is near the structural ceiling of 2. Three recorded chat answers on
  the same card, at the same 1.19 to 1.20 millisecond step, run 1,435 to 1,534 tok/s because they accept 1.71 to
  1.84 (`bench/results/chat-recording-rates.txt`). The step does not move; the tokens a step do. Read 1,621 as this
  engine's rate on predictable text and about 1,500 as its rate on an argument.
- **TensorFold at 8 and 32** refuses to start on this card: it asks for 30.0 GB (8 requests, context 8192; 28.9 GB
  at context 2048) and 62.6 GB against 28.3 GB available. Slipstream ran 32 slots at context 2048.
- The card was at 85 % utilization and 220 W during the TensorFold run, so it is not a fallback path.
- **Same prompt in every request.** The client sends one prompt to all concurrent requests, so with greedy decoding
  they choose the same experts and Slipstream reads each expert once for eight of them. With different prompts the
  engine alone runs 32 streams at 2,433 tok/s (table below) where this run shows 2,900.
- **Prompts.** A prompt goes in beside the decoding: a launch carries one column per decoding request and up to 128
  consecutive prompt positions of the requests that are starting, with the same arithmetic as one token per step
  (the tokens are identical). Fed one token per step, the same server measures 174 / 516 / 1,020 / 2,865 tok/s and
  255 / 358 / 374-382 / 515-526 ms.

The engine alone, without HTTP (`bench/results/q4-step.txt`):

| Streams | Per step | Throughput |
|---|---|---|
| 1 | 5.0 ms | 199 tok/s |
| 8 | 8.6 ms | 909 tok/s |
| 32 | 12.7 ms | 2,433 tok/s |
| 64 | 22.5 ms | 2,732 tok/s |
| 128 | 39.4 ms | 3,181 tok/s |

The floor for one stream is about 0.9 ms per token (1.65 GB of weights read per token at the card's memory
bandwidth), so the step is 5.5 times above it. The model is ready 20 seconds after start: the n-gram table of 41 GB
stays in its files and the host looks up the 16 rows a token needs.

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
| Qwen4 tokenizer | The model's own tiktoken encoding, 9,518 strings | 455,240 tokens, 0 mismatches |
| Qwen4 chat protocol | The model's chat template, 3,000 conversations | 500,983 tokens, 0 mismatches |
| Qwen4 engine (`engine/q4.cu`) | The reference with the engine's integer arithmetic, layer by layer on the same input | Median relative difference 6e-8, all generated tokens equal |
| Qwen4 batching | 40 streams with different prompts against runs alone | Identical tokens |

## Build and run

Windows, MSVC 2022 build tools, CUDA 13.5. The 2B weights in this format are published at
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

**Qwen4**

```
python engine\pack_q4.py <model dir> <packed dir> t4
nvcc -O3 -std=c++17 -arch=sm_120 <flags from dims.txt> -I engine -o engine\q4.exe engine\q4.cu
engine\q4.exe <packed dir> t4 --tokens a,b,c --new 32 [--streams n]
engine\q4.exe random t4 --tokens a,b,c --new 32 [--streams n]        (random weights, for timing)
engine\q4.exe <packed dir> t4 --docs docs.txt --logits out.bin         (float32 logits after every position; one document per line)
engine\v2.exe <weights dir> 1 <streams> --docs docs.txt --logits out.bin   (the same for 2B and 9B; streams at least the document count)
```

Model dimensions are compile-time constants. `dims.txt` in a packed directory holds the flags for that model; the
defaults are Qwen3.5-2B.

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
| `engine/tok.h`, `engine/chat_q4.h`, `engine/json.h` | Tokenizer, Qwen4 chat protocol, JSON |
| `engine/pack.py`, `engine/pack_q.py`, `engine/pack_q4.py` | Packers: MLX 4-bit, own format for Qwen3.5, own format for Qwen4 |
| `engine/qformat.py` | The weight format in Python |
| `ref/` | Numpy reference of Qwen3.5 and reference token files |
| `tools/` | Reference and checks for Qwen4 (`q4_ref.py`, `q4_truth.py`, `check_chat.py`), quality evaluation, the trellis encoder |
| `ui/` | The chat interface the server hands out: three files, plus a stand-in server for working without a GPU |
| `bench/` | Microbenchmarks behind the design decisions, the load generator, results in `bench/results/` |
| `ANALYSIS-AND-MVP-PLAN.md` | The full log: every measurement, decision and dead end, in order |
