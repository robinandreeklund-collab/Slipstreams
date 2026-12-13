# Slipstream

An LLM inference engine written from scratch for one GPU generation: hand-written CUDA kernels, no framework in the
hot path, one CUDA graph per decode step. The goal is the fastest inference we can reach on an RTX 5090 (sm_120),
measured against TensorFold on the same model and the same machine.

Status: research code. Greedy decoding only, no server yet. Everything in here is measured; the full log of
measurements, dead ends and decisions is in [ANALYSIS-AND-MVP-PLAN.md](ANALYSIS-AND-MVP-PLAN.md).

## Where it stands (2026-12-12)

Qwen3.5-2B, MLX 4-bit, RTX 5090. Slipstream is timed in-process, TensorFold 1.4.2 (stock) through its HTTP API, so
the two columns are not yet measured with the same client.

| Streams | Slipstream | TensorFold |
|---|---|---|
| 1 | 1,289 tok/s | 712 tok/s |
| 8 | 5,021 tok/s | 3,585 tok/s |
| 32 | 13,377 tok/s | 5,928 tok/s |
| 64 | 17,103 tok/s | 6,060 tok/s |

Time to first token for a 32-token prompt: 4.1 ms in the prompt-ingestion prototype (TensorFold: 17 ms over HTTP).

Qwen3.5-9B, MLX 4-bit, the same file in both engines (the 9B path is ported but not tuned yet):

| Streams | Slipstream | TensorFold |
|---|---|---|
| 1 | 319 tok/s | 251-260 tok/s |
| 8 | 1,728 tok/s | 1,348-1,401 tok/s |
| 32 | 4,380 tok/s | 2,465-2,493 tok/s |
| 64 | 5,313 tok/s | 2,464-2,470 tok/s |

Tokens are checked against a numpy reference implementation (`ref/qwen35_ref.py`) and against TensorFold's output.

### Own weight format (experimental, `V2_Q`)

Weights coded from the float original into trellis-coded tiles that the kernel multiplies with integer tensor cores
(`engine/pack_q.py`, `engine/qformat.py`, `k_mmq` in `engine/v2.cu`). Qwen3.5-9B, quality against the float original
on 288 positions, and speed at 64 streams:

| Weights | File | KL to the original | Same top-1 | 64 streams | 128 streams |
|---|---|---|---|---|---|
| MLX 4-bit (4.5 bits per weight) | 5.04 GB | 0.141 | 87.8 % | 5,369 tok/s | 5,753 tok/s |
| Own format, 3.5 bits | 3.48 GB | 0.130 | 89.2 % | 9,053 tok/s | 10,238 tok/s |
| Own format, 4.0 bits | 3.98 GB | 0.058 | 93.8 % | 8,860 tok/s | 9,944 tok/s |

The table is timed inside the process, before the DeltaNet step was split in two kernels (5-8 % faster since).

### Server (`engine/serve.cu`)

An OpenAI-compatible HTTP server on the many-stream engine: own tokenizer, continuous batching (requests join and
leave between steps), streaming. With the own weight format every request returns exactly the tokens it gives when
run alone, whatever else is in the batch. Measured with the same client (`bench/loadgen.cpp`) against TensorRT-LLM
1.3.0 serving the unquantized 9B model on the same card; 256 tokens per request, greedy, tokens per second / time to
first token:

| Concurrent requests | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Slipstream 2B, own format 3.5 bits | 805 / 5.8 ms | 5,848 / 8.7 ms | 16,859 / 11.5 ms | 25,621 / 17.6 ms | 29,361 / 26.4 ms |
| Slipstream 9B, own format 4.0 bits | 254 / 18.7 ms | 1,874 / 25.9 ms | 5,330 / 36.1 ms | 8,619 / 42.1 ms | 9,526 / 71.3 ms |
| Slipstream 9B, MLX 4-bit | 198 / 22.7 ms | 1,679 / 29.1 ms | 4,235 / 44.7 ms | 5,065 / 65.8 ms | |
| TensorRT-LLM, 9B, bf16 | 94 / 27.7 ms | 688 / 55.2 ms | 2,543 / 73.1 ms | 4,610 / 115.1 ms | did not run |

Decoding is greedy or sampled (temperature, top_p, top_k, seed); a seeded request repeats exactly, whatever else
is in the batch, and sampling costs 3 to 8 % per step. Prompts are ingested in chunks of up to 256 columns that
carry several requests at once: the time to first token for a 900-token prompt is 33 ms on 2B and 95 ms on 9B
(965 ms and 3,177 ms with one token per step), and when 64 requests of 100 tokens arrive together the median is
126 ms on 2B (215 ms by steps). The engine saturates from 128 streams: 34,800 tokens per second on 2B and 11,800 on
9B alone at 256 streams, 31,000 and 10,500 through HTTP. Details in sections 24-33 of the plan.

### Qwen4-35B-A3B (in progress)

The target model: 40 layers of four residual streams, 256 routed experts per layer, sparse attention with a learned
index, a hashed n-gram embedding of 160 million rows. What exists (plan section 36): a reference forward pass
checked against transformers on tiny random models (`tools/q4_ref.py`), the model's tokenizer and chat protocol
(`engine/tok.h`, `engine/chat_q4.h`; 0 mismatches against the originals), a packer into the engine's tile format
(`engine/pack_q4.py`) and the whole forward pass on the GPU (`engine/q4.cu`), which matches the reference layer by
layer on a tiny model (median relative difference 6e-8). The reference matches transformers on the real checkpoint
(the same tokens, norms within 1.3e-6).

First step times, with random weights in the real sizes while the real weights are being packed (plan section 37,
`bench/results/q4-step.txt`): one stream 4.9 ms per token (203 tokens/s), 64 streams 2,776 tokens/s, 128 streams
3,261 tokens/s. The floor for one stream is about 0.9 ms (1.65 GB of weights read per token).

## Layout

| Path | What |
|---|---|
| `engine/v1.cu` | Single-stream engine: one token per step, weights read as 4-bit codes straight from the packed file |
| `engine/v2.cu` | Many streams per step: shared-weight matrix product on bf16 tensor cores, tile-contiguous weight format, prompt-ingestion prototype |
| `engine/pack.py` | Packs an MLX 4-bit checkpoint into the engine's weight stream |
| `engine/compare.py`, `engine/compare_v2.py` | Run an engine binary on the reference prompts and classify every divergence |
| `ref/` | Numpy reference of the model, reference token files |
| `engine/serve.cu`, `engine/tok.h` | HTTP server on `v2.cu` (slots, step graphs, continuous batching) and the tokenizer |
| `bench/` | Microbenchmarks behind the design decisions, the load generator (`loadgen.cpp`, `serve-bench.ps1`), results in `bench/results/` |
| `tools/` | Offline analysis (weight entropy, output-head statistics) |
| `report/` | A status snapshot as an image |

## Build and run

Windows, MSVC 2022 build tools, CUDA 13.5:

```
nvcc -O3 -std=c++17 -arch=sm_120 -I engine -o engine\v1.exe engine\v1.cu
nvcc -O3 -std=c++17 -arch=sm_120 -I engine -o engine\v2.exe engine\v2.cu

python engine\pack.py <MLX 4-bit model dir> <packed dir>      (writes dims.txt: the -D flags for that model)
engine\v1.exe <packed dir> <new tokens> <prompt token ids...>
engine\v2.exe <packed dir> <new tokens> <streams, multiple of 8> <prompt token ids...>

nvcc -O3 -std=c++17 -arch=sm_120 -I engine -o engine\serve.exe engine\serve.cu
python tools\make_tok.py <model dir with tokenizer.json> <packed dir>      (writes tok.bin)
engine\serve.exe <packed dir> <slots> [port, default 8212]
```

The model dimensions are compile-time constants (`M_H`, `M_LAYERS`, `M_INTER`, `M_KH`, `M_VH`, `M_QH`, `M_KVH`,
`M_UNTIED_HEAD`); the defaults are Qwen3.5-2B, and `dims.txt` in a packed directory holds the flags for that model.

Both engines print the generated token ids, the top-2 margin of every position and the time per step.
