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
| 1 | 1,279 tok/s | 712 tok/s |
| 8 | 4,950 tok/s | 3,585 tok/s |
| 32 | 12,691 tok/s | 5,928 tok/s |
| 64 | 16,211 tok/s | 6,060 tok/s |

Time to first token for a 32-token prompt: 4.1 ms in the prompt-ingestion prototype (TensorFold: 17 ms over HTTP).

Qwen3.5-9B (MLX 4-bit) builds from the same source in both engines and reproduces the reference tokens (single
stream: 288 of 288; many streams: identical up to one near-tie). Single stream runs at about 315 tok/s; the
many-stream numbers and the TensorFold comparison on the same file are still to be measured.

Tokens are checked against a numpy reference implementation (`ref/qwen35_ref.py`) and against TensorFold's output.

## Layout

| Path | What |
|---|---|
| `engine/v1.cu` | Single-stream engine: one token per step, weights read as 4-bit codes straight from the packed file |
| `engine/v2.cu` | Many streams per step: shared-weight matrix product on bf16 tensor cores, tile-contiguous weight format, prompt-ingestion prototype |
| `engine/pack.py` | Packs an MLX 4-bit checkpoint into the engine's weight stream |
| `engine/compare.py`, `engine/compare_v2.py` | Run an engine binary on the reference prompts and classify every divergence |
| `ref/` | Numpy reference of the model, reference token files |
| `bench/` | Microbenchmarks behind the design decisions, results in `bench/results/` |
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
```

The model dimensions are compile-time constants (`M_H`, `M_LAYERS`, `M_INTER`, `M_KH`, `M_VH`, `M_QH`, `M_KVH`,
`M_UNTIED_HEAD`); the defaults are Qwen3.5-2B, and `dims.txt` in a packed directory holds the flags for that model.

Both engines print the generated token ids, the top-2 margin of every position and the time per step.
