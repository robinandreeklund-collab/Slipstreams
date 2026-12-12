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

On Qwen3.5-2B the same format gives 25,120 tok/s at 64 streams and 28,866 at 128 (17,324 and 19,621 with the MLX
file). For reference, TensorRT-LLM 1.3.0 serving the unquantized 9B model on the same card reaches 94 / 680 / 2,520 /
4,558 tok/s at 1 / 8 / 32 / 64 concurrent requests (measured through its HTTP server, so not yet the same
measurement). Details in sections 24-27 of the plan.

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
