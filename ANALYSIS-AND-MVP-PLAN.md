# Slipstream – a custom inference engine for the RTX 5090: analysis, architecture proposal and MVP plan

*Translated from the Swedish working document; measurements and dates are unchanged.*

Date: 2026-12-11. Everything below that is a measured value comes from sources (linked at the end) – nothing has yet been measured on your machine. Targets and ceiling values are my own calculations and are marked as such.

## 0. Goal and working rule

**Goal:** the world's fastest inference engine – highest speed and lowest latency, first on an RTX 5090.

**Rule (applies to all code and all phases):**

1. **Performance comes before effort.** That a solution requires more work is never a reason to choose a slower one. The amount of work is reported as information, not as an objection.
2. **Every line is reviewed for maximum performance.** No code in the hot path is approved unless we know what it costs: every kernel, every memory read, every sync point and every host call has a measured cost in microseconds.
3. **Everything is measured before and after.** A change is kept only if the measurement shows that it is faster or equally fast. Even 1 ms or a few microseconds count. Measurements are made with the GPU free, median of several runs, and raw data is saved.
4. **Phase by phase with a clear target.** Every phase has a measurable target and is done only when the target has been measured, not when the code has been written.
5. **We measure against the floor, not just against the competitor.** Every sub-step is compared with its theoretical limit (memory bandwidth, the capacity of the tensor cores, the launch floor). The distance to the floor is the list of what remains.
6. **No assumptions about what is fastest.** Alternatives (megakernel versus PDL chain, FP4 versus nibbles, layout variants) are built and measured against each other; the measurement decides.
7. **Correctness is fixed.** The output must match the reference; a faster engine that produces different tokens does not count.

## 1. Starting point

**Your machine:** RTX 5090 (32 GB, compute capability 12.0 = sm_120), driver 610.88, CUDA Toolkit 13.5 with nvcc, Ryzen 9 9950X3D, 126 GB RAM, Python 3.12, WSL is available. Missing: MSVC (cl), CMake, Ninja, Zig, Rust.

**Already in place (found in another local project and in a local TensorFold installation):**

- TensorFold 1.4.2 built for Windows with `-Dsm=120` in three variants: `inst142-orig` (the stock 1.4.2 build + FITQ loading only), `inst-1.4.2` (with our own patch) and `inst-main`. Source clones exist in `tf142`, `tf142-orig`, `tf-main`.
- Zig 0.17 (`%LOCALAPPDATA%\zig`) and MSVC 2022 Build Tools are present, just not in PATH. WSL build scripts exist (`wsl-*.sh`), but no TensorFold binary was found in PATH in Ubuntu-24.04.
- Downloaded model: Qwen3.5-9B in FITQ 5 bit (7.8 GB). Qwen3.5-2B is not downloaded.
- Another model server that normally occupies the GPU is currently running `inst-1.4.2` on port 1234 with the 9B model and occupies about 28.9 of 32 GB VRAM.
- Our own measurements on this 5090 (Dec 10, 9B FITQ): stock 1.4.2 gives 131 tok/s without MTP and 185 with; the patched build gives 167 and 216 respectively; first token 249 ms versus 179 ms. PDL gave nothing measurable for 9B, and splitting across the card's 170 SMs gave nothing measurable.

Consequence for the plan: 9B is closer to bandwidth-bound, so the gain per launch is smaller there. 2B is the right model for proving the latency gain, and the same model family means the engine can then be scaled to the 9B model used by the other model server.

**Interpretation of "integrated directly against tensor":** the engine talks directly to the CUDA driver and the MMA instructions of the tensor cores – no PyTorch, cuBLAS or other framework in the hot path.

## 2. How TensorFold does it (source code studied, v1.4.2 from Dec 9)

Canonical repo: `ashhart/TensorFold`, Apache-2.0, Zig binary + hand-written CUDA kernels.

| Area | Their solution | Weakness we can exploit |
|---|---|---|
| Decode step | Many small kernels: about 11 launches per DeltaNet layer, 14–15 per attention layer, plus head. About 300 launches per token for Qwen3.5-2B (my estimate from their code) | Launch and sync cost dominates for small models on a fast GPU |
| Quantized matmul | MLX affine 4-bit, group 64. `mma.sync` directly on raw nibbles as bf16, affine correction in an fp32 epilogue. cp.async pipeline, split-K via clusters | Generic templates with M/N/K as runtime arguments – nothing is specialized for the model's exact shapes |
| Compilation | nvcc ahead of time, template instances per tile shape, per SM architecture | No runtime specialization, no megakernel |
| CUDA Graphs / PDL | Graph replay exists, PDL is opt-in | Graph removes host cost but not the start/stop of the kernels |
| Sampling | Greedy argmax on the GPU | How the host reads back the token per step was not found |
| Concurrency | `--parallel N`, "lanes" are shared between rounds | Their own documentation: 8 streams give 0.72–0.85× vLLM (27B model). Community measurement: 16 parallel 62 versus vLLM 253 tok/s |
| The speed gain | Mainly speculative decoding (drafter/MTP) with bit-exact verification + prefix reuse | Not a faster base step – they guess several tokens per step |
| Windows | From source only (Zig 0.17 + MSVC + CUDA 13). `tensorfold benchmark` is not supported on Windows | We must have our own neutral measurement client |

**Published figure for our model:** Qwen3.5-2B about 340 tok/s for one stream and about 1,500 tok/s across eight on an RTX 4090. No measurement exists for 2B on sm_120/5090.

## 3. Where the time goes for small models (the key insight)

- A small model on a 5090 is **not** memory-bandwidth-bound but launch- and sync-bound. H100 reaches 27% of its theoretical floor at batch 1; L4 reaches 81%.
- vLLM on a 0.6B model: 25 ms/token eager (466 launches), 2.11 ms with CUDA Graphs, floor 1.26 ms.
- A megakernel for Qwen3-0.6B on a 5090 reaches about 1,033 tok/s against a ceiling of about 1,404. There the LM head is 18% of the step and the per-step token readback is the serialization point.
- Counter-evidence to keep in mind: one study rebuilt megakernels as separate kernels with Programmatic Dependent Launch and got equally good or better results (5.7% lower step latency in one case). So: megakernel versus PDL chain must be measured, not assumed.
- The weakness of megakernels is concurrency: batch and context are locked at compile time. Mirage lost about 44% utilization when a ninth sequence joined eight. Cohere pauses decode during prefill.

**Conclusion:** the single-stream megakernel has already been done. The open field is getting megakernel latency *and* vLLM concurrency in the same engine, plus attacking what megakernels leave behind (head, readback, weight layout).

## 4. Blackwell / 5090 – what drives the design

- 1,792 GB/s theoretical memory bandwidth, 1,674 GB/s measured. 170 SMs. L2 88–96 MB (sources disagree).
- Tensor cores: FP4, FP6, FP8 via `mma.sync … mxf8f6f4.block_scale` at warp level. Not `tcgen05`, no TMEM, 99 KB shared memory per SM. Kernels built for sm_100 do not load.
- NVFP4: 4-bit values in blocks of 16 with an FP8 scale per block.
- CUDA Graph replay: about 2.5 µs + 1 ns per node. Eager launch: 5–10 µs CPU per kernel.
- Windows: WDDM adds launch cost; WSL2 was historically up to 10× slower on small sequential kernels. No current µs figures exist – we have to measure that ourselves. An engine with few launches is less sensitive to this, which speaks for our direction.

## 5. Model choice: Qwen3.5-2B

- Supported by TensorFold on CUDA with the checkpoint `mlx-community/Qwen3.5-2B-MLX-4bit`. The same weight file in both engines gives a fair comparison and lets us require identical greedy tokens.
- Qwen3.5-0.8B and Qwen3-0.6B were not found in TensorFold's model list, so they cannot be compared there.
- Architecture: 24 layers, hidden 2048, FFN 6144, vocabulary 248,320, tied embeddings. Hybrid: three Gated DeltaNet layers followed by one attention layer, so only 6 of 24 layers have a KV cache. The other 18 have constant cost per token regardless of context length.
- We run only the text path in the MVP (the vision tower is skipped).
- **Theoretical ceiling (my calculation):** about 1.07 GB of 4-bit weights per step / 1,674 GB/s ≈ 0.64 ms ≈ 1,560 tok/s in one stream. TensorFold was at about 40% of the corresponding ceiling on a 4090.
- The LM head is 248,320 × 2048 ≈ 254 MB in 4-bit, i.e. about 24% of the entire weight stream per token.

## 6. Architecture proposal ("the graph engine")

**A. Own graph IR with shape-baked code generation.** The model is read into a graph. Fusion passes merge norm + projection + activation + residual into one kernel per layer. The code generator bakes in all shapes as constants (2048, 6144, number of heads, batch size) and compiles for sm_120 at model load, with a cache on disk. TensorFold has generic templates; we generate code for exactly this model on exactly this card.

**B. GPU-resident decode loop.** The sampled token goes directly into the next step's embedding on the GPU. The host never blocks the GPU, but reads tokens asynchronously from a ring buffer. Steps are queued ahead in chunks; surplus steps after EOS are discarded. This removes the serialization point that the megakernel measurement pointed out.

**C. Two execution variants measured against each other.** (1) CUDA Graph of fused layer kernels with PDL. (2) A persistent megakernel with scheduling inside the kernel. The same IR feeds both; the winner is decided by measurement per batch size.

**D. Two-stage head.** The first pass computes coarse logits in low precision or against cluster centroids; the second pass computes exactly only on the candidates, with a bound that guarantees the same argmax. The goal is to remove most of the 24% that the head costs.

**E. Weight stream in consumption order.** The weights are repacked offline into a single linear stream in exactly the order the kernels read them, striped per SM, so that every byte is read once, sequentially.

**F. "The step train" for parallel requests.** A continuous step clock where every step takes all active sequences as rows. New requests board at the next step (waiting time at most one step, about 1 ms). Prefill rows and decode rows share the same step so that prefill never pauses decode. Precompiled variants per batch bucket (1, 2, 4, 8, 16, 32, 64) with slot masking, so that joining does not require recompilation. Since the weights are read once per step regardless of the number of rows, total throughput should scale close to linearly until compute becomes the limit.

**G. Blackwell track (after the MVP).** Our own NVFP4 weights with true FP4 tensor cores, FP8 KV cache, the MTP head for self-drafting, multiple GPUs.

**H. Measurement infrastructure from day one.** GPU timestamps per step and a µs budget per sub-step. No optimization is approved without measurement before and after.

## 7. MVP plan

Goal: prove on your 5090 that we beat TensorFold on the same model and the same weight file.

| Phase | Content | Done when |
|---|---|---|
| 0. Baseline | Use the ready-made stock 1.4.2 build `inst142-orig` (no new build needed) on its own port. Download Qwen3.5-2B MLX 4-bit. Own HTTP measurement client with their definition: (tokens − 1) / (last − first delivery). Measure 1, 8, 32 streams and TTFT. Microbenchmarks: launch cost under WDDM and WSL2, graph replay, actual bandwidth | We have TensorFold's numbers and the real floor on your machine |
| 1. Reference | Load the MLX 4-bit checkpoint, reference implementation of the text path, golden token traces | Greedy tokens match the reference |
| 2. Engine v0 | Graph IR, loader, simple correct kernels, GPU argmax | Correct output from our own engine, speed unimportant |
| 3. Latency | Fused shape-baked layer kernels, GPU-resident loop, A/B between Graph+PDL and megakernel, two-stage head, weight stream | Single stream beats TensorFold |
| 4. Parallel | The step train, slots 1–64, mixed prefill and decode, OpenAI-compatible endpoint | 8 and 32 streams beat TensorFold |
| 5. Report | Same prompts, same client, median of five runs, all raw data saved | Reproducible comparison |

**Target values** are in section 8, set after the measured baseline.

**Known risks:** TensorFold's Windows build has no reproduced measurement receipts and lacks a receipt for 2B on sm_120 – the fallback plan is their Linux binary in WSL2. The Gated DeltaNet layers are more work than a pure transformer. Bit-exactness against TensorFold requires the same summation order; if that costs speed we report top-1 agreement instead.

**What remains before phase 0:** downloading Qwen3.5-2B (MLX 4-bit and the original for reference). MSVC and Zig are already present. The measurement requires that the other model server that normally occupies the GPU (port 1234) is shut down in the meantime, otherwise the engines share the GPU and the numbers become misleading.

## 8. Measured baseline (phase 0, first measurement 2026-12-11)

TensorFold 1.4.2 stock build (`inst142-orig`, sm_120), Qwen3.5-2B MLX 4-bit (pinned revision `93760be4`), greedy, 256 tokens per response, median of 5 rounds (3 for 32 streams), measured at the HTTP client with `bench/bench.py`. Raw data in `bench/results/`.

The numbers below are the re-measurement with a free GPU (the other model server shut down, 1.6 GB occupied by desktop apps, the files `*-free-gpu.json`). A first measurement with the other model server still in memory gave 1–4% lower values (the files `*-shared-gpu.json`).

| Streams | Prompt | Per stream (tok/s) | Total (tok/s) | TTFT (ms) |
|---:|---|---:|---:|---:|
| 1 | code | 712 | 712 | 17.0 |
| 1 | chat | 655 | 655 | 16.9 |
| 1, without drafting | code | 667 | 667 | 17.2 |
| 1, without drafting | chat | 666 | 666 | 16.9 |
| 8 | code | 498 | 3,585 | 75 |
| 8 | chat | 477 | 3,453 | 74 |
| 32 | code | 227 | 5,928 | 274 |
| 32 | chat | 221 | 5,797 | 275 |
| 64 | code | 118 | 6,060 | 542 |
| 64 | chat | 116 | 5,964 | 543 |

TensorFold thus saturates at about 6,000 tok/s total: from 32 to 64 streams the throughput increases 2% while TTFT doubles.

**The floor, calculated from the model file:** the text layers are 773 MB and embedding/head 286 MB, i.e. 1,059 MB of weight stream per decode step (the vision tower of 663 MB is not read). At the measured bandwidth of 1,674 GB/s that gives 0.633 ms per step, i.e. 1,580 tok/s.

**What the baseline says:**

- TensorFold's base step (without drafting) is at about 42% of the bandwidth floor. The rest is launch, sync and scheduling cost – that is our room in one stream.
- The head is 27% of the weight stream. The two-stage head moves the floor itself: with the head almost gone the floor becomes about 2,160 tok/s.
- At 32 streams each stream drops to 216 tok/s and TTFT rises to 280 ms. 5,676 tok/s corresponds to roughly 20 TFLOP/s, far below what the card's tensor cores can handle. Concurrency and TTFT under load are where the largest distance is.

**Targets per phase (measurable, against the same client and the same model file):**

| Phase | Target |
|---|---|
| 3a. Base step | Over 712 tok/s in one stream without drafting; then at least 1,180 tok/s (75% of the floor) |
| 3b. Move the floor | Two-stage head and self-drafting: at least 1,424 tok/s (2× TensorFold), then over 1,580 |
| 3c. TTFT | At most 8 ms for a short prompt in one stream (TensorFold: 17 ms) |
| 4a. 8 streams | Over 3,585 tok/s total and TTFT under 20 ms |
| 4b. 32 streams | Over 11,856 tok/s total (2× TensorFold) and TTFT under 30 ms |
| 4c. 64 streams | Over 12,120 tok/s total (2× TensorFold) and TTFT under 40 ms |
| All | Identical greedy tokens against the reference |

The targets are tightened as soon as one is reached; the final target is zero distance to the floor, and then to move the floor.

### Micro-measurement on the machine (Windows, free GPU, `bench/launch.cu`, raw data in `bench/results/launch-windows.txt`)

| Measurement | Result |
|---|---:|
| One kernel launch with sync afterwards | 10 µs |
| One kernel launch without sync (host cost) | 6.2 µs |
| 300 launches in a row + one sync (one step without graph) | 1,870 µs |
| CUDA Graph with 300 kernels, replay + sync | 238 µs (0.79 µs per kernel) |
| CUDA Graph with 24 kernels, replay + sync | 26 µs (1.07 µs per kernel) |
| 16 queued steps of 24 kernels without waiting in between | 20 µs per step |
| Memory read, contiguous within the warp | 1,685 GB/s |
| Memory read, each thread its own stream | 560 GB/s |

What this means for the design:

- Without graph, 300 launches alone would be 1.87 ms, more than TensorFold's entire step of 1.5 ms. So they run with graph, and then the launch part costs about 0.24 ms per step, roughly 16% of the step.
- With one fused kernel per layer (24 kernels) the launch part becomes 26 µs, and 20 µs when the steps are queued without the host waiting. That is 1–2% of a step. A megakernel can at most gain these 20 µs over the graph variant; the rest of the distance to the floor lies inside the kernels.
- The bandwidth floor is confirmed: 1,685 GB/s measured, i.e. 0.628 ms per step and 1,591 tok/s for 1,059 MB of weights.
- The read pattern decides: the wrong pattern gives a third of the bandwidth. The weight layout (item E in the architecture) is thereby the single largest lever in one stream.
- Budget for TensorFold's step of about 1,500 µs: about 630 µs is unavoidable weight reading, about 240 µs is launch cost, and the remaining about 630 µs is what their kernels lose against the floor.

## 9. Phase 1 done: reference and golden traces (2026-12-11)

- `ref/qwen35_ref.py`: reference implementation of the text path in numpy (dequantization of MLX 4-bit, Gated DeltaNet layers, attention layers with rotation and output gate, MLP, tied embedding/head). About 165 ms per token; it is the reference, not an engine.
- `ref/golden.json`: greedy continuations of 48 tokens for six raw prompts from TensorFold 1.4.2 (without drafting).
- `ref/comparison.json`: 5 of 6 prompts give exactly the same 48 tokens. The sixth ("The capital of France is") deviates at token 7, where the reference's two best logits differ by 0.066. That points to a different summation order in the matrix products, not to an error in the math, but it is not proven.
- The checkpoint contains no MTP weights. Self-drafting in phase 3b therefore requires the MTP layer from the original model or another drafting method.

**Open before phase 2:** decide whether the engine should follow TensorFold's summation order (bit-exact against them) or its own, faster order with the reference as the reference and a margin check at nearly equal logits.

## 10. Language choice and phase 2 done: engine v0 (2026-12-12)

**Language:** CUDA C++ (with embedded PTX where needed) for the kernels, C++ for the host side, Python for tools that run ahead of time (weight packer, code generator, comparisons).

**What v0 is:**

- `engine/pack.py` packs the checkpoint into a weight stream of 1,060 MB in consumption order. Projections that share input are merged into one matrix (qkv+z+a+b, q+k+v, gate+up), and the matrices are stored transposed so that a warp reads adjacent addresses.
- `engine/v0.cu` is a loader, eight kernels with baked-in shapes and a decode loop that lives on the GPU: argmax writes the next token directly to the embed kernel's input, the host queues all steps and reads tokens only after the last step.
- `engine/compare.py` runs the engine on the golden prompts.

**Correctness (the target for phase 2):** 5 of 6 prompts give exactly the same 48 tokens as TensorFold, including the one where the numpy reference deviated. That confirms that the reference's deviation came from it rounding the head weights to bf16; the engine computes the head on the codes like TensorFold. The sixth prompt (Swedish) follows TensorFold for 18 tokens and then chooses a different continuation; the reference makes the same choice as TensorFold there. The cause has not been investigated yet – probably a nearly even logit, but that must be proven with a margin measurement before phase 3 builds further.

**Speed (not the target for v0):** 94.5 tok/s, 10.6 ms per step, versus TensorFold's 667. The kernels are straightforward: one thread per output row with a chain of 2,048 dependent FMAs and nibble extractions, without tensor cores. It is the compute that limits, not the memory.

**Phase 3 begins with:**

1. Margin measurement on the deviating prompt and a broader set of golden traces (more prompts, longer responses).
2. Time profile per kernel in v0, so that every microsecond in the step has an owner.
3. The quantized matrix product on tensor cores (`mma.sync`), since it accounts for almost the entire step.

## 11. Phase 3a: engine v1 – 1,030 tok/s in one stream (2026-12-12)

Target 3a (part 1): beat TensorFold's best single stream (712 tok/s, with drafting) without drafting. **Achieved: 1,019–1,039 tok/s**, i.e. 1.45× TensorFold's best and 1.55× TensorFold without drafting (667). Target 3a (part 2), ≥ 1,180 tok/s, remains.

Code: `engine/v1.cu` (builds to `engine/v1.exe`). Check: `engine/compare.py`.

| Step | µs/step | tok/s | What changed |
|---|---|---|---|
| v0 | 10,600 | 94 | one thread per output row, unfused |
| Split K across threads + graph replay | 1,971 | 507 | the matrix product fills the whole GPU; position counter on the GPU |
| Norm/activation into the matrix product's prologue, parallel DeltaNet | 1,582 | 632 | 5 small kernels per layer disappeared |
| Contiguous DeltaNet (warp per state row), wider attention, argmax in the output head | 1,327 | 753 | beats TensorFold (712) |
| Prologue rewritten (16-byte reads, group sums in the main loop, norm without a serial warp) | 1,127 | 887 | without prefetcher |
| **Weight prefetcher ("conveyor")** | 1,000 | 1,000 | see below |
| Thread layout re-swept in the real engine | 965 | 1,035 | `bench/results/layout-sweep-v1.txt` |

### New measurement findings (all in `bench/results/`)

1. **The L2 cache is 4× faster than the graphics memory** (`l2-vs-dram.txt`): 1,560 GB/s from DRAM, 5,000–7,000 GB/s when the data is in L2 (up to about 96 MB), 26,000 GB/s under 16 MB. This moves the floor: DRAM must stream 1,059 MB per step (628 µs), but the *compute chain* does not have to wait for DRAM if the weights are already in L2.
2. **The weight prefetcher**: one persistent kernel per step on its own stream reads the weights in consumption order into L2, a few matrix products ahead of the compute, controlled by a counter on the GPU (atomics, bounded wait). DRAM then works even while the compute kernels are doing prologue work. Gain 13% (1,127 → 1,000 µs). Few threads (32 blocks) with 8 reads in flight each; more threads steal SM time from the compute and become *slower*. A lead of 2–4 matrices is best, 8 is worse.
3. **Fixed cost per kernel** (`fixed-cost.txt`, `prologue-breakdown.txt`): empty kernel in a graph 0.57 µs; the prologue (reading x into shared memory, group sums, norm) cost 2–4.6 µs per matrix product = a quarter of the step. After the rewrite about 1 µs.
4. **The streaming is at the floor**: the output head takes 188 µs against the DRAM floor of 183 µs with plain scalar FMA. Tensor cores are therefore not needed for batch 1 – the bottleneck is memory bandwidth and fixed costs, not compute power. (The tensor cores become relevant in phase 4, when several streams share the same weight read.)
5. **PDL** (`pdl.txt`): −0.39 µs per kernel in a microtest, but in the real engine neutral without the prefetcher and −5% with it. Turned off, the code remains behind `ENGINE_PDL=1`.
6. **fp64 is very expensive on the 5090**: norm in double precision cost 180 µs/step. Solved with error-free fp32 arithmetic (TwoSum + FMA remainders) that gives the same result as the reference's float64 norm; one sqrt and one division per block in fp64.

### Where the time goes now (≈ 965 µs/step)

Without the prefetcher, measured by removing one kernel class at a time: in-projection 225 µs (DRAM floor 132), gate+up 285 (218), down 184 (109), out-projection 109 (37), output head 188 (183), DeltaNet 79, attention 74. The remaining excess is thus about 3 µs of fixed cost per matrix product (96 of them), 4.4 µs per DeltaNet kernel (18 of them) and 12 µs per attention layer (6 of them).

### Correctness

Logits are bf16 values, so the best and second-best tokens are often one bf16 step apart or exactly equal. Any change of summation order in fp32 can flip such a position – that also applies to TensorFold, which deviates from the reference on 1 of 6 prompts. `compare.py` therefore classifies each deviation with the engine's own top-2 margin: "tie" (margin ≤ 0.25 = one bf16 step) is numerical noise, anything larger is a real deviation and fails the run.

Status: 251/288 tokens identical to the reference, **0 real deviations**, 1 exactly tied position (margin 0.0000, the softmax prompt token 11). With the slower layout `ENGINE_CFG=0,4,0,2 ENGINE_LEAD=0` it becomes 288/288. The Stockholm deviation from phase 2 was the same thing: an exact tie (margin 0.0000).

### Next steps toward 1,180 and 1,424 tok/s

1. **The output head (19% of the step, DRAM-bound)**: two-stage head with a provable error bound – coarse selection in a rotated basis where the activation's energy is concentrated, exact recomputation of the candidates.
2. **State in the prefetcher**: the DeltaNet state (1 MB per layer) and the KV cache fall out of L2 every step; put them in the prefetcher's list.
3. **Attention**: 12 µs per layer is almost purely fixed cost at short sequences; merge preparation and attention.
4. **Broader golden traces**: more prompts and longer responses, with the margin saved from the reference, so that the share of tied positions becomes a measured number.

## 12. Phase 3b: the output head investigated – three measurements (2026-12-12)

The output head reads 286 MB per step and takes 188 of 960 µs. Three ways of avoiding it were tried. Tools in `tools/`, raw data in `bench/results/`. Basis: 4,400 states from 22 prompts (14 for training, 8 others for test), collected with `ENGINE_DUMP`.

1. **Exact two-stage head with a provable error bound: does not work.** (`head-two-stage-analysis.txt`) In the PCA basis, 43% of the input's energy lies outside the 256 strongest directions and 19% outside the 1,024 strongest. The Cauchy–Schwarz bound for the remainder then becomes so wide that not a single one of the 248,320 rows can be pruned, regardless of 64–512 coarse dimensions and 1–16 bands. The same reason rules out cluster trees and interval bounds on the 4-bit codes.
2. **Hot vocabulary: the right token is almost always in a small part.** (`hot-vocab-analysis.txt`) With 65,536 rows (26%) chosen from the training prompts, the test prompts' correct token is inside in 99.7–99.8% of the steps; with 32,768 rows 96–97%. The basis is small, so the numbers are rough.
3. **Speculative head with full verification in the background: no gain.** (`hot-head-experiment.txt`) The hot head alone gives 836–842 µs/step (≈ 1,190 tok/s). But when the full output head verifies the same step in the background during the next step's layers it becomes 968–982 µs, i.e. equal to or worse than the starting point of 958, regardless of throttling (64–384 blocks). The work cannot be hidden: the verification's 286 MB pushes the prefetcher's weights out of L2 and shares DRAM with the layers.

**Conclusion:** exactly the same tokens as the reference requires that all 1,059 MB are read every step. The ceiling for an exact single stream on this card is the DRAM floor, 628 µs = 1,590 tok/s. We are at 960 µs (71% of the DRAM capacity). What remains up to the ceiling is fixed costs in the layers, not the output head.

**Revised targets for single stream:**
- 3a part 2 (≥ 1,180 tok/s exact): remains, but the path is fixed costs (merged attention, the DeltaNet kernel, fewer kernel boundaries), not the output head.
- 3b (≥ 1,424 tok/s exact): judged not reachable with exact output; requires 89% DRAM utilization with zero fixed costs.
- Possible option, off by default: hot head without verification (`ENGINE_HOT=<list>`), ≈ 1,190 tok/s, but 0.2–3% of the steps can give a different token. That is a quality trade-off for the owner to decide.

**Where the big multiples are now:** phase 4. With several streams the weights are read once per step for all streams, so 1,059 MB is shared across 8–64 tokens. TensorFold saturates at 6,000 tok/s; the DRAM floor in principle allows 1,590 steps/s × the number of streams until compute power takes over, and that is where the tensor cores come in.

## Sources

- TensorFold: https://github.com/ashhart/TensorFold · https://tensorfold.dev/ · https://huggingface.co/TensorFold · docs/WINDOWS.md, docs/recipes/cuda.md, docs/community-benchmarks.md in the repo
- https://www.contextstudios.ai/blog/tensorfold-the-engine-that-makes-local-llms-2-3-faster-without-a-single (third party)
- 5090 megakernel work: https://blog.alpindale.net/posts/5090_decode_optimization/ · https://emre570.bearblog.dev/megakernel-decode/ · https://cohere.com/blog/megakernels
- Papers: https://arxiv.org/html/2601.09527 · https://arxiv.org/html/2605.00519 · https://arxiv.org/abs/2605.30571 · https://arxiv.org/html/2512.22219v1 · https://arxiv.org/html/2609.12379v1 · https://arxiv.org/abs/2611.00495 · https://arxiv.org/html/2503.19779v2 · https://arxiv.org/html/2605.11581v1
- NVIDIA: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/ · https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements · https://developer.nvidia.com/blog/leveling-up-cuda-performance-on-wsl2-with-new-enhancements · https://developer.nvidia.com/blog/cuda-graphs/ · CUTLASS blackwell_functionality.md
- SM120 kernels: https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm · https://github.com/yatesdr/b12x
- Models: https://huggingface.co/Qwen/Qwen3.5-2B · https://huggingface.co/Qwen/Qwen3.5-0.8B · https://qwen.readthedocs.io/en/latest/getting_started/speed_benchmark.html
- Comparisons: https://computingforgeeks.com/tensorrt-llm-vs-vllm/ · https://nvidia.github.io/TensorRT-LLM/architecture/core-concepts.html

## 13. Phase 3a part 2: single stream, fixed costs

Status 2026-12-12: **1,162 tok/s** (860 µs/step, 256 tokens, short context), bit-identical output against the previous
version in every step. TensorFold on the same card: 667–712 tok/s.

| Action | µs/step | Comment |
|---|---|---|
| Starting point (§11) | 965–975 | |
| Attention in one kernel (prep + attention) | −6 | bit-identical; faster block reductions |
| fp64 removed from the norm (`inv_rms`, fp32 pair + Newton) | −16 | bit-identical; fp64 sqrt+div cost 0.6–2.2 µs per kernel |
| 4 rows per thread in the matrix product (in, gate+up) | −75 | bit-identical; 16-byte reads, x and group sums shared by 4 rows |
| SiLU at the end of the gate+up kernel (interleaved rows) | −28 | bit-identical; the activation once per element instead of per block |
| Nibbles in place in the mantissa + SiLU(z) in the DeltaNet kernel | −11 | bit-identical; no integer→float conversion |

Measurements that steer the rest (all in `bench/results/`):

- **The chain is compute-/fixed-cost-bound, not memory-bound.** With all layer weights in L2 (`ENGINE_ALIAS=1`)
  the layer chain took 824 µs, almost the same as with real weights and the conveyor. The conveyor is thus
  already doing its job; what remains lies in the kernels.
- `alu-ceiling.txt`: the card's ceiling for extract+convert+fma is 10.5·10¹² weights/s, fma alone 34·10¹².
  The integer→float conversion is the expensive instruction; the mantissa trick gives 13.2·10¹².
- `mvcore-*.txt`: the kernel's pure compute time is already at the ceiling (1.45 µs for 8224×2048). The rest of a kernel is
  launch (0.6 µs), copying x to shared memory + final stage (0.8 µs), input transform (0.8–1.7 µs) and
  memory latency (~1 µs).
- `mma4.txt`: the tensor cores' 4-bit mode (WMMA m8n8k32 u4×u4) exists on sm_120 and computes exactly, but gives only
  ~14·10¹² weights/s for a single stream. Interesting for phase 4 (several streams fill the columns).
- `sm-share.txt` + carveout: kernels with different L1/shared-memory splits cannot share an SM. All kernels now get
  the same carveout (50). More than 32 prefetcher blocks is slower anyway.
- Tried without gain: group sums in the prologue (+125 µs), weights requested before the input stage, norm without a serial
  section (+5 µs), evenly spread prefetching (170×32).

Correctness: the reference corrected (the output head multiplies with unrounded weights; logits are not rounded).
The small traces: 288/288 against the reference. The wide traces (30 prompts × 128 tokens, `ref/comparison-wide.json`):
0 REAL, 7 "tie", 1 "unstable" (the margin swings 0.07–0.66 with summation order; TensorFold and the engine
choose the same token there, the reference a different one). `engine/compare.py` reruns deviations with other layouts.

Remaining for single stream: attention at long context (≈0.2 µs per context token and step, only 8 SMs are used),
the DeltaNet kernel (3.6 µs × 18), the output head (≈140–190 µs, DRAM-bound).

## 14. Phase 3a part 3: single stream fully optimized – 1,279 tok/s (2026-12-12)

Final status: **782 µs/step = 1,279 tok/s** at short context (median over the comparison traces 1,279 tok/s),
798 µs at 1,000 tokens of context and 820 µs at 4,000. TensorFold on the same card: 667–712 tok/s (**1.8×**).

| Action since §13 | µs/step | Comment |
|---|---|---|
| Starting point (§13) | 858–860 | 972 at 1,000 tokens of context, 1,404 at 4,000 |
| Attention parallel across the context | −20 (short), −120 (1,000), −530 (4,000) | cache as bf16 bits, the context in chunks of 128 positions, one block per (head, chunk); `k_attn_c` merges the chunks. Bit-identical up to 128 tokens of context, after that within normal rounding variation |
| The input stage from registers (x, r, norm weights) | ±0 in the full step, −41 in the warm chain | bit-identical; showed that memory delivery was the bottleneck |
| The conveyor touches one word per 32-byte sector | −26 | L2 fetches whole sectors; half the number of reads, same DRAM rate |
| The conveyor re-swept (40 blocks × 224 threads, 4 reads in flight) | −18 | sharp optimum: 32 blocks 814, 40 blocks 794, 48 blocks 831 |
| The DeltaNet kernel: all reads first, one barrier instead of three | −7 | bit-identical; the convolution history is stored [column][4 slots] so that no read address depends on the position (`gdn-breakdown.txt`) |
| gate+up with 128 blocks × 384 threads (24 row quartets × 16 slices) | −9 | at most one block per SM; different summation order, hence the comparison was rerun (`layout-sweep-v3.txt`) |

Measurements that determine that this is the ceiling for this architecture (all in `bench/results/`):

- **Two floors.** DRAM delivers at most 1.52–1.69 TB/s; 1,059 MB of weights per step gives 630–680 µs. The warm chain
  (all layer weights in L2, no output head) takes 624 µs, and the output head alone 191 µs cold. The sum
  624 + 191 = 815 µs is already *higher* than the measured step: the conveyor delivers the layers at close to
  L2 rate and 24 MB of the output head in advance.
- `hot-chain-ablation.txt`: warm chain per kernel – in 5.7 µs, DeltaNet 3.3, attention 8.4, out 2.9, gate+up 9.0,
  down 5.1. An empty kernel costs 0.6 µs and one read round against L2 about 0.9 µs; those are the two fixed costs
  that every kernel pays.
- `l2-size.txt`: L2 holds about 100 MB (repeated reading runs at 5 TB/s up to 96 MB, at 1.5 TB/s from 112 MB).
- `touch-stride.txt`: one 4-byte word per 32 bytes pulls everything in from DRAM as fast as reading every byte.
- `conveyor-sweep-v3.txt`: the conveyor is now throttled by a byte budget (48 MB ahead of the compute) instead of a number of
  kernels; same speed but understandable control. `ENGINE_PF_STATS=1` shows that the only pieces the conveyor arrives too
  late for are the step's first layer (it starts at the same time as the conveyor).
- Tried without gain, all measured: larger prefetching of the output head (48/72/96 MB: 800/827/844 µs –
  pushes layer weights out of L2), the prefetcher on its own SMs (best 796), more or fewer blocks (see above), a pause
  between reads (0–2,000 ns: no difference), the first layer fetched at the end of the previous step
  (822–837 versus 821: the output head already saturates DRAM then), weights requested earlier in the kernels (all shapes
  slower, `early-weights.txt`), PDL with the conveyor (912 versus 836), attention with 32-position chunks
  (equal), attention in three kernels (33 µs slower), layouts with exactly one block per SM but an odd
  block size (13, 14, 19, 20 rows × 32 slices: 12–95 µs slower).

Correctness on the final build: the small traces 288/288 against the reference, 246/288 against TensorFold, 0 "tie", 0 "unstable",
**0 REAL**. The wide traces (30 prompts × 128 tokens): 3082/3642 against the reference, 2587/3642 against TensorFold,
6 "tie", 1 "unstable", **0 REAL**, median 1282.8 tok/s.

What would be required to get further in a single stream: fewer bytes per step (a different weight format – changes
the model, not the engine) or fewer kernels per step (150 kernels × ~0.6 µs launch is 86 µs of the 624). Neither of
them fits as an adjustment of the current engine. The next phase is parallel streams (phase 4), where the same weight read
is shared by many streams and each stream thereby becomes almost free in memory bandwidth.

## 15. Phase 4 started: parallel streams – the foundation measured (2026-12-12)

From now on the engine is called **Slipstream**. Comparison report against TensorFold: `report/slipstream-vs-tensorfold.png`.

Finding during the report: **time to first token is worse than TensorFold's** for normal prompts (21.7 ms for 32
prompt tokens, 42.9 ms for 64; TensorFold 17 ms), because the prompt is ingested one token per step. That is solved in
phase 4 with the same kernels: prompt tokens are just more columns in the shared matrix product.

Baseline measurements (`bench/batchcore.cu`, `bench/matmat.cu`, results in `bench/results/batchcore.txt`, `matmat.txt`):

- **The tensor cores compute the quantized weights correctly without conversion.** The bf16 word `0x4180 | n << 3` is
  exactly 16 + n, so the A fragment is built directly from the packed nibbles with shift and mask. One tile gives
  16·Σx + Σn·x, and the group sum Σx (which is needed for the bias anyway) removes the first term. Error against float64:
  1–2·10⁻⁶ at values around 10, the same level as an ordinary fp32 loop.
- Raw rate with warm weights: 51·10¹² stream-weights/s with tensor cores (16 streams per block), versus 28·10¹² with
  the engine's FMA arithmetic. The target of 12,120 tok/s at 64 streams requires 25.7·10¹².
- A warp that goes through all of K in one chain takes 23 µs regardless of matrix size; K must be split into slices across
  warps here too. With slices: the matrix products in a full step take 1.5 ms for 16 streams, 2.2 ms for 32
  and 3.5 ms for 64, i.e. ceilings of 10,600, 14,600 and 18,200 tok/s (TensorFold: 5,928 at 32, 6,060 at 64).
  The output head is DRAM-bound (242 µs for 16 streams) and is to be read once for all streams.
- Shared memory holds x for at most 16 streams (64 KB; 128 KB is refused), so x is read directly from global memory.

Plan for engine v2 (`engine/v2.cu`), step by step with measurement after each:

1. Correctness first: per stream the same kernels as v1 for DeltaNet, attention and embedding; new shared
   kernels for the input stage (residual + norm → bf16 bits + group sums) and the shared matrix product.
   Target: the same tokens per stream as v1.
2. Give the DeltaNet, attention and argmax kernels a stream dimension in the grid (one launch per layer, not per stream).
3. Tune the matrix product (layout per shape, prefetching, reads ahead) and the output head.
4. Prompt ingestion as columns (TTFT), slot management for streams and an OpenAI-compatible HTTP endpoint.
5. Measure against TensorFold at 8/32/64 with the same client (`bench/bench.py`).

### 15.1 Engine v2 runs: correct tokens in all streams (2026-12-12)

`engine/v2.cu` (builds on v1's kernels via `#include "v1.cu"`): all streams take their step at the same time and share
one read of the weights. The input stages (residual + norm, activation, DeltaNet norm) are one block per stream and
leave x as bf16 bits + group sums; all matrix products go in `k_mm` on the tensor cores; embedding,
DeltaNet and attention are v1's kernels with a stream dimension in the grid (v1 unchanged: same margins, 784 µs).

Correctness: the same prompt in all streams gives exactly v1's 48 tokens in all 16 streams. Different prompts per stream
(32 streams, 64 tokens): 6 of 7 checked streams identical to v1 all the way, the seventh differs at
token 28 where v1's margin is 0.0043 (within rounding; the summation order in the tensor core is a different one).
Remaining: a full run through `compare.py` against the reference (requirement: 0 REAL).

Speed in-process (100 tokens, graph per step, no prefetch conveyor):

| Streams | µs/step | tok/s per stream | tok/s total | TensorFold (HTTP) | My target |
|---|---|---|---|---|---|
| 16 | 2,263 | 442 | 7,070 | 3,585 at 8 | – |
| 32 | 3,384 | 296 | 9,456 | 5,928 | 11,856 |
| 64 | 6,216 | 161 | 10,296 | 6,060 | 12,120 |

So already 1.6–1.7 times TensorFold at 32 and 64, but below my own targets (2 times). The comparison is
not yet like for like: TensorFold is measured via HTTP, Slipstream in-process, and v2 still ingests
the prompt one token per step (TTFT 15 ms for 5 tokens).

Where the time goes (ablation in graph mode, µs per step):

| Part | 16 | 32 | 64 |
|---|---|---|---|
| Matrix products in the layers | 1,150 | 1,645 | 3,040 |
| DeltaNet | 500 | 917 | 1,770 |
| The output head + argmax | 240 | 390 | 746 |
| Input stages | 170 | 145 | 97 |
| Attention | 50 | 57 | 77 |

Findings that steer the rest of the phase:

- **DeltaNet is DRAM-bound on its own state.** Each stream has 1 MB of state per layer that is read and
  written every step: 2.4 GB per step at 64 streams. Action: defer the write (the state changes with
  rank 1 per step, so S = G·S0 + Σ δ_j k_jᵀ can be kept as a base + a few vectors and written every eighth step).
  Calculated: −37% of the DeltaNet time. At the start of a sequence S is moreover exactly low-rank and does not need to be
  read at all.
- **The tensor cores' ceiling is 128·10¹² multiplications/s** (`bench/mmaraw.cu`), independent of the number of accumulators.
  `k_mm` reaches 35–45·10¹². Without weight reads and with x in L1 the same kernel reaches 85·10¹² – it is the memory traffic into
  the SMs that costs, not the arithmetic.
- **The temperature of the weights does not matter in v2**: with all layers pointed at the same weights (warm in L2) the step is
  just as long (6,219 versus 6,216 µs at 64). A prefetch conveyor as in v1 therefore gives nothing here.
- **The bench with warm weights lies about kernel shapes.** The shape with x in registers (`k_mm3`) is 20–30% faster in
  `bench/matmat.cu` but 30–100% slower in the engine (`bench/results/v2-hot-vs-cold.txt`). Kernel shapes are from now on
  chosen only on measurement in the engine.
- Tried without gain: sharing weight fragments across 32/64 streams per warp, x in shared memory per block, shorter
  K chains per warp (16 and 32 slices), group results via shared memory (1.7 times slower).

Next steps in phase 4, in order: (1) deferred state write in DeltaNet, (2) argmax in the output head's kernel
(logits are today written to DRAM, 64 MB at 64 streams), (3) continued work on the matrix product, measured in the engine,
(4) a path for 8 streams (today multiples of 16), (5) prompt as columns (TTFT), (6) `compare.py` per stream,
(7) HTTP endpoint and measurement with the same client as TensorFold.

### 15.2 DeltaNet for many streams (2026-12-12)

Two changes in v2's DeltaNet kernel, measured separately and together (µs per step, 100 tokens):

| Streams | k_gdn4 | 4 rows per warp (k_gdn6) | + deferred write (k_gdn7) | tok/s total |
|---|---|---|---|---|
| 16 | 2,283 | 2,188 | 2,186 (2,150 with 2 rows) | 7,319 |
| 32 | 3,387 | 3,195 | 3,132 | 10,217 |
| 64 | 6,188 | 5,858 | 5,627 | 11,373 |

- The deferred write alone gave **nothing** (`bench/results/gdn-deferred-write.txt`): the kernel was not bound by
  traffic but by the fact that an SM only holds one block of 512 threads that waits one memory round trip for 16 rows.
- Several rows per warp (all reads in flight at the same time) is bit-identical to k_gdn4 and gave −5%.
  8 rows per warp does not launch (too many registers).
- Only after that does the deferred write give something (−4% at 64). Tokens identical to the direct kernel
  in 300 of 300 steps; the arithmetic is the same except for rounding.

Status against the targets: 10,217 at 32 (target 11,856), 11,373 at 64 (target 12,120). The matrix products in the layers are now the
completely dominant item (about 3.0 of 5.6 ms at 64) and the next piece of work.

## 16. Choice of path before we build further: bytes, kernels, weight format and TTFT (2026-12-12)

The question: does the next step require fewer bytes per step (a different weight format) or fewer kernels per step, i.e. a different
architecture? Four measurements, all in the engine or on the real weights.

**1. Fewer bytes with the same model: closed path.** (`tools/weight_entropy.py`, `bench/results/weight-entropy.txt`)
The codes have 3.69 bits of entropy out of 4. Ideal lossless recoding saves at most 7% (1,058 → 984 MB) and would
require entropy decoding in the hot path. Distribution per step: gate+up 32%, the output head 27%, in 16%, down 16%,
other 9%; the scale and bias tables are 11% of everything. Fewer bytes for real requires a different model (3-bit
quantization) – then we are no longer comparing the same model as TensorFold. That is a decision for you, not an optimization.

**2. Fewer kernels: small gain for a single stream, moderate for few streams.** (`bench/results/kernel-count-cost.txt`)
Single stream: the layers with warm weights take 600 µs for 773 MB, i.e. 1.3–1.5 TB/s even from L2. Everything that has to go into
an SM goes at roughly the same rate as DRAM. The step (781 µs) is thereby 15% above the floor for its bytes (660 µs);
that is all a megakernel without launch gaps can recover. In v2 the 97 small input stages cost 260 µs per step
(12% at 16 streams, 5% at 64) – worth merging with the neighboring kernels, but not a new architecture.

**3. A different weight format with the same bits: yes, that is a real lever.** Tile format in v2: the codes for a
(16 rows × 64 columns) group are stored as 576 contiguous bytes in exactly the order the tensor core's fragments want
them, so a warp reads a group with one 16-byte read per thread instead of 16 reads of 4 bytes in 16
places. Bit-identical margins, all layouts faster:

| Streams | Engine format µs/step | Tile format µs/step | tok/s total | TensorFold | Target |
|---|---|---|---|---|---|
| 16 | 2,168 | 2,022 | 7,913 | 3,585 (at 8) | – |
| 32 | 3,120 | 2,780 | 11,510 | 5,928 | 11,856 |
| 64 | 5,631 | 4,956 | 12,914 | 6,060 | 12,120 |

The target at 64 is reached in-process, at 32 we are at 97%. Cost: 1 GB of extra VRAM and a few seconds of repacking
at load (to be moved to the prepackaged format on disk).

**4. TTFT: the prompt as columns.** Prototype in v2 (`V2_PREFILL=1`): all matrix products in a layer are run once
for the whole prompt; only the DeltaNet state and attention go position by position.

| Prompt tokens | v1 (one token per step) | Prototype | TensorFold |
|---|---|---|---|
| 5 | 3.5 ms | 2.0 ms | |
| 16 | 10.4 ms | 2.7 ms | |
| 32 | 21.2 ms | 4.1 ms | 17 ms (via HTTP) |
| 64 | 41.8 ms | 7.6 ms | |
| 128 | 83.8 ms | 15.3 ms | |

Continued decoding from the ingested state gives v1's 48 tokens exactly in four of five cases; the case with 64 tokens
differs at a margin of 0.0036 (within rounding, to be run through `compare.py`). Remaining before it is a product:
the graph is today recorded per prompt length (needs kernels that skip empty columns, or a graph cache), and
the sequential parts are 30 kernel launches per prompt token – a DeltaNet kernel that walks through the positions with
the state in registers should remove most of them.

**Conclusion – the way forward.**

- Single stream is close to its floor (15% left) as long as the model is the same. We put no more work there now.
- Parallel streams and TTFT are where the architecture decides, and the right architecture is the one we just measured: shared
  matrix product on the tensor cores + weight format laid out in fragment order + the prompt as columns. The floor at 64
  streams according to the same memory model is 1.5–2 ms per step; we are at 5.0. So there is 2–3 times left, and it
  sits in the matrix product (the weights are today pulled four times at 64 streams, once per 16 streams).
- Order: (1) the tile format on disk and as the only format in v2, (2) share the weight read across 32/64 streams per
  warp in the tile format, (3) merge the input stages with the neighboring kernels, (4) prompt ingestion finished (sequential
  DeltaNet kernel, any length), (5) 8-stream mode, `compare.py` per stream, HTTP endpoint and measurement with the same client.

## 17. No ceiling: what limits v2 after the format change (2026-12-12)

Rule from now on: a reached sub-target is a measurement point, not a stop. Every section states the distance to the floor.

**More streams per warp (the weight read once per 32/64 streams): worse.** `k_mmtn<NO>` (8·NO streams per
warp) gives identical margins for NO = 1, 2, but NO = 4 is 10–20% slower and NO = 8 up to 90%
slower (`bench/results/v2-octets-sweep.txt`). NO = 1 is used for 8 streams.

**Why: the kernel is not memory-bound and not tensor-core-bound.** Ablation in the engine
(`bench/results/v2-product-ablation.txt`): without weight reads −15%, without tensor products −17%, without both
60% of the time remains. What remains is ordinary instructions: conversion of codes to bf16 fragments, x reads
and epilogue. Block order per stream group and x always in L1 gave nothing.

**Action: fewer instructions per tile.** (1) Code byte → two bf16 with one multiplication and one mask
(`(b * 0x8008) & 0x00780078`) instead of two shifts and two masks. (2) x is stored in fragment order, so a thread's
two B registers for a tile are one 8-byte read instead of two 4-byte reads. The margins are bit-identical
to the previous build. The engine format's kernels (`k_mm`, `k_mm3`) have been removed from v2; the tile format is the only format.

| Streams | Before (µs/step) | After | tok/s total | TensorFold |
|---|---|---|---|---|
| 8 (new mode) | – | 1,616 | 4,950 | 3,585 |
| 16 | 2,022 | 1,802 | 8,878 | – |
| 32 | 2,780 | 2,521 | 12,691 | 5,928 |
| 64 | 4,956 | 3,948 | 16,211 | 6,060 |

Check: different prompt per stream, 96 tokens – 8 of 8 streams (the 8 mode) and 10 of 10 checked streams
(the 64 mode) identical to v1.

**Where the time sits now** (`bench/results/v2-ablation-after.txt`, µs per step):

| Part | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| Layer products | 826 | 837 | 1,166 | 1,758 |
| DeltaNet | 254 | 383 | 674 | 1,197 |
| Output head | 167 | 190 | 261 | 424 |
| Input stages (97 small kernels) | 204 | 207 | 197 | 155 |
| Attention | 29 | 48 | 80 | 101 |

**Next levers, in order of size:**
1. DeltaNet at many streams: the state is 18.9 MB per stream and step (1.2 GB at 64) and is read every step.
   It is now 30% of the step at 64. Try state in half precision (halves the traffic; must pass the token check)
   and reading directly in the order the kernel uses.
2. The layer products: still instruction-bound. Prepackage the codes as finished bf16 fragments for the small
   matrices (double the bytes but zero conversion) and measure; move the epilogue's scale/bias to a shared table.
3. The input stages: 200 µs of fixed cost = 13% at 8 streams. The norm requires the whole vector, so it cannot go into
   the product kernel's epilogue as is; the solution is that the product kernel writes bf16 + group sums directly where no norm
   is needed, and that the norm stages are merged with the DeltaNet/attention kernel that touches the whole vector anyway.
4. Single stream: the tile format and the cheaper conversion have not yet been tried in v1's kernels.

## 18. Continued plan: optimization in the phases we are in now (2026-12-12)

Principle: no ceiling. Every track has a measured floor, and the track is not done until we are at the floor or have
moved it. Every step is measured in the engine, tokens are checked against v1/the reference, and the result is written in here.

### Starting point

| | Now | Floor according to measurement | TensorFold |
|---|---|---|---|
| 2B, single stream | 781 µs/step (1,279 tok/s) | about 660 µs with today's bytes | 712 tok/s |
| 2B, 8 streams | 4,950 tok/s | – | 3,585 |
| 2B, 32 streams | 12,691 tok/s | – | 5,928 |
| 2B, 64 streams | 16,211 tok/s (3.95 ms/step) | 1.5–2 ms/step | 6,060 |
| 2B, TTFT 32 prompt tokens | 4.1 ms (prototype) | not determined | 17 ms |
| 9B | does not run yet | estimated about 300 tok/s single stream | 131 / 167 tok/s (FITQ, without MTP) |

### Track A – more models (in progress)
Goal: the same source code builds for 2B and 9B, with the dimensions as compile-time constants.
1. Reference and packing model-independent – done; 9B packed (4.5 GB) from the local MLX 4-bit file.
2. v1 for 9B, verified against the numpy reference – in progress.
3. v2 for 9B (shared matrix product, DeltaNet with 16 key/32 value heads).
4. Measurement: 9B in Slipstream against TensorFold with the same file and the same client. The other model server that normally occupies the GPU must be shut down during measurement.
5. The FITQ file (5 bits) as a third comparison is decided by the format investigation in track E.

### Track B – parallel streams (phase 4)
Goal: from 3.95 ms toward 2 ms per step at 64 streams. Order by size of the gain:
1. DeltaNet (30% at 64): the state is read in its entirety every step. Try half precision on the stored state
   (halves the traffic), reading in the kernel's order, and fewer blocks per head. Requirement: tokens identical in spot checks.
2. Layer products (45%): instruction-bound. Try finished bf16 fragments on disk for small matrices, a shared
   scale/bias table in the epilogue, and measure per matrix shape in the engine.
3. The output head (11%): argmax into the product kernel so that logits are never written to memory.
4. The input stages (13% at 8 streams): 97 small kernels are merged with the neighboring kernels.
5. Modes for 1–7 streams in v2, so that a single stream can go the same path and be compared with v1.

### Track C – single stream
Goal: from 781 toward 660 µs, then move the floor.
1. The tile format and the cheaper conversion into v1's kernels.
2. Megakernel for a whole layer (no launch gaps between kernels).
3. The floor is moved only with fewer bytes: see track E.

### Track D – time to first token
Goal: the prototype's 4.1 ms for 32 tokens down toward the cost of a single matrix product per layer.
1. DeltaNet kernel that walks through the positions itself (today 30 kernel launches per prompt token).
2. One graph for all prompt lengths (the kernels skip empty columns).
3. The case with 64 prompt tokens through `compare.py`.
4. Measurement via HTTP against TensorFold with the same client.

### Track E – own weight format (investigated in a separate session)
The question: does an own format according to the FITQ principle, built only for our engine, pay off? The investigation measures size,
quality against the original weights for 9B and decoding cost, and writes `VIKTFORMAT-UTREDNING.md`. The outcome steers
track C item 3 and track A item 5.

### Track F – the product end (phase 5)
1. OpenAI-compatible HTTP server with streaming responses and scheduling of incoming streams.
2. The same measurement client for Slipstream and TensorFold, so that the numbers are directly comparable.
3. Sampling beyond greedy decoding (temperature, top-p) in the kernel.

### Order
A2–A4 first (9B gives a second measurement point for everything else), in parallel with E. Then B1–B3, D1–D2, C1. F begins when B
and D have stable kernels, since the server otherwise has to be rewritten.

## 19. Qwen3.5-9B in Slipstream (2026-12-12)

The same source now builds for 2B and 9B. The dimensions are compile-time constants (`M_H`, `M_LAYERS`, `M_INTER`,
`M_KH`, `M_VH`, `M_QH`, `M_KVH`, `M_UNTIED_HEAD`; default = 2B). `engine/pack.py` writes the flags to `dims.txt`.

Differences from 2B besides the size: (1) DeltaNet has 16 key heads but 32 value heads – the q and k of every key
head serve two consecutive value heads; (2) the output head is a matrix of its own (`lm_head`), not the embedding;
(3) the MLP input (12,288 values) does not fit in static shared memory and is taken as dynamic.

Correctness (reference = the numpy implementation, `ref/comparison-9b.json`, 6 prompts × 48 tokens):

| Engine | Result |
|---|---|
| v1, 9B | 288 of 288; `compare.py`: 0 tie, 0 unstable, 0 REAL |
| v2, 9B, 8 and 16 streams | 273 of 288 in all streams; the only divergence is where the reference margin is 0.014 (`engine/compare_v2.py`) |
| v1, 2B | bit-identical margins against the build before the change; `compare.py` 288 of 288 |
| v2, 2B | bit-identical margins at 16 and 64 streams |

Speed: v1 on 9B gives 3,152–3,188 µs/step = 314–317 tok/s for a single stream (two measurements, one of them on a
shared GPU). v2 on 9B has not been measured on an idle GPU yet. TensorFold on the same MLX file has not been
measured yet; its numbers for 9B in FITQ (another weight format, without MTP) are 131 tok/s in the stock build and
167 tok/s with local changes.

Known untuned parts for 9B: the weight prefetch works on whole matrices (one gate+up matrix is 56 MB), DeltaNet
computes the same q/k twice per key head, the v2 layouts are those of 2B, and the output head is 13 % of the weight
traffic.

## 20. 9B against TensorFold on the same file, and the weight-format study (2026-12-12)

**Measurement.** Qwen3.5-9B, MLX 4-bit, the same file in both engines, idle GPU. Slipstream in-process (100 tokens,
best of 3), TensorFold 1.4.2 stock build over HTTP (256 tokens, median of 3, two prompt types).
Raw data: `bench/results/slipstream-2b-9b.txt`, `bench/results/tf142-stock-qwen9b-*.json`.

| Streams | Slipstream | TensorFold | Ratio |
|---|---|---|---|
| 1 | 319 tok/s (3,132 µs/step) | 251–260 tok/s | 1.2 |
| 8 | 1,595 tok/s | 1,348–1,401 tok/s | 1.2 |
| 32 | 4,027 tok/s | 2,465–2,493 tok/s | 1.6 |
| 64 | 5,011 tok/s | 2,464–2,470 tok/s (4096 window; 8192 does not fit) | 2.0 |

TensorFold's time to first token for 9B: 40 ms at one stream, 179 ms at 8, 659 ms at 32, 1,296 ms at 64.
2B re-measured at the same time: 1,289 tok/s single stream; 4,880 / 8,712 / 12,759 / 16,007 tok/s at 8 / 16 / 32 / 64.

Reading: the lead on 9B is smaller than on 2B (1.2 against 1.8 for a single stream). 9B is closer to pure memory
bandwidth (4.5 GB of weights per step; 3,132 µs corresponds to 1.4 TB/s), and v2 for 9B is only scaled, not tuned:
8 streams cost 5.0 ms against 3.1 ms for one, so the fixed cost in v2 is 60 % higher than the whole v1 step.

**Prompt ingestion** has been checked on eight random prompts of 48–200 tokens: 8 of 8 give exactly v1's 48 tokens.

**The weight-format study** (run as a separate investigation; tools in `tools/fmt_*`, `bench/fmtdecode.cu`, raw data
in `bench/results/fmt-*.txt`). Its conclusions, with its own caveats:
- Weight error against the float original of 9B: today's MLX 4-bit (4.5 bits/weight) 0.88 %; FITQ code t4 (4.0 bits)
  0.51 %; t3p5 (3.5) 1.02 %; t3 (3.0) 2.04 %; t2 (2.0) 7.77 %. The same error per code on 2B.
- FITQ's codes are the cheapest to decode of the variants tried in the benchmark (1.2 instructions per weight
  against 5.0 today). Recommendation: do not invent a code of our own; what should be ours is the container and the
  tile order, at about 3.5 bits on average, encoded from the float original. The output head and the embedding
  tolerate 6–7 times more error and can run at 3 bits.
- Forecasts from the benchmark (not engine measurements): single stream 2B about 1,400 tok/s at 4.0 bits, 1,640 at
  3.5, 1,930 at 3.0. At 64 streams a kernel where the warp owns 128 rows with integer tensor cores gives about
  21,100 tok/s on today's weights (against 16,000), and about 23,800 with 3 bits.
- Not settled: the effect on the logits of re-encoding from the original is derived, not measured; FITQ's
  calibrating encoder at 3.0–3.5 bits has not been tried; the float original of 2B is not available locally, but
  for 9B everything is.

Assessment: benchmark forecasts have pointed the wrong way about kernel forms in the engine before (§15.1), so the
128-row form has to be measured in the engine before it counts as a gain. The quality numbers, however, are
measured on real weights and make the path clear: 9B is the right model to build the format on, since the original,
MLX 4-bit and FITQ all exist for it.

**Updated order:** (1) the 128-row kernel in v2 on today's weights, measured in the engine on 2B and 9B; (2) the
fixed cost of v2 on 9B (input stages, DeltaNet with q/k shared per key head, layouts); (3) our own format at 3.5–4
bits on 9B, encoded from the original, with a token check against the reference; (4) the DeltaNet state and TTFT
as in §18.

## 21. The 128-row form in the engine: worse (2026-12-12)

The benchmark of the weight-format study predicted a matrix product about 21 % faster at 64 streams if a warp owns
128 rows and loads x once for all eight row sets. Built in v2 as `k_mmtall` (switch `V2_TALL`), bit-identical to
`k_mmt` with the same number of slices on 2B and 9B. Measured in the engine (`bench/results/v2-tall-form.txt`, 2B,
µs/step):

| | 16 streams | 64 streams |
|---|---|---|
| Default (`k_mmt`) | 1,829 | 4,006 |
| 128 rows everywhere, 16 streams per warp, 8 / 11 slices | 5,095 / 4,448 | 8,674 / 7,730 |
| 128 rows everywhere, 8 streams per warp, 8 / 16 / 23 slices | 3,448 / 3,047 / 3,266 | 5,546 / 6,256 / 6,846 |
| 128 rows for the output head only | 1,878 | 4,177 |

Cause: the benchmark measured a matrix of 262,144 rows. The engine's matrices have 2,048–12,352 rows, so with 128
rows per warp there are too few warps for 170 SMs, and the partial sums through shared memory (256 bytes per
thread) limit the slices per block to 11. Even for the output head (248,320 rows) the form is 3–4 % slower.
Conclusion: the 21,100 tok/s forecast does not hold; kernel forms are chosen only by measurement in the engine (the
same lesson as §15.1). The code stays behind the switch because a format with 128-row decode tiles (FITQ style)
needs the same frame.

Fixed at the same time: `V2_LAYOUT` was ignored at 64 streams since the default layout for 64 was introduced.

## 22. DeltaNet state in half precision; v2 on 9B is memory-bound (2026-12-12)

**Ablation of v2 on 9B** (`bench/results/v2-9b-ablation.txt`): the layer products take 3.4 ms of 5.0 at 8 streams
and 7.5 of 12.7 at 64; DeltaNet 0.6 and 3.1 ms. 3.4 ms for 4.5 GB of weights is 1.3 TB/s, the rate of memory: on
9B the bytes decide from 8 streams on. Sharing the weight read across 32/64 streams per warp is still slower
(`bench/results/v2-9b-octets-layouts.txt`), exactly as on 2B.

**Half precision.** The DeltaNet state (1 MB per stream and layer in fp32, read in full every step) is now stored
as fp16 in `k_gdn7`; the rows are rounded when they are written back every eighth step. Not bit-identical, so
checked: 9B 288 of 288 against the reference; 2B the same class of divergences as fp32 against the wide set (2,725
against 2,707 of 3,642 tokens in the common prefix); long runs with 16 different prompts: 2B 16 of 16 streams
identical to fp32 over 600 tokens, 9B 14 of 16 over 400 tokens (divergences at margins 0.004 and 0.108).
`V2_GDN_HALF=0` selects fp32.

| Streams | 2B before | 2B now | 9B before | 9B now | TensorFold 9B |
|---|---|---|---|---|---|
| 8 | 4,880 | 5,021 | 1,595 | 1,728 | 1,348–1,401 |
| 16 | 8,712 | 9,058 | 2,742 | 2,908 | – |
| 32 | 12,759 | 13,377 | 4,027 | 4,380 | 2,465–2,493 |
| 64 | 16,007 | 17,103 | 5,011 | 5,313 | 2,464–2,470 |

(tok/s in total; the 9B numbers also include default layouts of their own for 9B.)

## 23. Own weight format in the engine: the speed holds (random weights, 2026-12-12)

The 128-row form failed (§21), but the FITQ code does not need it. A tile is 256 weights that one thread decodes
from its own bit stream; which 256 weights is up to the container. In `k_mmq` (v2) a warp owns 16 rows x a slice of
K as before, and a thread's tile is its 256 weights across 512 columns (rows g and g + 8, 128 columns each) =
exactly the 16 registers x 4 it feeds the integer tensor core `m16n8k32 u8 x s8` with. Decode per step (4 weights):
one `funnelshift`, one multiply, mask/shift/add, fine bits with shift + mask. The activations are rotated
(Hadamard, blocks of at most 4,096, radix 4 through shared memory) and rounded to int8 with one scale per vector in
the tail of the input stages. All partial sums are integers, so the result does not depend on the slicing.

Timing in the engine with **random** tiles (time only, no text), without the rotation, idle GPU, µs/step
(`bench/results/v2-trellis-timing.txt`):

| Streams | 2B today | 2B t4 (4.0 b) | 2B t3p5 (3.5 b) | 9B today | 9B t4 | 9B t3p5 |
|---|---|---|---|---|---|---|
| 8 | 1,597 | 1,311 | 1,267 | 4,628 | 3,798 | 3,511 |
| 16 | 1,768 | 1,542 | 1,522 | 5,474 | 4,396 | 4,164 |
| 32 | 2,417 | 1,899 | 1,905 | 7,255 | 5,516 | 5,480 |
| 64 | 3,719 | 2,872 | 2,959 | 11,951 | 8,546 | 8,829 |

The steps get 13–29 % shorter with untuned layouts: at 64 streams 22,300 tok/s on 2B and 7,500 on 9B. With few
streams fewer bytes win (t3p5 ahead of t4), at 64 fewer instructions win (t4 ahead of t3p5).

Built for real weights: `engine/qformat.py` (the container), `engine/pack_q.py` (encodes from the float original
with `tools/trellis_enc.exe`, beam 64: 9B t3p5 in about 40 min, weight error 1.02 %), loading in v2
(`V2_Q=t4|t3p5`), `tools/q_eval.py` (quality against the original with the numpy reference). Token and quality
checks: §24.

## 24. Own weight format on real weights: correct, better than MLX 4-bit, faster (2026-12-12)

The whole chain now runs on real weights: `engine/pack_q.py` codes a model from its float original (rotation by signs
and a blockwise Hadamard transform on the input side, one scale per row, trellis search in `tools/trellis_enc.exe`),
`engine/qformat.py` defines the container, `k_mmq` in `engine/v2.cu` multiplies straight from it with integer tensor
cores, and `tools/q_eval.py` measures quality against the float original with the numpy reference.

**Files.** 9B from the float original: 3.5 bits 3.48 GB (weight error 1.023 % of the energy, 38 min), 4.0 bits
3.98 GB (0.509 %, 54 min); today's MLX 4-bit file is 5.04 GB. 2B: 828 MB and 945 MB against 1.2 GB.

**Correctness.** Engine against the numpy reference decoding the same file, 6 prompts x 48 tokens, 8 streams:
9B 3.5 bits 207/288, 9B 4.0 bits 262/288, 2B 3.5 bits 243/288, 2B 4.0 bits 247/288, in every case 0 divergences where
the reference margin is above 0.25 (the splits are near-ties: int8 activations against float in the reference).
Prompt ingestion (`V2_PREFILL`) uses the same kernel for its head product and agrees with stepwise decoding except
at one near-tie (margin 0.0014).

**Quality against the float original (9B, 288 positions of the original's greedy continuations, 220 firm).**

| Weights | Bits per weight | KL mean | KL median | KL p95 | Same top-1 | Same top-1, firm |
|---|---|---|---|---|---|---|
| MLX 4-bit (today) | 4.5 | 0.1411 | 0.0194 | 0.876 | 87.8 % | 94.5 % |
| Own format, 3.5 bits | 3.5 | 0.1302 | 0.0143 | 0.649 | 89.2 % | 95.0 % |
| Own format, 4.0 bits | 4.0 | 0.0577 | 0.0052 | 0.236 | 93.8 % | 98.2 % |

Without any calibration the 3.5-bit file is already slightly closer to the original than the 4.5-bit file it
replaces, and the 4.0-bit file has 2.4 times lower KL. (The reference uses float activations; the engine's int8
activations are covered by the token check above, not by this table.)

**Speed with real weights and the rotation, microseconds per step (total tokens per second), 100 tokens, best of 3**
(`bench/results/v2-own-format.txt`; two CPU-heavy jobs were running on the machine, the GPU was idle):

| Model, streams | Today (bf16 tiles) | 4.0 bits | 3.5 bits |
|---|---|---|---|
| 2B, 1 | 1,463 (684) | 1,385 (722) | 1,343 (745) |
| 2B, 8 | 1,605 (4,984) | 1,510 (5,297) | 1,460 (5,480) |
| 2B, 16 | 1,746 (9,166) | 1,720 (9,304) | 1,687 (9,483) |
| 2B, 32 | 2,424 (13,204) | 2,066 (15,487) | 2,062 (15,517) |
| 2B, 64 | 3,713 (17,239) | 3,018 (21,207) | 3,083 (20,760) |
| 9B, 1 | 4,898 (204) | 3,969 (252) | 3,658 (273) |
| 9B, 8 | 4,660 (1,717) | 4,269 (1,874) | 3,979 (2,011) |
| 9B, 16 | 5,485 (2,917) | 4,832 (3,312) | 4,573 (3,499) |
| 9B, 32 | 7,306 (4,380) | 5,919 (5,406) | 5,871 (5,450) |
| 9B, 64 | 12,012 (5,328) | 8,986 (7,122) | 9,167 (6,982) |

The gain is 3-34 %, largest where the step is memory-bound (9B, many streams). It is smaller than with random tiles
in section 23 because the rotation is now paid: on 2B the input stages cost 435 us of a 1,469 us step at 8 streams
against 219 us today.

**Rotation rewritten.** The first version ran every Hadamard level through shared memory. Now a thread owns 4-16
consecutive values: the levels inside them run in registers, the next five by shuffles inside the warp, and only the
levels across warps touch shared memory (radix 4, no write-back after the last). Maximum and sum are reduced with
integer atomics. Same tokens (243/288 and 207/288). 2B, 3.5 bits, us per step: 8 streams 1,469 -> 1,357, 16 streams
1,703 -> 1,585, 64 streams 3,093 -> 2,990. The input stages are still 320 us at 8 streams (100 us above the bf16
path), so merging them with their producers remains the next item for few streams.

**Single stream.** v2 with one active stream is slower than v1 (2B 1,343 us against 776; 9B 3,658 against 3,132):
v2's kernels are laid out for groups of 8. The own format belongs in the single-stream path too.

**Next.** (1) Re-time on an idle machine after the rotation rewrite and tune `k_mmq` layouts per matrix; (2) merge
input stages; (3) per-matrix bit allocation from the format study (the attention output matrices are 4-7 times more
sensitive per byte than the rest) and a two-stage head (1-bit coarse pass over all rows, exact rescoring of rows near
the top: 24 % of the head bytes with the same top-1 in 1,600 of 1,600 measured states); (4) 2B coded from its float
original; (5) an external baseline on the same card and model (TensorRT-LLM or vLLM, in WSL).

## 25. Keeping the residual stream rotated: does not work for this model (2026-12-12)

Idea: half of the run-time rotations feed matrices that read the residual stream (in / qkv, gate+up, head). An RMS
norm commutes with an orthonormal rotation R once its weight g is folded into the matrix behind it, so the stream
could be kept as R h, readers stored as W diag(g) R^T (no rotation at run time) and writers as R W (rotated when
packed, free). Built in the packer, the reader and the engine, and coded for 2B at 3.5 bits.

Result: the weight error is the same 1.02 % and the file decodes consistently, but the engine's output is garbage.
The reason is the model, not the code. The norm weights span four orders of magnitude (2B, layer 0: 0.00004 to 1.0):
they exist to switch off a few residual dimensions that carry very large values. With g folded into the matrix and
the stream rotated, those dimensions are spread over every coordinate of R h, the wanted signal is a small part of
the vector, and the matrix has to cancel the rest exactly; a 1 % weight error on a vector dominated by the unwanted
part is far larger than the signal. (Seen directly: decoded back and divided by g, the reader matrices differ from
the plain coding by 0.6-5.7 times their own norm.) The norm weight has to be applied before the rotation, so the
rotation stays in the input stages. The code was removed again.

What remains from the attempt: `tools/q_eval.py` handles a tied head for the float variant, and 2B is now coded from
its float original (`q-f3p5`, `q-f4`; same weight error as from the MLX file, as expected, quality run pending).

## 26. External baseline: TensorRT-LLM on the same card and model (2026-12-12)

TensorRT-LLM 1.3.0 (PyTorch backend, its own Qwen3.5 model class with Gated DeltaNet kernels) installed in WSL on
the same machine, serving the Qwen3.5-9B float original in bf16 through `trtllm-serve`
(`--max_batch_size 64 --max_seq_len 4096 --free_gpu_memory_fraction 0.3`). Client: N concurrent streaming requests
to `/v1/completions`, greedy, exactly 256 new tokens each, one warm-up and three timed runs, median. The GPU was
idle before every run. The server holds about 23.6 GB of the card.

| Concurrent | TensorRT-LLM, bf16 | Slipstream, MLX 4-bit | Slipstream, own format 4.0 bits |
|---|---|---|---|
| 1 | 94 tok/s, first token 33 ms | 319 tok/s | (v2: 252) |
| 8 | 680 tok/s, 67 ms | 1,717 tok/s | 1,874 tok/s |
| 32 | 2,520 tok/s, 94 ms | 4,380 tok/s | 5,406 tok/s |
| 64 | 4,558 tok/s, 138 ms | 5,328 tok/s | 7,122 tok/s |

Not the same measurement on both sides: TensorRT-LLM is timed through HTTP by a Python client and runs unquantized
weights; Slipstream is timed in-process and runs 4-bit weights (the 4.0-bit file has KL 0.058 to the original,
section 24). The comparison becomes exact when Slipstream has its server (section 18) and the same client.

What the table says: Slipstream is 3.4 times faster for one stream and 2.5 times at 8, but only 1.2-1.6 times at
64, and TensorRT-LLM still scales almost linearly there (x1.8 from 32 to 64) while Slipstream does not (x1.3). At
128 streams Slipstream reaches 7,868 tok/s (4.0 bits); TensorRT-LLM was not run above 64 yet and would probably
pass it somewhere between 128 and 256. The 2B model could not be loaded by TensorRT-LLM (its directory lacks the
preprocessor files this model class asks for).

Where Slipstream's step goes at 64 streams (9B, 3.5 bits, 8,316 us): layer products 3,907 us, DeltaNet 2,355,
input stages 385, head 380, attention 227, the rest about 1,060. The products decode the weights once per 16
streams, so at 64 streams the whole model is read four times; letting one decode feed 32 streams (`V2_NO=4`) gives
7,655 tok/s at 64 and 8,736 at 128, and 64 streams per decode is slower with the present layouts (too few blocks).
Many-stream throughput is therefore the next target: layouts for 4 and 8 octets per decode, then the DeltaNet
state traffic.

## 27. Many streams: one decode per 32 streams, layouts, pick inside the head (2026-12-12)

Three changes to the own-format path, all with identical tokens and margins (the sums are integers):

- `k_mmq` takes 4 or 8 stream octets per warp (`V2_NO`), so the weights are decoded once per 32 or 64 streams
  instead of once per 16.
- Layout sweep per matrix type at 64 streams (`bench/results/v2-q-layouts-*.txt`). With 4 octets the best layouts
  are, as (row sets, slices) for in, in (attention), out, gate+up, down, head: 2B (2,2) (4,4) (1,4) (2,2) (2,6)
  (4,1); 9B (2,2) (8,2) (4,4) (4,1) (4,4) (16,1). 8 octets per decode is slower than 4 on 2B even with its best
  layout (2,900 against 2,526 us). These are now the defaults from 64 streams when the count is a multiple of 32.
- The greedy pick runs inside the head product (`k_mmq<.., .., 1>` and `k_argmax_t`): each set of 16 rows writes its
  best row, value and runner-up per stream; the logits (1 MB per stream) are never written or read back.

Microseconds per step (total tokens per second), 100 tokens, best of 3, idle GPU
(`bench/results/v2-own-format-2.txt`); 2B coded from its float original:

| Model, streams | MLX 4-bit | Own format, 4.0 bits | Own format, 3.5 bits |
|---|---|---|---|
| 2B, 1 | 1,449 (690) | 1,241 (806) | 1,197 (836) |
| 2B, 8 | 1,577 (5,075) | 1,383 (5,786) | 1,336 (5,989) |
| 2B, 16 | 1,740 (9,196) | 1,598 (10,013) | 1,550 (10,320) |
| 2B, 32 | 2,359 (13,566) | 1,954 (16,381) | 1,901 (16,831) |
| 2B, 64 | 3,694 (17,324) | 2,548 (25,120) | 2,502 (25,585) |
| 2B, 128 | 6,524 (19,621) | 4,434 (28,866) | 4,375 (29,258) |
| 9B, 1 | 4,903 (204) | 3,810 (262) | 3,518 (284) |
| 9B, 8 | 4,583 (1,746) | 4,130 (1,937) | 3,851 (2,078) |
| 9B, 16 | 5,402 (2,962) | 4,710 (3,397) | 4,438 (3,606) |
| 9B, 32 | 7,202 (4,443) | 5,797 (5,520) | 5,693 (5,621) |
| 9B, 64 | 11,920 (5,369) | 7,224 (8,860) | 7,070 (9,053) |
| 9B, 128 | 22,248 (5,753) | 12,872 (9,944) | 12,502 (10,238) |

Against TensorRT-LLM's 4,558 tok/s at 64 streams (section 26) the 4.0-bit file is now at 1.9 times. From 64 to 128
streams Slipstream still gains only 12-15 %: the step is then dominated by per-stream work (DeltaNet state traffic,
input stages, attention), which is the next target, together with layouts for 8-32 streams (not swept yet) and the
single-stream path, where v1 on the MLX file (776 us on 2B, 3,132 us on 9B) is still faster than v2 on the own
format.

## 28. A server on the engine: tokenizer, continuous batching, the same client for both engines (2026-12-12)

Until here every Slipstream number was timed inside the process. `engine/serve.cu` puts the many-stream engine behind
an OpenAI-compatible HTTP interface, so that it can be measured the way any other server is.

**Pieces.**
- *Tokenizer in C++* (`engine/tok.h`, table built by `tools/make_tok.py`): byte-level BPE with the model's
  pre-tokenizer written by hand, NFC normalization and added tokens. Checked against the Hugging Face `tokenizers`
  library on 8,612 strings (401,452 tokens): no mismatch.
- *Slots and step graphs.* A slot is one row of the batch. One CUDA graph per active batch size (1, 2, 4, 8, 16, 24,
  ..., 64, 96, ..., 256) and per head variant, captured at start (88 graphs, about 0.9 s). Each graph is: read the
  mailbox, reset the state of slots that got a new request, force prompt tokens or hold finished slots, one engine
  step, write the picked tokens to the mailbox.
- *Continuous batching.* A request takes the lowest free slot between two steps and leaves when it is done; prompts
  are fed token by token through the same step as generation. Two steps are kept in flight; the host thread spins on
  the step counter in a mapped mailbox (no copy nodes in the graph, they cost 60 us per step).
- *HTTP.* One thread with `WSAPoll`: `/v1/completions`, `/v1/chat/completions` (ChatML), streaming with whole UTF-8
  characters per event, usage, `/health`, `/v1/models`. Greedy decoding only so far; it listens on 127.0.0.1.

**Correctness.** `engine/compare_serve.py` sends staggered requests (up to 168, joining and leaving at different
steps) and compares every answer with the same prompt run alone in `v2.exe`. With the own weight format: 0 requests
differ, for 8 to 128 slots, 2B and 9B. That is a property of the format, not of the test: the matrix products are
integer sums, so a stream's result does not depend on the batch around it. On the MLX file the sums are bf16 and
depend on the layout chosen for the batch size; the engine alone already picks a different token at near-ties
(margin 0.0015) between 8 and 64 streams, and the server inherits exactly that and nothing more.

**Overhead.** The step in the server against the engine alone, steady state: 1,385 against 1,379 us at 8 streams,
2,697 against 2,678 at 64. Through HTTP the client sees within 0.5 % of the tokens per second the engine counts.

**The same client for every server.** The Python client used in section 26 saturates near 17,000 events per second
and reported 16,900 tok/s where the server counted 23,150. `bench/loadgen.cpp` (one thread per request, keep-alive,
chunked SSE parsing) replaces it and is run unchanged against TensorRT-LLM in WSL. Same prompts, 256 tokens per
request, EOS ignored, greedy, median of 3 runs, idle GPU (`bench/results/serve/`, script `bench/serve-bench.ps1`).
Tokens per second / median time to first token in ms:

| Concurrent requests | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Slipstream 2B, own format 3.5 bits calibrated (`s3p5`) | 805 / 5.8 | 5,848 / 8.7 | 16,859 / 11.5 | 25,621 / 17.6 | 29,361 / 26.4 |
| Slipstream 2B, own format, allocated bits (`s3p5a`) | 798 / 5.8 | 5,808 / 8.7 | 16,740 / 11.9 | 25,460 / 17.0 | |
| Slipstream 2B, MLX 4-bit | 664 / 6.8 | 4,923 / 10.1 | 13,429 / 13.8 | 16,808 / 23.9 | |
| Slipstream 9B, own format 4.0 bits (`t4`) | 254 / 18.7 | 1,874 / 25.9 | 5,330 / 36.1 | 8,619 / 42.1 | 9,526 / 71.3 |
| Slipstream 9B, own format 3.5 bits calibrated (`s3p5`) | 274 / 16.9 | 2,006 / 26.2 | 5,454 / 35.2 | 8,815 / 41.2 | 9,771 / 78.5 |
| Slipstream 9B, own format 3.5 bits (`t3p5`) | 274 / 17.3 | 2,009 / 24.2 | 5,455 / 35.1 | 8,821 / 41.2 | 9,794 / 68.9 |
| Slipstream 9B, MLX 4-bit | 198 / 22.7 | 1,679 / 29.1 | 4,235 / 44.7 | 5,065 / 65.8 | |
| TensorRT-LLM 1.3.0, 9B, bf16 | 94 / 27.7 | 688 / 55.2 | 2,543 / 73.1 | 4,610 / 115.1 | failed |

TensorRT-LLM with the fast client gives the same numbers as with the Python client (it was never client-bound). At
`--max_batch_size 128` it first refused to start (state cache quota), and with a larger cache it stopped with a CUDA
illegal memory access under load, so there is no 128 column for it. Slipstream at 4.0 bits against TensorRT-LLM:
2.7 times at one request, 1.9 times at 64, with 0.36 times the time to first token at 64. The weights differ (coded
against unquantized); section 24 has what the coding costs in quality.

**DeltaNet step as two kernels.** `k_gdn7` needs 125 registers per thread, so a 512-thread block fills an SM. The step
is now `k_gdn_pre` (everything per head: q, k, gates, value conv, products with the pending keys; 38 registers) and
`k_gdn_rows` (per state row, no barrier, no shared memory; 64 registers at 4 rows per warp, 4 warps per block). Same
arithmetic, margins bit-identical. Microseconds per step, own format, before and after
(`bench/results/v2-gdn-split.txt`):

| Streams | 2B before | 2B after | 9B before | 9B after |
|---|---|---|---|---|
| 8 | 1,354 | 1,316 | 3,855 | 3,800 |
| 16 | 1,570 | 1,488 | 4,436 | 4,338 |
| 32 | 1,932 | 1,810 | 5,704 | 5,525 |
| 64 | 2,538 | 2,325 | 7,086 | 6,706 |
| 128 | 4,441 | 3,993 | 12,517 | 11,969 |

At one stream it is 1 % slower, so it is used from 8 streams. The numbers in the HTTP table include it.

**Calibrated coding in the engine** (the coding itself is described in the format study): the 9B file coded at 3.5
bits with error feedback (`s3p5`, KL 0.089 to the float original against 0.130 without feedback, 0.141 for MLX 4-bit
and 0.058 for uncalibrated 4.0 bits) passes the engine check (203 of 288 positions equal to its reference, no
divergence with a reference margin above 0.25) and runs at the speed of `t3p5`.

**Open.** Sampling (temperature, top-p) in the pick kernel; time to first token through chunked prompt ingestion
(section 22) instead of one prompt token per step; from 64 to 128 streams the engine still gains only 11-15 %; 256
streams on 9B needs the MLX buffer released in own-format mode; a 2B baseline for TensorRT-LLM.

## 29. Sampling, and prompts in chunks: time to first token no longer grows with one step per token (2026-12-12)

**Sampling.** `k_sample_b` (`engine/v2.cu`) picks from the logits with temperature, top-p, top-k and a seed.
- Token i gets the integer weight floor(exp((l_i - max) / T) * 2^40); the pick is where a uniform integer below the
  sum of the kept weights falls. All sums are integers and the random number is splitmix64 of (seed, position), so
  the pick is a function of the logits, the seed and the position only. With the own weight format the logits do
  not depend on the batch either: a seeded request gives the same tokens whatever else is running
  (`engine/compare_sample.py`: 12 of 12 sampled requests identical between two different batches, 2B and 9B).
- top-p and top-k cut at a bin of the scaled logit found with two histograms (512 bins over 27, then 512 bins
  inside the cut bin: 0.0001 wide).
- Checked against the exact distribution on synthetic logits (`V2_SAMPLE_TEST`): 18 million independent draws at
  T = 0.7 within one standard error on the most probable tokens; with top-k 20 / 40 and top-p 0.9 exactly the
  reference set is hit.
- A step in which some slot samples uses a graph where the head writes logits and `k_sample_b` picks (a greedy slot
  in it gets the token of the fused pick); all-greedy steps keep the fused pick.
- Cost, 2B, own format, microseconds per step in the server (idle GPU):

| Streams | Greedy | Temperature | Temperature, top-p, top-k |
|---|---|---|---|
| 1 | 1,222 | 1,365 | 1,350 |
| 8 | 1,333 | 1,557 | 1,575 |
| 64 | 2,397 | 2,686 | 2,720 |

  The profile puts it in the pick kernel (256 us against 29 us for the argmax over the logits; the head itself is
  the same): one block per stream computes 248,320 exponentials on a single SM. Spreading the vocabulary over
  several blocks per stream is the next change there.

**Prompts in chunks.** Until here a prompt went in one token per step, so a 900-token prompt took 900 steps before
the first token. Now a chunk is up to 64 consecutive positions of one slot, laid out as the columns of a batch:
- The matrix products and the input stages run once for all columns, exactly as in a step.
- DeltaNet: `k_gdn_cpre` does everything per (column, head) in parallel (the conv takes its three earlier inputs
  from the neighbouring columns, or from the slot's history before the chunk). `k_gdn_chunk` then walks the columns
  with the state rows in fp32 registers: one launch per layer for the whole chunk instead of one per position, the
  state read once and written once.
- Attention: `k_attn_kv` writes the keys and values of all columns to the slot's cache; then every column attends
  to the positions before its own in parallel (`k_attn_x<1, 1>`).
- In the server a request with at least 16 prompt tokens before its last (`SERVE_PREFILL`) is held while its chunks
  run, one chunk per launch in front of the step of the others; the last prompt token goes through a step.

Correctness: the engine alone with `V2_CHUNK` against the reference tokens: MLX file 288 of 288 positions (steps:
280), own format on 2B and 9B no divergence with a reference margin above 0.25, also when chunks follow 1 to 20
ordinary steps. In the server, with prompts of 17 to 300 tokens (`LONG=1`): 118 staggered requests on 2B and 58 on
9B give exactly the tokens of the same prompt alone; sampled requests repeat with their seed. The chunk width follows
the slot count (16 slots: chunks of 16), and the state is rounded to half precision at chunk ends instead of every 8
positions, so a server with another slot count can fall the other way at a near-tie; a given server is exact.

Time to first token through HTTP (`bench/ttft.py`, median of 5, idle GPU, own format), milliseconds:

| Prompt tokens | 2B, chunks | 2B, steps | 9B 4.0 bits, chunks | 9B, steps | 2B with 32 other streams, chunks | steps |
|---|---|---|---|---|---|---|
| 8 | 10.8 | 9.5 | 29.6 | 30.0 | 22.8 | 23.1 |
| 32 | 3.6 | 34.7 | 9.8 | 115 | 7.9 | 81 |
| 64 | 3.9 | 69.0 | 10.7 | 229 | 8.5 | 148 |
| 128 | 5.8 | 137 | 16.9 | 457 | 12.7 | 307 |
| 256 | 9.9 | 276 | 29.0 | 915 | 22.1 | 595 |
| 512 | 19.1 | 553 | 55.3 | 1,833 | 40.8 | 1,197 |
| 900 | 37.6 | 979 | 109.6 | 3,236 | 77.8 | 2,103 |

A 900-token prompt: 26 times sooner on 2B, 30 times on 9B. In the engine alone a chunk of 16, 32 or 64 columns
takes the same 2.6 ms on 2B (512 tokens: 82, 40 and 21 ms), so the chunk is bound by its per-layer latency, not by
its width.

**Open, in this order.** (1) Wider chunks (128, 256 columns): the time per chunk does not grow with the width yet.
(2) Prompts shorter than 16 tokens still go by steps (an 8-token prompt has a later first token than a 32-token
one); a lower limit is free on an idle server but stalls the others when many requests arrive at once, so it wants
chunks that carry columns of several slots. (3) The sampling kernel over several blocks. (4) What a chunk costs the
streams that are generating (one chunk is about two steps of delay for them) is not measured as throughput yet.

## 30. Chunks of 256 columns carrying several slots; the sampling pick over eight slices (2026-12-13)

Section 29's open points 1 to 3, measured on an idle GPU.

**What a chunk costs.** A chunk costs what its matrix products cost, per column the same as a step:

| | 64 columns | 128 | 256 | step, 64 streams | step, 128 |
|---|---|---|---|---|---|
| 2B, ms per chunk | 2.64 | 3.87 | 6.62 | 2.29 | 3.96 |
| 2B, prompt tokens per second | 24,200 | 33,000 | 38,700 | 27,900 | 32,400 |
| 9B (4.0 bits), ms per chunk | 6.81 | 11.03 | | 6.82 | 12.24 |
| 9B, prompt tokens per second | 9,400 | 11,600 | | 9,400 | 10,500 |

So a chunk of 64 columns is no faster per token than a step of 64 streams. Chunks win by being wide when few
requests are being ingested (a step then carries one token per request), and they are served first come first
served instead of all finishing together. Decoding 64 instead of 32 streams per weight decode (`V2_CHUNK_NO=8`)
gives +1.7 % at 256 columns and loses at 64 and 128: not taken.

**Segments.** A chunk now holds up to 32 segments (`PfTab`), each consecutive positions of one slot; the recurrence
kernel runs one group of blocks per segment, so the segments run side by side. The per-column buffers are sized
for the chunk (256 columns) whatever the slot count. A slot gives whole blocks of 64 tokens, as many as fit, and
then the rest of its prompt if that is at least 16 tokens. The recurrence rounds its state rows to half precision
after every 64th position of the sequence, which is where a chunk of 64 would have stored them, so the arithmetic of
a request does not depend on how its tokens were packed, on the chunk width or on the slot count. Checked: servers of
8, 64 and 256 slots, 118 staggered requests with prompts of 17 to 300 tokens, all equal to the same prompt alone in
chunks of 64 (9B: 58 requests); sampled requests repeat with their seed.

Time to first token through HTTP, 64 slots, own format, median / worst in milliseconds when the requests arrive at
once (`bench/ttft_burst.py`):

| Requests x prompt tokens | 2B, steps | 2B, chunks of 64 columns | 2B, 256 columns (default) | 9B, steps | 9B, 256 columns |
|---|---|---|---|---|---|
| 1 x 900 | 965 | 37.3 | 32.7 | 3,177 | 95.4 |
| 4 x 300 | 338 / 339 | 37 / 63 | 25 / 37 | | |
| 16 x 100 | 135 / 135 | 56 / 106 | 32 / 56 | 437 / 437 | 101 / 181 |
| 64 x 30 | 68 / 72 | 67 / 128 | 37 / 65 | | |
| 64 x 100 | 215 / 219 | 267 / 528 | 126 / 245 | 659 / 666 | 410 / 793 |
| 64 x 300 | 669 / 672 | 729 / 1,445 | 362 / 709 | | |

With 64 columns a full burst was slower than steps (one segment per chunk, and a step between the chunks); with 256
the median is about half of the steps' and the worst request about equal. A single prompt alone, by length (2B / 9B):
128 tokens 5.4 / 14.7 ms, 256: 8.6 / 24.8, 512: 16.3 / 47.0, 900: 32.7 / 95.4; with 32 other streams generating
(2B): 9.8, 13.1, 23.3 and 48.2 ms.

**Sampling.** The pick was one block of 1024 threads per stream: 248,320 exponentials per pass on a single SM, and
an atomic add per token for the histogram. Now it is a sequence of kernels over eight slices of the vocabulary per
stream (`k_samp_max`, `k_samp_h1`, `k_samp_h1b`, `k_samp_h2`, `k_samp_sum`, `k_samp_pick`); the coarse histogram is
filled only for the bins within 8.4 of the maximum, and for the rest only when the cut is not found there (top-p
close to 1, or a flat distribution). Same integer weights and the same cut rule; the distribution test (4 million
draws per setting, both histogram paths) and the seed check pass. Microseconds per step in the server, 2B:

| Streams | Greedy | Temperature (before) | Temperature, top-p, top-k (before) |
|---|---|---|---|
| 1 | 1,222 | 1,242 (1,365) | 1,273 (1,350) |
| 8 | 1,335 | 1,355 (1,557) | 1,409 (1,575) |
| 32 | 1,852 | 1,923 | 1,994 |
| 64 | 2,403 | 2,485 (2,686) | 2,589 (2,720) |

Sampling costs 3.4 % per step at 64 streams with temperature and 7.7 % with top-p and top-k (12 % and 13 % before).
What is left is the head writing all logits (about 50 us) and the two histogram passes.

**9B at 4.0 bits with calibration (`s4`).** KL against the float model 0.038 (uncalibrated 0.058, the MLX file
0.141). Engine check: no divergence with a reference margin above 0.25; the server gives the tokens of the same
prompt alone. Through HTTP, 256 tokens, median of 3: 254 / 1,876 / 5,352 / 8,628 / 9,566 tokens per second at
1 / 8 / 32 / 64 / 128 concurrent, the speed of the uncalibrated file.

**Open, in this order.** (1) Prompts under 16 tokens still go by steps (8 tokens: 9.2 ms on 2B, later than a
32-token prompt at 3.4 ms); with segments of several slots the limit can come down, measured against what a chunk
costs the streams that are generating. (2) A chunk's fixed part: at 64 columns about a third of the chunk is launch
latency of the input stages (about 100 small kernels), which fusing them into the neighbouring kernels removes.
(3) 256 columns on 9B in the engine alone (the server has them; the stand-alone test allocates 256 full streams).
(4) Sampling: the pick inside the fused head, so that sampled steps do not write the logits.

## 31. Saturation at 128 streams, 256 streams on 9B, short prompts in chunks (2026-12-13)

**256 streams on 9B.** The DeltaNet state is stored in half precision, but its buffer was sized for fp32: 25 MB per
slot too much on 9B. With the buffer at the stored size 9B runs 256 streams inside the GPU's 32 GB (before, it
spilled into shared memory and a step took 51 ms).

**Where the engine saturates** (idle GPU, engine alone, own format, tokens per second):

| Streams | 2B 3.5 bits | 9B 3.5 bits | 9B 4.0 bits calibrated |
|---|---|---|---|
| 64 | 28,126 | 9,636 | 9,438 |
| 128 | 32,672 | 10,819 | 10,531 |
| 192 | 32,992 | 10,669 | 10,367 |
| 256 | 33,226 | 10,900 | 10,618 |

Through HTTP: 9B 8,946 / 9,959 / 9,954 at 64 / 128 / 256 concurrent, 2B 29,552 / 30,275 at 128 / 256. From 128
streams the step time is proportional to the stream count: 30 us per token on 2B and 92 us on 9B, with every SM
busy. More streams no longer buy throughput, only latency; what moves these numbers from here is the cost per token
of the kernels at saturation, not scheduling. The floor to measure against is the weight traffic: one decode of the
3.5-bit file per 32 streams.

**Short prompts.** The limit below which a prompt went by steps was 16 tokens before its last. With chunks that
carry several slots it is now 4 (`SERVE_PREFILL`). Time to first token on 2B, milliseconds, limit 16 against 4:

| | Limit 16 | Limit 4 |
|---|---|---|
| 8-token prompt alone | 9.1 | 3.1 |
| 8-token prompt, 32 streams generating | 22.4 | 7.5 |
| 16 requests of 8 tokens at once, median / worst | 13.4 / 13.8 | 8.4 / 8.7 |
| 64 requests of 8 tokens at once | 22.4 / 26.9 | 14.8 / 20.8 |
| 64 requests of 12 tokens at once | 30.6 / 33.8 | 18.3 / 26.6 |

Throughput with the load generator (64 concurrent, 256 tokens each) is unchanged: 25,610 against 25,639 tokens per
second, time to first token 14.6 against 16.8 ms. The load generator's requests arrive together, so their chunks
merge; a steady stream of separate arrivals, each costing the generating streams one narrow chunk, is not measured
yet. Checked with the limit at 4: 168 staggered short requests on 2B (8 and 64 slots) and 58 on 9B, 118 long ones
on 2B and 58 on 9B, all equal to the same prompt alone; sampled requests repeat.

**Open, in this order.** (1) The cost per token at saturation: profile a 128-stream step on both models and take
the largest kernel class first. (2) Separate arrivals of short prompts under load: measure what a narrow chunk costs
the generating streams, and hold a chunk back for the next step boundary if that is cheaper. (3) Sampling inside the
fused head. (4) The fixed part of a chunk (the input stages are about a fifth of a 64-column chunk and a tenth of a
256-column one once the profile's own synchronisation is taken out, not the third section 30 says).

## 32. Where a saturated step goes, and the hardware ceilings to measure against (2026-12-13)

Profile of one step at 128 streams (own format, a synchronisation after every kernel class, so the small classes
are overstated), microseconds:

| Class | 2B | 9B 3.5 bits | 9B 4.0 bits |
|---|---|---|---|
| Matrix products (in, out, gate+up, down, head) | 2,745 | 7,333 | 7,588 |
| DeltaNet | 1,511 | 4,182 | 4,195 |
| Input stages | 1,157 | 2,038 | 2,051 |
| Attention | 250 | 537 | 554 |
| Step without the profile's synchronisation | 3,978 | 11,963 | 12,256 |

From 64 to 128 streams DeltaNet doubles (2,044 to 4,182 on 9B) while the products grow by half.

**DeltaNet is near the memory.** Every step reads the whole state: about 1 MB per layer and stream on 9B, plus the
pending-term tables: about 4.6 GB per step at 128 streams. `bench/membw.cu` measures 1,700 GB/s of read bandwidth
on this GPU with the state's access shape (the block shape does not matter); the DeltaNet kernels move about
1,100 GB/s, 65 % of it. Every shape of the row kernel (rows per warp 2 to 16, warps per block 2 to 16) is within
1 % at 128 streams, which fits a kernel waiting for memory. What is left there is at most a third of the class, and
only by reading less (the pending-term tables in half precision, a narrower state), not by a faster kernel.

**The products are at half of the tensor cores.** `bench/mmaprobe.cu` runs the integer tensor-core operation of
`k_mmq` (m16n8k32, u8 x s8) with nothing else in the loop: 5.0e14 multiply-adds per second on the whole GPU; with
the 3.5-bit decode in front of every 4 operations 3.6e14, of every 8 operations 4.0e14. The engine's products do
about 1.9e14 at 128 streams on 9B: 52 % of the ceiling with its own decode. Decoding once per 64 streams instead of
32 changes nothing at 128 streams (and gives 3 % at 256), so neither the decode nor the weight traffic is what holds
them. Left in the loop are the loads: per operation 224 bytes of weights and 256 bytes of activations, the
activations read again by every block of rows (131 to 393 KB per group of 32 streams, more than a first-level cache
holds).

**Open, in this order.** (1) Find what holds the products at half the ceiling: the probe with the weight loads and
the activation loads added one at a time; then the block shape that keeps the activations close (a block per K
slice over many rows, or the activations of a slice in shared memory). Closing that gap is worth up to a quarter of
a 9B step. (2) DeltaNet traffic: the pending-term tables in half precision. (3) The input stages fused into their
neighbours. (4) Separate arrivals of short prompts under load; sampling inside the fused head.

## 33. The loads in the integer product; layouts for many groups; two row sets per warp (2026-12-13)

**What the loads cost.** `k_mmq` built without its loads (the same loop on values made in registers), 9B, 3.5 bits,
microseconds per step:

| Streams | As is | No weight loads | No activation loads | Neither |
|---|---|---|---|---|
| 64 | 6,726 | 5,832 | 6,032 | 5,065 |
| 128 | 11,920 | 10,276 | 9,936 | 9,199 |

Without loads the products run at the tensor-core ceiling of section 32; the loads are 23 % of the step. What does
not help, all measured at 128 streams: loading the next tile's weights or the next activations one iteration ahead
(no gain: it is not latency), a layout in which a warp's activation load is one contiguous 512 bytes (no gain), a
lower register limit for more warps per SM (slower: spills). What does: the activations close to the SM that
multiplies. Activations from a 16 KB buffer save 0.5 to 0.7 ms; `bench/loadprobe.cu` shows that loads from a buffer
that stays in the first-level cache, or from shared memory, cost the loop under 7 %. In the engine the activations
of a group of 32 streams are 131 to 393 KB, every block of rows reads them again, and an SM holds blocks of
different groups, so with four or eight groups they keep falling out of its cache.

**Two changes from that, both exact** (the sums are the same integers; the tokens equal the previous binary's on 2B
and 9B, 3.5 and 4 bits, 128 and 256 streams):

- Layouts chosen by the number of groups. The layouts of the own format were tuned at 64 streams (two groups). From
  128 streams 9B now uses (row sets, slices) = in (4,1), out (4,2), down (8,2) instead of (2,2), (4,4), (4,4).
- `k_mmq<.., NR>`: a warp owns NR sets of 16 rows that share every activation fragment, so a fragment is loaded once
  per NR tensor-core operations. NR = 2 uses 138 registers against 82, so the blocks are 8 warps. On from 128
  streams on 2B and from 256 on 9B (`V2_QR=<sets>[,<from streams>]`). The fine words of a tile are also read when
  they are used instead of with the tile.

| Streams | 9B before | 9B after | 2B before | 2B after |
|---|---|---|---|---|
| 64 | 6,642 | 6,591 | 2,284 | 2,266 |
| 128 | 11,808 | 11,383 | 3,925 | 3,920 |
| 192 | 17,918 | 18,114 | 5,955 | 5,749 |
| 256 | 23,482 | 21,757 | 7,674 | 7,359 |

9B at 256 streams: 11,785 tokens per second alone (10,900 before), 2B 34,800 (33,200). Through HTTP: 9B 3.5 bits
10,281 / 10,523 at 128 / 256 concurrent (9,959 / 9,954), 9B 4 bits 10,042 / 10,350, 2B 29,357 / 30,991 (29,552 /
30,275). Checked: 520 server requests on 64 to 256 slots, 2B and 9B, equal to the same prompt alone; sampled
requests repeat 12/12.

**Still open in the products.** The activations in shared memory, staged once per block and tile: the upper bound
measured (loads from shared memory with nothing staged) is 5 % of the step at 128 streams and 11 % at 256, before
the cost of staging. 192 streams on 9B is 1 % slower than before (between the two rules). Then, as in section 32:
the DeltaNet tables in half precision, the input stages, separate arrivals of short prompts.

## 34. Qwen4-35B-A3B: what it takes (2026-12-13)

The first open model of the Qwen4 series (released 2026-12-04, Apache 2.0); TensorFold has served it since 1.3.10
and ships its own CUDA kernels for it in 1.4.2. The BF16 checkpoint (114 GB) is the source for our pack. Read from
`config.json` and the reference implementation (`transformers`, `models/qwen4_moe/modeling_qwen4_moe.py`):

| Part | Qwen4-35B-A3B | In Slipstream today |
|---|---|---|
| Layers | 40: ten times (3 Gated DeltaNet, 1 sparse attention), hidden 2048 | same pattern, 3 : 1 |
| Gated DeltaNet | 16 key heads, 32 value heads, dimension 128, conv kernel 4 | same kernel family, other sizes |
| Residual | 4 streams of 2048 (8192 values). Per sublayer: RMSNorm per stream, a rank-256 mixer (8192 to 256 to 8192, SiLU, sigmoid) gives the 2048-wide input as the mean of the gated streams; the output is written back to every stream times 2 sigmoid(8192 to 4) | one stream |
| MLP | 256 experts (2048 to 2 x 512 to 2048), router 2048 to 256, softmax, top 8; plus a shared expert of 512 with a sigmoid gate | one dense MLP |
| Attention | 16 query heads, 2 key/value heads, dimension 256, rotary on a quarter of it, output gate. An indexer (4 query heads, 1 key head, dimension 128) scores blocks of 4 tokens by their mean key and keeps the best 512 blocks plus the unfinished block: at most 2,051 keys per query | full attention |
| N-gram embedding | before layer 2: 16 hashed lookups per token (8 over the last two tokens, 8 over the last three; multiply, xor, modulo a prime near 10,000,000) of 128 values each, projected to a value and a key per stream, gated, plus a dilated depthwise convolution | none |
| Head, vocabulary | 248,320, untied | same |
| MTP head, vision tower | one extra layer for drafting; a 27-layer ViT | not needed for text generation |

**Arithmetic per token** (multiply-adds, millions): experts 9 x 3.15 x 40 = 1,130, DeltaNet projections 1,000,
attention 280, residual mixers 340, head 510: about 3.3 billion, 40 % of 9B's. **Weights:** 32 billion in the
experts, 14 GB at 3.5 bits and 16 GB at 4. The n-gram table is 20.5 billion values (41 GB in BF16): it stays in host
memory (126 GB here); a token needs 16 rows of 128 values from it, looked up on the CPU.

**What is new for the engine.** (1) Streams pick different experts, so one decode no longer feeds 32 streams: with
B streams an expert sees B / 32 of them on average. The streams of a step have to be sorted by expert per layer and
the product run per expert over the streams that picked it. (2) From about 64 streams every expert of a layer is
touched each step, so the whole 14 GB of expert weights is read once per step: at 1,700 GB/s that is 8 ms, a floor
on the step whatever the stream count, so this model wants many streams (256 and more) where 9B saturates at 128.
(3) The residual mixers are dense 8192-wide products twice per layer. (4) Top-512 selection of key blocks per query.

**Order.** (1) A reference forward pass of our own in one stream, checked against the reference implementation on
a few prompts: residual streams, router and experts, indexer, n-gram lookup. (2) Pack: the expert tensors as 256
matrices per layer in the own format; the format session's tools need the 3-D tensors. (3) The batched step with
streams grouped per expert; then the same work against the ceilings as for 9B. (4) Measure against TensorFold 1.4.2
on the same model, same GPU.

## 35. Qwen4-35B-A3B in full: the phases (2026-12-13)

The goal for the engine is everything the model does (text, images, video, a million tokens of context, drafting
with the MTP head, thinking mode and tool calls through the chat template), measured against TensorFold 1.4.2 on the
same model and GPU. Each phase is checked against the reference implementation before the next starts.

| Phase | Content | Done when |
|---|---|---|
| 1. Ground truth | The reference implementation on the CPU writes tokens and intermediate values for fixed text, image and video prompts | the reference outputs exist |
| 2. Text, one stream | Own forward pass: four residual streams, router and experts, sparse attention with its indexer, n-gram lookup, tokenizer and chat template | the same tokens as the reference |
| 3. Own weight format | Experts packed as 256 matrices per layer; the n-gram table in host memory | quality measured against the original (KL), as for 9B |
| 4. Many streams | Streams grouped per expert in every layer; the server, chunked prompts, sampling | the same answer whatever the load, as today |
| 5. Images and video | The vision tower (27 layers, width 1152, patches of 16, 2 x 2 merge, frame pairs) as its own kernel chain; three-axis rotary positions | the reference's answers on image and video prompts |
| 6. MTP drafting | The draft head proposes 3 tokens per step, verified by the main model | the same tokens as without drafting, more per second |
| 7. Long context | Key blocks and top-512 selection up to a million tokens, compressed key/value cache | memory holds and answers match on long prompts |
| 8. Measurement | Against TensorFold 1.4.2: one stream, many streams, time to first token, images | report |

Text against TensorFold can be measured after phase 4; images, drafting and long context come on top.
Risks seen now: memory at long context (weights 14 to 16 GB plus state per stream), the grouping per expert (decides
the throughput and has no counterpart in the engine), and a slow ground truth (114 GB of model in 126 GB of memory).

## 36. Qwen4: what runs after the first day (2026-12-13)

Built while the 114 GB of weights were downloading, each piece checked against an independent implementation.

| Piece | File | Check | Result |
|---|---|---|---|
| Reference forward pass (float, one token per step, explicit state) | `tools/q4_ref.py` | against transformers' `Qwen4MoeForConditionalGeneration` on tiny random models (`tools/q4_tiny.py`, `tools/q4_truth.py`), prompts with end-of-sequence tokens inside and longer than the attention budget | tokens equal, logits within 6e-6, layer norms within 8e-7 |
| Tokenizer (the model's tiktoken encoding: no NFC, whole-piece hit first, lowest-rank merge) | `engine/tok.h`, `tools/make_tok.py` | against tiktoken built from the model's `tiktoken.model`, 9,518 strings | 455,240 tokens, 0 mismatches (and 0 on the Qwen3.5 table) |
| Chat protocol: reasoning effort, tools, tool calls and results, reasoning history, reply parsing | `engine/chat_q4.h`, `engine/json.h` | against the Jinja template and response template the model ships, rendered and parsed by transformers; the README's example id by id | 3,000 conversations (500,983 tokens) and 1,000 parsed replies, 0 mismatches |
| N-gram table in host memory | `bench/ngramprobe.cu` | 41 GB pinned and mapped, 16 rows per stream read by a kernel | 3 us over device memory for one stream, 100 us for 256 streams, no host work per step |
| Packer: every product as trellis tiles for `k_mmq`, experts as one matrix per layer | `engine/pack_q4.py` | decoded tiles against the float matrices on the tiny model | 0.51 % squared weight error at 4 bits, every product within 7 % on random weights |
| The engine's arithmetic in the reference (rotate, int8, exact integer sums) | `tools/q4_ref.py --q` | is the ground truth for the GPU path | |
| The forward pass on the GPU, every stage a kernel, experts dispatched on the device (`k_mmx`) | `engine/q4.cu` | `tools/q4_ref.py --q --force`: the reference takes over the engine's residual streams after every layer, so each layer is compared on the same input | 69 positions x 8 layers: median relative difference 6e-8, 30 of 30 generated tokens equal, 1, 8 and 16 streams agree |

What a free-running comparison shows instead: about once per token one int8 value of some product's input rounds
the other way (the two sides differ by 1e-7 before rounding), which moves that product by 1e-3; a random tiny model
amplifies that until a near-tie falls the other way. Hence the layer-by-layer check.

Design decisions taken:
- Projections that share an input are one matrix (DeltaNet qkv+z+a+b; attention q+k+v+indexer; a residual gate's
  down projection with its four inject rows). Matrices that read the same vector share the sign vector of the
  rotation, so the vector is rotated and rounded once: the shared expert and all 256 experts of a layer read one
  int8 vector.
- The experts of a layer are one tile array; a job table written by the router kernel names (expert, streams). The
  host never sees a choice, so the step stays one chain of kernels.
- Per token the model reads about 3.3 billion weights (70 million per layer, 508 million in the head), 1.65 GB at
  4 bits; the tiles of all experts are 16 GB, the whole model about 18.5 GB of device memory plus 41 GB of host
  memory for the n-gram table.
- Kept as floats for now, each a measured question for later: the router (256 x 2048 per layer), the gate's up
  projection (8192 x 256 in bf16: 256 columns are half a tile), the embedding, the n-gram rows.

Next: the float ground truth on the real model against transformers, the 4-bit pack of the real weights (hours of
encoder time), the same layer-by-layer check there, then the speed work: one captured graph per step, fused stages,
the experts of many streams grouped per expert.

## 37. Qwen4: the first step times, and what they say (2026-12-13)

Float ground truth on the real checkpoint: `tools/q4_ref.py` against transformers on Qwen4-35B-A3B itself gives the
same 24 tokens ("The capital of Sweden is Stockholm."), residual norms within 1.3e-6 over 58 positions
(`bench/results/q4-truth.txt`). The 4-bit pack of the real weights is running (about 3 minutes per layer when the
encoder has the GPU alone); until it is done the engine is timed with random weights in the real sizes
(`q4.exe random t4`), which times the kernels and nothing else. Numbers in `bench/results/q4-step.txt`.

| One stream | us per step |
|---|---|
| every stage a kernel launched from the host | 97,900 |
| the step as one captured graph, tokens and positions on the device, the two slow kernels over many blocks | 6,880 |
| attention's preparation a block per vector | 6,000 |
| router and shared expert as a side branch of the graph | 5,500 |
| a warp per tile of K where a product has few rows | 5,000 |
| smaller changes | 4,930 (203 tokens/s) |

| Streams (each its own prompt) | us per step | tokens/s |
|---|---|---|
| 8 | 8,863 | 903 |
| 32 | 13,324 | 2,402 |
| 64 | 23,052 | 2,776 |
| 128 | 39,252 | 3,261 |

What was learned:
- A kernel as a graph node costs 0.78 us (`bench/gridsync.cu`); a barrier inside one cooperative kernel costs the
  same. So the 900 kernels of a step are not a launch problem: the step is the sum of their latencies, 2 to 10 us
  each, and a kernel that is one block per stream runs on one multiprocessor of 170. One stream gets faster by
  spreading each stage over blocks and by running independent stages beside each other, not by fusing kernels.
- A stage's cost is measured by leaving it out of the graph (`Q4_SKIP`). Timing repeated launches with a
  synchronization in between measures the driver, not the kernel.
- The residual gates are the largest part for one stream (norm, down product, up projection, rounding: 81 times
  per token, about 2.2 ms of 6.9), then the DeltaNet stages.
- For many streams the cost is memory traffic that is per stream: the gate's up projection (4 MB of bf16 per
  gate) and the router (2 MB per layer) were read once per stream; they are now read once per eight streams
  (64 streams: 29.2 to 23.1 ms together with the grouping below). The DeltaNet state is 63 MB per stream in
  float32, read and written every token: 8 GB per step at 64 streams, and the reason 256 streams do not fit.
- Expert choices are grouped on the device (`k4_group`): one job per expert and up to eight streams that chose it.
  With random routing 64 streams choose about 220 different experts per layer, so the saving is small there; a
  real router's choices have to be measured on the real weights.

The floor for one stream: per token about 1.65 GB of 4-bit weights, 0.9 ms at the card's memory bandwidth; the head
alone (508 million weights) takes 168 us, which is that rate. The step is at 4.9 ms, 5.4 times the floor.

Next, in order: (1) the real weights in the engine and the layer-by-layer check against the packed reference;
(2) the gate: its norm in two blocks with a second small rounding kernel, its rounding beside the router; the
DeltaNet state in half precision (memory and traffic halved, to be checked against the reference); (3) the
gate's up projection as tiles, so that it runs on the tensor cores and is shared by all streams; (4) the server
(chat protocol, per-stream positions, arrivals while others run); (5) TensorFold 1.4.2 on the same model.

## 38. Qwen4 on the real weights: check, server, first comparison (2026-12-13)

**Packed.** `pack_q4.py` at 4 bits: 17.3 GB of coded matrices, squared weight error 0.51 % per matrix, 3 h 24 min
(shared GPU). No calibration yet.

**Checked.** The engine answers the test prompt with the float model's tokens up to the end-of-sequence token.
Layer by layer against the packed reference (46 positions, 40 layers): median 2.15e-7, 39.6 % over 1e-5, max 8.8e-2.
The pattern is the one seen on the random model in real widths: a layer is at 1e-7 until an int8 rounding of its
input falls the other way at one position, and at 1e-3 after that, because the DeltaNet state keeps the trace.

**The n-gram table no longer costs the start.** Reading 41 GB into pinned memory took 110 of the 132 seconds of
loading, and the allocation failed from 64 streams on. The table now stays in its files (mapped), and the host looks
up the 16 rows of each stream's next token into a small pinned mailbox that the device reads. Load 20 s, same tokens,
same step time, 64 and 128 streams run. The price: the host must know each stream's token before the step, so one
step is in flight at a time (it was already so). `Q4_PIN_TABLE=1` keeps the old mode.

**Server** (`engine/serve_q4.cu`, network thread shared with `serve.cu` through `engine/net.h`). Slots, one graph
per prepared stream count with and without the control part, control and picks through pinned mailboxes, a reset
kernel for the DeltaNet state and the conv histories of a new sequence. Chat through the model's own protocol
(`chat_q4.h`); the reply is split into reasoning, content and tool calls. Scheduler check: 12 scripted requests
through 8 slots with arrivals at different steps and reused slots give the tokens of the engine alone.

**Numbers** (tok/s in total, `bench/bench.py`, 256 tokens):

| Concurrent | Slipstream t4 through HTTP | Engine alone | TensorFold 1.4.2, TFQ-4.05 |
|---|---|---|---|
| 1 | 174 | 199 | 20-21 (29-31 with drafts) |
| 4 | 512-516 | | 44 |
| 8 | 953 | 909 | does not load |
| 32 | 2,680-2,693 | 2,433 | does not load |

(The engine-alone column gives every stream a different prompt of 35 tokens; the HTTP column runs two prompts, so
more streams share experts. They are not the same load.)

**What is not shown.** Quality: TensorFold states KL 0.035 for its file; ours is unmeasured and uncalibrated.
Until that number exists the comparison is speed at an unknown quality difference.

**Next.**
1. KL of the packed Qwen4 against the float model (the reference exists; needs the logits of both on held-out text).
2. One request through HTTP costs 174 against 199 in the engine: prompt tokens go in one per step (TTFT 255 ms for
   50 tokens). Chunked ingestion as in `serve.cu`.
3. The single-stream step in `serve.cu` for 2B/9B: a lone request runs the 8-stream kernels (805 against 1,289
   tok/s). Give it the single-stream slicing.
4. Drafting: verify guessed tokens through the chunk path (copies from the context, the MTP head for Qwen4).
5. Sampling in the Qwen4 server, per-expert codes from routed-token counts, calibration.

## 39. One request through HTTP: where the time goes (2026-12-13)

The question: through HTTP one request on 2B gives 805 tok/s (own format 3.5 bits) against TensorFold's 712, while
the engine has shown 1,289 tok/s for one stream. Why is HTTP so far from that, and how do we get far ahead?

**HTTP is not the cost.** Same session, 2B, 200 tokens, one stream:

| Path | Per step | tok/s |
|---|---|---|
| `v1`, single-stream kernels, MLX file | 812 us | 1,232 |
| `v2` batch kernels with one stream, MLX file | 1,469 us | 681 |
| `v2` batch kernels with one stream, own format s3p5 | 1,225 us | 816 |
| `v2` batch kernels with eight streams, own format s3p5 | 1,340 us | 5,969 in total |
| server, one request, own format s3p5 | | 805 |

The server runs the batch kernels (a lone request is a batch of eight with one active stream), and the batch engine
alone gives the same number as the server. The 1,289 was the single-stream engine on the MLX file; the own format
has no single-stream path at all.

**What a one-stream step of 1,225 us is made of** (stages left out of the graph, `V2_SKIP`):

| Stage | us | Kernels | Per kernel |
|---|---|---|---|
| layer products (in, out, gate+up, down) | 554 | 96 | 5.8 |
| rounding and normalization in front of each product | 340 | 96 | 3.5 |
| DeltaNet | 85 | | |
| attention | 41 | | |
| everything else (embedding, head, sampling, control) | 162 | | |

The weights are 0.77 GB, 0.43 ms at the card's bandwidth, so the step is 2.8 times above the floor and what it
waits for is about 290 kernels in a row. Threads per block (`V2_QT` 128 to 1024) change nothing (1,198 to 1,244 us);
every warp already owns one tile.

**Eight streams cost 9 % more than one.** The width is free; one stream cannot use it today.

**Ways ahead, in the order of what they give:**
1. *Verify guessed tokens in the free width.* A chunk of consecutive positions already goes through the engine in
   one pass (prompt ingestion). With the head on every column, a pass over [the known next token, k guessed tokens]
   yields between 1 and k + 1 correct tokens. State: checkpoint the DeltaNet state and conv histories before the
   pass (megabytes, microseconds), restore on a wrong guess and put the accepted tokens first in the next pass; the
   attention caches are simply overwritten. Result equals plain decoding up to the rounding differences chunks
   already have. Guessers: copies from the context (code, edits, quoted text), the MTP head for Qwen4. The gain
   depends on the text and must be reported per workload.
2. *Fold the rounding into the product that reads it* for one stream: 96 kernels fewer, up to 340 us, where the
   block that owns the residual stream writes it once.
3. *Shorter products.* 5.8 us for a kernel whose warps each decode one tile; `bench/fmtdecode` is the place to find
   out what the remaining 4 us are.

Qwen4 has the same shape: 5.0 ms for about 900 kernels, floor 0.9 ms.

## 40. Verifying guessed tokens: first experiment (2026-12-13)

`V2_DRAFT` in `engine/v2.cu` decodes one sequence by passes: a chunk over [tokens known to be right but not yet in
the state, k guesses], the head on every column (`prefill_chunk(true)`, `k_pick_cols`), a table-driven copy that
saves the DeltaNet state before the pass and restores it after a wrong guess (`k_copy_tab`). 2B, own format, 16
columns, the GPU shared with a packing job (so the times are upper bounds):

- **A pass costs 1.7 to 1.9 ms** including the host round trip, against 1.5 ms for a 16-stream step in the same
  session. With per-token acceptance a and 7 guesses a pass yields 1 + a + a^2 + ... tokens: 2.0 at a = 0.5, 4.2 at
  0.8, 5.7 at 0.9, so roughly 1,100 / 2,300 / 3,100 tok/s where plain decoding gives about 800.
- **The tokens are not those of plain decoding at near ties.** Passes without any guess leave the step path's tokens
  at generated token 30 of 200, passes with guesses at token 7 or 20; the margins there are 0.085, 0.099 and 0.036
  (median margin 1.9, eight of 200 under 0.1). A chunk folds the pending DeltaNet terms at other positions than
  steps do, an int8 rounding of an input falls the other way, and a logit moves by a few hundredths. The same
  holds between chunk sizes, so the output depends on which guesses held. Prompt ingestion avoided this with fixed
  blocks of 64 positions; guesses need the same kind of rule (fold at fixed positions) before this can ship.
- **Guesser.** Copies from the text: on a free-text prompt only 56 guesses in 200 tokens, 20 % of them right. The
  spoiled-reference guesser of the experiment is useless after the first near tie, for the reason above.

What follows from it:
1. For 2B and 9B there is no general guesser (no MTP head), so the single-stream gain there has to come from the
   step itself: fold the rounding into the products, shorten the products (section 39, points 2 and 3). Copies help
   code edits and quoting and can be added on top.
2. For Qwen4 the MTP head is the guesser, and the engine needs the chunk path anyway (prompt ingestion: TTFT is
   255 ms for 50 tokens today). Build the chunk path in `q4.cu` with a fold rule that does not depend on the chunk
   boundaries, then passes with MTP guesses.

## 41. After the hang: operating rules and the plan from here (2026-12-13)

**What happened.** The machine hung at about 21:28 and was restarted. The system log shows "out of virtual memory"
30 seconds before; no driver, hardware or bugcheck entry. The page file is 8 GB, so about 134 GB can be committed in
all. Running then: a 9B repack on the GPU and two CPU-only quality measurements, one of them the Qwen4 float
reference (the float model is 113 GB on disk). The engine's own runs had ended half an hour earlier.

**Rules.**
1. A job that can take more than 16 GB of RAM states its expected peak in the shared log before it starts; all jobs
   together stay under 80 GB; one RAM-heavy job at a time.
2. CPU-only jobs run with a thread cap, and only when the user has allowed CPU load.
3. The GPU log covers RAM and CPU as well.

**Plan, in order.** Each phase ends with a measured number and a check, as before.

A. *Qwen4 quality.* KL and top-1 of the packed weights against the float model on held-out text, with a reference
   that streams one layer at a time (memory bounded and stated). Then the calibrated pack if the number calls for
   it. Done when the README row has size, KL and speed for both engines.

B. *Qwen4: several positions per pass.* The chunk path in `q4.cu` (DeltaNet over consecutive positions, attention
   over the growing cache) with a fold rule that depends on the position only. Check: same tokens as steps, for any
   chunking. Measure: time to first token (255 ms for 50 prompt tokens today).

C. *Qwen4: MTP drafts through passes.* The model's own drafting head proposes, a pass verifies (section 40). Check:
   tokens equal to plain decoding. Measure: tok/s for one request against 174 today and TensorFold's 29-31 with
   drafts.

D. *2B and 9B, one request.* Fold the rounding into the products, shorten the products (section 39). Goal: from
   1.23 ms to 0.8 ms per token on 2B, measured through HTTP against TensorFold's 712 tok/s.

E. *Qwen4 server, complete.* Sampling, prompt ingestion in chunks (from B), images and video, long context.

F. *Floor work.* The step is 5.5 times above the bandwidth floor on Qwen4 and 2.8 times on 2B: gate normalization,
   DeltaNet state traffic in half precision with pending terms, fewer kernels per layer.

G. *Published numbers.* README and site carry held-out quality for every row, the same client on both sides where
   possible, and the caveats next to the tables.

## 42. Qwen4: several positions per launch, and prompts beside the decoding (2026-12-13)

Phase B of section 41. Measured numbers are in `bench/results/q4-step.txt`.

**Engine.** A launch's columns can be consecutive positions of sequences (`Col`, `Seg` in `engine/q4.cu`). Every
stage that is per stream in a step is per column, unchanged. Four stages carry state across positions and read the
earlier columns instead: the DeltaNet convolution (taps from the columns before, the ring written afterwards), the
DeltaNet state (one block per sequence and value head walks the columns in order), the attention block keys (raw
keys first, block keys in a second launch) and the n-gram gate's convolution. The DeltaNet state of this model is in
float32 and updated in place, so there is no folding of pending terms as in the 2B engine, and the arithmetic of a
column is that of a step: the tokens are identical for every chunking tried, on the tiny, the wide and the real
model. The state is kept per sequence, the scratch buffers per column, so columns cost 3 MB each and not 160 MB.

**What a column costs.** One step is 5.05 ms. A launch of 16 columns is 12.3 ms, 64 columns 30.3 ms, 128 columns
46.6 ms: about 5 ms per launch and 0.33 to 0.45 ms per column. The column cost is the experts: eight of 256 per
layer and column, 12.6 MB each time, 0.5 GB per position over the 40 layers. Positions of one text choose different
experts, so nothing is shared; that is the bandwidth floor of this model per position, and wider launches do not get
under it.

**Server.** Three designs were measured. Whole prompts in launches of their own gave 38 ms to the first token for a
lone request and made 32 simultaneous ones worse (901 ms against 544): 32 streams fed one token per step are
already a wide launch. Prompts beside the decoding, first come first served, kept the steps going but let requests
that arrive together fall out of step with each other. The design kept: a launch carries one column per decoding
slot and up to 128 prompt positions, shared evenly among the starting requests, with the head on the decoding
columns only; from idle, requests arriving within 0.5 ms of each other start as one group. When no prompt is left
the plain step graphs take over. Against one prompt token per step in the same binary:

| Concurrent | tok/s (decode) | tok/s (wall) | First token |
|---|---|---|---|
| 1 | 174 -> 188 | 149 -> 184 | 255 -> 32 ms |
| 4 | 516 -> 566 | 438 -> 551 | 358 -> 54-63 ms |
| 8 | 1,020 -> 1,048 | 864 -> 996 | 378 -> 105-113 ms |
| 32 | 2,865 -> 2,902 | 2,440 -> 2,611 | 520 -> 321-332 ms |

TensorFold on the same model: 286 ms to the first token at one request, 691-700 ms at four.

**For phase C (drafts).** A pass over 16 columns with the head on all of them costs 12.9 ms, 2.6 steps; 8 columns
about 8.7 ms. With k guesses and a per-token acceptance a, a pass yields (1 - a^(k+1)) / (1 - a) tokens: at a = 0.8
and 7 guesses 4.2 tokens in 8.7 ms, 480 tok/s against 198; at a = 0.5 and 3 guesses 1.9 tokens in 6.8 ms, 275
tok/s. The fixed 5 ms per launch is what makes even modest acceptance pay. What is missing is the guesser: the
model's MTP head is not in the pack yet, and a rejected pass needs the state of before it (DeltaNet state and
rings; the caches are overwritten).

**Benchmark caveat found on the way.** `bench/bench.py` sends the same prompt to every concurrent request. With
greedy decoding they choose the same experts, and Slipstream reads each expert once for eight streams, so 32
requests measure 2,900 tok/s through HTTP where 32 different prompts measure 2,433 in the engine alone. Both
engines are measured the same way; the README says so now. A client with different prompts per request is the
honest number for throughput and should replace it.

Next: phase A when the CPU may be loaded again (quality of the Qwen4 pack); phase C: pack the MTP head, check it
against the reference, checkpoint and restore of a slot's state, passes with drafts in the server; a load client
with distinct prompts.

## 43. Few streams on 2B and 9B: the memory was idle a third of the step (2026-12-13)

Phase D of section 41. Raw numbers in `bench/results/v2-conveyor.txt`.

**Folding the input stage into the product is not where the time is.** `k_mmq1` runs the stage (norm, rotation,
rounding to int8) inside every block of the product that reads it, with the arithmetic of the separate kernels, so
the tokens and margins are the same. Per kind of stage: norm 0 us, copy -1.7 us each, DeltaNet output -1 us each, MLP
activation +10 us each (every block reads and activates 6,144 values). A stage costs its 3.5 us wherever it runs:
it is a chain of dependent steps (reduction, rotation levels, maximum, rounding), not a launch. The same kernel with
byte dot products (`dp4a`) instead of the tensor core gives the same sums and the same time, so the tensor core is
not what a one-stream product waits for either.

**What the step did waste: memory time.** The products read their weights from DRAM, and during the input stages,
DeltaNet and attention (466 of 1,219 us on 2B) nothing was read at all. A conveyor (`k_pf1`) now runs beside the
main chain: one small kernel per matrix on a second stream of the graph, ordered by events, touching one word per
32-byte sector so that the matrix is in the L2 cache when its product starts. It may start when the product before
the previous one has finished (a lead of one product; 0, 2, 4 and 8 are worse).

| us per step in the engine | before | now |
|---|---|---|
| 2B, 1 stream | 1,219 | 1,019 |
| 2B, 8 streams | 1,341 | 1,154 |
| 2B, 16 / 32 / 64 streams | 1,527 / 1,863 / 2,456 | 1,367 / 1,795 / 2,455 |
| 9B, 1 stream | 3,572 | 2,792 |
| 9B, 8 / 16 streams | 3,876 / 4,393 | 3,247 / 3,988 |

Through HTTP: 2B 815 to 961 tok/s for one request (TensorFold 712) and 5,921 to 6,700 for eight; 9B at 3.5 bits
274 to 361 (TensorFold 251-260) and 2,006 to 2,451. On for up to 32 streams on 2B and 16 on 9B; at 32 streams on 9B
it makes the step slower (5,428 to 5,887 us), at 64 on 2B it changes nothing.

What was learned about the conveyor: its rate follows the number of multiprocessors that read, about 30 MB/ms each,
not the threads or the loads in flight per thread; alone it moves the 0.6 GB of 2B's layers in 490 us with 170
blocks and 740 us with 32. But from about 48 blocks the main chain gets slower faster than the weights arrive
sooner. So the step is now bounded by the chain itself, about 1,020 us on 2B: products with warm weights about 400,
input stages about 300, DeltaNet and attention 126, embedding, head and pick 162.

**Where one request on 2B stands.** 1,019 us against the 430 us it takes to read the weights once. What is left is
not memory: 96 input stages of about 3 us, 96 products whose decoding costs about 4 us warm, and the head's 222 MB.
Shortening those is worth a few per cent each. The step that changes the order of magnitude is to get more than one
token out of a pass: the float file of 2B carries the model's own draft head (`mtp.*`, one attention layer and one
MLP, 60 M weights), as Qwen4's does, and the width of a pass is free (eight streams cost 13 % more than one).

Next: phase C on both models. Draft head in the engine (bf16 or coded), a pass over [known token, draft], the
DeltaNet state of the draft column kept apart so a rejected draft costs nothing to undo, exact arithmetic per
position (Qwen4's chunk path already has it; 2B's chunk path does not, section 40).

## 44. The draft head of Qwen3.5: its forward, found by what predicts (2026-12-13)

The float checkpoint of 2B carries `mtp.*` (15 tensors: `fc` 2048 x 4096, two input norms, one attention layer with
its MLP, a final norm; 60 M weights). transformers ignores those keys, so there is no reference forward.
`tools/mtp_probe.py` runs the float model on 215 tokens (a prompt and the engine's own 200-token answer), builds the
head's input in each plausible way, runs the layer with the library's own decoder-layer code and counts how often
the pick equals the token two positions ahead:

| Hidden state | `fc` input | Final norm | Right about token t+2 |
|---|---|---|---|
| after the model's final norm | [embedding of token t+1, hidden] | the head's | **79.8 %** |
| after the model's final norm | [embedding, hidden] | the model's | 79.3 % |
| before the final norm | [embedding, hidden] | the head's | 74.2 % |
| either | [hidden, embedding] | either | 0 % (it then repeats token t+1 at 70 %) |

So: `x = fc([norm_e(emb(token t+1)), norm_h(final_norm(h_t))])`, one causal attention layer over the head's own
inputs, the head's norm, the tied output layer. The model itself picks the next token of this text at 86.9 %, so one
draft is accepted about four times out of five here. A second draft from the head's own output (its layer output in
place of the hidden state) is right 40 to 43 % of the time given that the first was: two drafts in a row hold 30 %.

What a pass over [known token, one draft] is worth on 2B: 1.8 tokens for one step of two columns (1,049 us) plus the
head's layer (about 30 us warm) plus a second pass through the output layer for the draft's pick (222 MB, about
120 us): roughly 1,200 us for 1.8 tokens, 1,500 tok/s where one request gives 981 today. The text decides the
acceptance, so this must be reported per workload.

What it needs in the engine, in order: (1) two consecutive positions of one sequence in one launch with the
arithmetic of two steps (the DeltaNet kernels read the state of column 0 for column 1; attention reads column 0's
key and value); (2) the draft column's state changes kept undoable (the pending-term counters and conv history are
small; the state matrix only changes on a folding step); (3) the head: pack `mtp.*`, its own key/value cache;
(4) the server: a pass yields one or two tokens.

**The pass itself is built and exact** (`V2_PAIR` in `engine/v2.cu`). Column 1 runs the DeltaNet and attention
kernels of a step with its own inputs and position on the state column 0 leaves; everything else of the step runs
for two streams at once. No undo is needed for a rejected draft: a step never reads what the next step writes
outside the state rows (the ring slot, the pending slot and the meta parity a step writes are exactly the ones the
step after it overwrites), and a draft is not sent to the one position in eight where the kernel folds its pending
terms into the rows. 2B, 400 tokens, drafts taken from the reference and spoiled at a set rate, the host in the loop:

| Drafts right | Tokens per pass | us per pass | tok/s | Tokens |
|---|---|---|---|---|
| plain decoding | 1 | 1,018 | 983 | |
| 0 % | 1.00 | 1,196 | 836 | equal |
| 50 % | 1.43 | 1,192 | 1,203 | equal |
| 80 % | 1.71 | 1,194 | 1,430 | equal |
| 100 % | 2.00 | 1,209 | 1,650 | equal |

The drafter's own cost is not in those numbers. Two more facts about it from the probe: without its attention over
earlier positions the head is right 65 % of the time instead of 80 %, and with a context that only starts where the
answer starts it loses 3 to 8 points, so the head has to run over every position, the prompt included. And its
weights follow the float file's convention (norm weights stored minus one), so the packer adds the one back.

**The head in the engine** (`V2_MTP=1`, `tools/pack_mtp.py`, numbers in `bench/results/v2-pair-mtp.txt`). The head's
five matrices are packed as 4-bit tiles (34 MB) and run with the engine's existing kernels after every pass: the
embedding of the pick, the two norms, `fc`, the attention layer with a cache of its own, the MLP, the norm and the
shared output layer. On 2B, one sequence, greedy:

| Text | Drafts held | Tokens per pass | us per pass | tok/s | Plain decoding |
|---|---|---|---|---|---|
| chat prompt, 700 tokens | 94.7 % | 1.93 | 1,465 | 1,314 | 983 |
| free running from one token, 700 tokens | 88.1 % | 1.83 | 1,459 | 1,251 | 983 |

The tokens equal plain decoding in every run. The head costs about 265 us per pass, half of it the second trip
through the 222 MB output layer. Letting the draft be picked among the first 65,536 tokens only saves 107 us and
loses 2 to 6 points of held drafts: 1,355 and 1,325 tok/s.

Left to do, with what each is worth: the server (a pass yields one or two tokens; the acceptance has to be decided
on the device because the server launches several steps ahead); the head over the prompt as well (3 to 8 points);
drafts at folding positions (4 %); both columns' DeltaNet step in one kernel (70 us per pass); the output layer's
first 90 MB fetched while the head's layer runs (50 us); then the same for Qwen4, where a step is 5 ms and the head
is one layer of forty.

**The passes in the server** (`engine/serve.cu`, on when `<dir>/mtp.bin` exists; `SERVE_PAIR=0` turns it off). A lone
greedy request past its prompt is decoded by the engine thread with the host in the loop: one pass, read pick and
draft, next pass. As soon as another request arrives the slot goes back to the step graphs; the arithmetic per
position is the same either way. Checks: a script of five requests (a lone one, one joining it mid-way, a sampling
one, a one-token prompt) gives the same tokens with and without passes. Measured on 2B, own format:

| | Without passes | With passes |
|---|---|---|
| Engine thread, one request of 700 tokens (chat prompt) | 733 ms | 559 ms, 86.5 % of the drafts held |
| Engine thread, one request of 700 tokens (one-token prompt) | 730 ms | 559 ms, 86.7 % held |
| HTTP, one request, 256 tokens | 961 tok/s | 1,315 tok/s |
| HTTP, 8 and 32 requests | 6,700 / 17,629 | 6,699 / 17,604 (no passes run) |

The server's head starts at the first generated token (the prompt goes in by chunks, where the head does not run
yet), which is why 86.5 % hold here against 94.7 % in the engine test. Next: the head over the chunks' columns,
passes for two to four requests at once (acceptance decided on the device), and the 9B head, which needs the 9B
float checkpoint for its `mtp.*` weights.

**Qwen4, both files measured the same way** (`bench/results/q4-top1-servers.txt`). The stock build's server returns
no logprobs on this machine (`logprobs are not supported by this model or backend` for `echo`, `prompt_logprobs`
and chat `top_logprobs` alike), so KL cannot be asked of it. What can is teacher-forced top-1: the same 1,056
positions, the first p + 1 tokens as the prompt, one token at temperature 0, against the argmax of the float
model's logits.

| Server | Top-1 same as float |
|---|---|
| Slipstream, own format 4 bits (t4) | 88.3 % +- 1.2 |
| TensorFold 1.4.2, its own Qwen4 file | 94.7 % +- 0.8 |

On Qwen4 their file is the better one, by 6.4 points. Our Qwen4 pack has had no calibration; on 2B calibration on
39,445 positions moved the own format from below MLX 4-bit to above it (86.0 % against 81.3 %), so that is the
first thing to try here. The control run also found that `serve-q4` returned an empty string for a one-token
completion of white space (a chat reply's trailing white space was stripped from text completions too): fixed, and
the control then reproduced the engine's own 88.3 % exactly.

## 45. The plan split by what it costs the machine (2026-12-13)

The fan is the constraint: work that keeps a core busy for minutes, or several cores at once, waits for the night
run. GPU work is quiet (a build of under a minute, a server on one core, short runs), so it goes on now. The phases
of section 41 are unchanged; this is only the order they can be done in.

**Now, GPU and quiet.**

1. The draft head over the prompt's chunks in the 2B server, so the head has a context from the first generated
   token. Worth 3 to 8 points of held drafts, which is 86.5 % against the engine's 94.7 % today.
2. Two smaller wins inside the pass: both columns' DeltaNet step in one kernel (70 us) and the output layer's first
   90 MB fetched while the head's layer runs (50 us), out of 1,460 us per pass.
3. Passes for two to four requests at once, the acceptance decided on the device, so the server launches ahead as it
   does now.
4. Phase B for Qwen4: several positions per pass, measured as time to first token (255 ms for 50 prompt tokens).
5. Phase C for Qwen4: the same draft head there, where a step is 5 ms and the head is one layer of forty.
6. Phase F, the floor: the step is 2.8 times the bandwidth floor on 2B and 5.5 times on Qwen4.

Added after the split was written: collecting the Qwen4 calibration statistics is now quiet work too (section 46),
so it goes first of all - it is worth 6.4 points of top-1 and needs only the GPU.

Checks in this stretch run through the server's script mode (one core for a few seconds), not the HTTP load client.

**Night run, heavy or long.**

- Phase A for Qwen4: the pack itself, once the statistics are in. The statistics no longer need the float reference:
  `q4.exe --calib` (section 46) writes the integer inputs every product reads, which is hours of CPU turned into
  minutes of GPU, so collecting them belongs in the quiet list above. The pack runs at four threads.
- The 9B repack that the weight-format session has paused, and the 9B held-out quality, one variant at a time
  (about 40 GB of RAM each).
- The remaining float documents of the Qwen4 eval corpus.
- Every HTTP measurement: the whole sweep from 1 to 128 requests, the comparison against TensorFold, and the two
  load clients against the same server. The server thread and the load client each hold a core at 100 %.
- The 9B draft head, if it is wanted: it needs the 9B float checkpoint, which is not on disk (about 18 to 19 GB to
  download, the user's call).

## 46. Statistics for a pack, from the engine instead of the reference (2026-12-13)

Calibrating the Qwen4 pack the way 2B was calibrated meant running the float reference over about ten thousand
positions: five to six hours of CPU, which is exactly the load the machine's owner does not want to hear. The
engine already computes what the tiles need, though - the rotated int8 input of every product, as `emit_q` leaves
it - so `q4.exe --calib <file>` writes it out beside `--logits`, position by position, for every document of
`--docs`.

Per step it writes a position record, then for every layer the two mixer inputs, the attention or DeltaNet input,
the out input, the MoE input (which `sgu` and `egu` share), the shared expert's down input, and for each of a
stream's eight choices its expert and its down input - the router's job numbering resolved on the host, so the
reader sees choices, not jobs. About 1 MB per position and stream; three short documents took 0.48 s.

The check that matters: with `--calib` the engine runs without its graph, so the logits of the same run must not
move. They are bit-equal. Collecting the statistics for a few thousand positions is now minutes of GPU and no CPU
to speak of.

## 47. One request: 961 to 1,502 tok/s, and what now bounds it (2026-12-13)

Numbers in `bench/results/v2-one-stream.txt`. Three things were worth having, in the order they were found.

**The draft head over the prompt's chunk columns.** The server ingests a prompt in chunks, where the head did not
run, so its attention had no context from the prompt; in the engine's own test, where the prompt goes in by steps,
drafts held 94.7 % against the server's 86.5 %. The head now runs over a chunk's columns too, and only as far as
`k_attn_kv`: for a prompt position nothing but the head's key and value entry is wanted, since the head is one
layer and its output feeds nothing across positions. Finding the first bug this exposed took a while - the head's
per-column buffers were sized for the slot count, not for a chunk's 256 columns, so they were written past their
end. Held drafts: 86.5 % to 88.5 %. Not the 94.7 % of the engine test, and the reason is now measured: with the
prompt ingested by steps instead (`SERVE_PREFILL=0`) the same server holds 92.2 %. A chunked prompt leaves the
hidden states slightly different - the engine rounds the DeltaNet state at every PFB-th position - and the draft
head is more sensitive to that than the model's own next token is.

**The pass through a mapped mailbox.** A pass wrote its picks out with copy nodes and the host waited on the
stream; the step graphs have long gone in and out through one mapped mailbox with the host spinning on a sequence
number. The same for passes: 160 us of waiting per pass became 70.

**A shorter output layer for the draft.** A draft only has to be right often, and on 2B the output layer is 222 MB,
the larger half of a draft's cost. The head now picks among the first 98,304 tokens (frequent tokens have low ids):
3 points fewer drafts held, 84 us less per pass, 4 % more tokens per second.

Together: 1,502 tok/s through HTTP against 961 without drafts, and 712 for the stock build - 2.1 times.

**What bounds it now.** The step moves its weights at about 830 GB/s while the products compute. A bare pull of the
same 0.83 GB reaches 1,270 GB/s, but only when the SMs are otherwise idle: widening the conveyor from 48 blocks to
96 makes the pull 150 us faster and the step 200 us slower. It is not the launches (a step whose stages are all
skipped is 161 us for about 520 of them), and it is not the product tiling (every V2_LAYOUT, V2_TALL and V2_NO
tried lands between 998 and 1,088 us). It is the product kernel itself: with one column it is pure memory, and it
does not keep enough loads in flight to read at the rate a bare pull reaches. That is the next piece of work, and
if a product read at 1,270 GB/s the step would be about 700 us instead of 1,000 - a pass about 950 us, 1,950 tok/s.

## 48. One request on 2B is at the structure's limit, and where the 2.1 times that is left sits (2026-12-14)

`bench/results/v2-step-profile.txt` has the numbers, from Nsight Systems with `--cuda-graph-trace=node` (the
performance counters are refused to a non-administrator here, and `RmProfilingAdminOnly=0` under HKLM did not change
it, reboot included; the timeline needs no counters).

A step's 1,011 us is fully accounted for by its kernels' durations, so the graph has no gaps. The products read
their 0.61 GB at 1.27 TB/s and the output layer its 222 MB at 1.63 TB/s - the floor a bare pull reaches. 46 % of a
pass is input stages: the activation rotation 170 us, the norms 170, the DeltaNet state 126, attention 73. Each is
one or two blocks of 512 to 768 threads, so it is latency - 5.5 us to move 72 KB through a single SM - with the rest
of the card idle.

Every way of removing them that the engine already has was measured and none pays:
  * Fusing a stage into the product after it is a win per kernel (a fused product is 4.7 to 5.3 us against 4.0, and
    saves a stage of 2.4 to 5.4) but nothing in a pass: a step is max(the main stream's kernels, the conveyor's
    pull), 1,011 against 657 to 811, so a shorter main stream only moves the bound. Every V2_FUSE1 combination lands
    between 1,305 and 1,328 tok/s.
  * The norm fusion was in fact never running: mm1's shape check refuses it for `in` and `gu` with the 2B layout. A
    layout that lets it through costs 27 tok/s by itself, and the fusion then gives nothing back, because 32 blocks
    each redo the same norm.
  * The output layer in the conveyor's schedule: 1,188 us against 1,002. 222 MB do not stay in L2.
  * The output layer's shape, the conveyor's width and lead, the product tiling, V2_TALL, V2_NO: the defaults are
    the best of everything tried.

What is left, and it is honest to say it plainly: 707 us a token against a physical floor of 335 us (1.11 GB at
1.79 TB/s, 1.85 tokens a pass). The 2.1 times between them is the stages' latency, and shortening it needs the
products and the stages inside one kernel - no launch and no drain between every one of them - which is a large
build with an uncertain payoff. The levers with a clear payoff are elsewhere: fewer bytes a token (the pack's bits)
and more tokens a pass (a better draft head). A third column in a pass costs only about 100 us, the products being
shared and a stage taking one more block at the same cost, so a second draft that held 85 % would be worth 31 % -
but a second draft from the head itself would hold about 42 % and cost 105 us, which is 3 %, not worth it yet.

## 49. One kernel for the products and the stages: built, measured, answered - and what won instead

The proposal from section 48 is built and measured, not skipped. Three arrangements, each correct (the tokens were
identical every time):

| arrangement | a step |
|---|---|
| stage as one block, 768 threads (what was here) | 1,000 us |
| stage inside block 0 of the product that reads it | 1,032 us |
| stage as one block a rotation group, 512 threads each | 967 us |

The middle row is the megakernel proper: block 0 of the down product computes the activation while the other blocks
hold their first tile's weights in registers, and a one-way barrier in device memory releases them. It loses, and the
kernel times say why: the product with the stage inside it takes 11.0 us against 4.5 us for a plain one, so the stage
costs 6.5 us where it saved a 5.4 us launch. The blocks that wait have nothing to do while they wait. Their only
independent work is the first tile's loads, 72 KB, about 2 us of the stage's 5.4 - after that the stage is a chain of
dependent round trips through shared memory that no other block can help with. A grid barrier is cheap here
(0.69-0.80 us against 0.79-0.86 for a kernel boundary, measured in bench/barrier.cu), so the boundary was never the
cost. The stage's latency was, and co-locating it does not shorten it.

What does shorten it is splitting the stage itself. The activation of a 2B layer is 6,144 values, and the format's
rotation is independent inside groups of 2,048, so three blocks can each rotate their own group; only the scale and
the integer sum are shared, and those go through device memory with the same barrier. Each block leaves its group's
maximum, counts itself in, and takes the maximum over the groups once all three have arrived. The barrier waits for
its own round, never for a step number - that was the first attempt, and it deadlocks in a pass, where the second
column joins later than the first and so never reaches a target counted in steps.

The stage falls from 5.48 us to 3.84 us, 34 us a step, and the logits are bit-identical: 42 rows of 248,320 float32
from --logits, the same hash with and without. 512 threads a group is best (967 us against 978 at 256 and 992 at
128).

Over HTTP, one request: **1,548 tok/s against 1,502**, and every concurrency level gains - 6,950 / 18,033 / 26,539
against 6,700 / 17,629 / 25,876 at 8 / 32 / 64. Against TensorFold's 712, one stream is now 2.17 times.

So the answer is no: the products and the stages do not need to be in one kernel - the stages need to be wider. What
remains in the stage is the barrier, about 1.3 us of the 3.84, and it is there only because one scale covers the
whole vector. A scale a group would remove it, at the cost of three partial sums in the product's epilogue, and is
the next thing to try. The floor for one stream is unchanged at 335 us a token; we are at 646 us.

## 50. One scale a rotation group: the join removed, and the quality improved

Section 49 left a join in place: the three blocks agreed on one scale through device memory, and that wait cost 27 us
a step (967 against 940 with the groups left alone). It is not needed. A warp of the product reads one tile of 512
values, and three groups of 2,048 are four tiles each, so a warp's slice lies inside one group. The product can then
add a group's integers first and scale them with that group's own scale and sum - Sum_g (acc_g - CEN * sum_g) *
scale_g instead of (acc - CEN * sum) * scale - and each block of the stage writes its own {sum, scale} pair with
nobody to wait for.

| arrangement | a step |
|---|---|
| one block for the whole vector (before all this) | 1,008 us |
| one block a group, joining the scale | 977 us |
| one block a group, each with its own scale | 960 us |

And the finer scale is **better**, not worse: KL against the float original over 5,120 positions of held-out text
falls from 0.1007 to 0.0962, within half a standard error of the reference implementation's own 0.0970 (top-1 86.0 %
against 85.9 %, the same within noise). A group's maximum is at most the whole vector's, so its step is at most as
coarse; the gain is small because the rotation leaves little spread between groups.

Over HTTP: **1,571 tok/s at one request** (1,502 before the night), 7,099 / 18,064 / 26,309 at 8 / 32 / 64, every
level at or above where it was (the high levels were measured twice against the old build in the same session: 18,030
against 17,754 and 26,309 against 26,167). Against TensorFold's 712, one stream is now 2.21 times. The floor is
unchanged at 335 us a token; we are at 637 us.

Two things that cost hours to learn and are therefore written down:

- A stage that does not join its scale is only correct where the product reads a scale a group. Where the group form
  does not apply - more than two stream octets a block, or a slice that straddles a group - the groups must join, and
  the two decisions have to be the **same** decision. For a while they were not, and the quality measurement at 32
  columns then said KL 0.1820 against 0.1007: each group quantized with its own scale while the product applied one.
  A plausible but wrong conclusion was within reach there - "a finer scale hurts quality". It does not.
- Inside mm the parameter was shadowed by a local of the same name, so the product silently got one group while the
  stage wrote three. A parameter that means something new gets a name of its own.

## 51. The norm stage is the last one on a single SM, and the two-stage rotation that would split it (2026-12-14)

Where the step stands at one request: the products and the output layers are at the bandwidth floor and take 46 %
of a pass (408 and 192 microseconds of 1,307), the input stages take the other 46 %, and about 18 % of the whole is
graph nodes with nothing in them - a figure itself awaiting a retake on a quiet host, since a second card measures
0.40 microseconds a node against this machine's 0.8. The products cannot be made faster. The stages can, and one
of them is now the whole of the problem.

**The activation stage is already split and the norm stage is not.** `k_prep_act_g` launches `Ba * ACT_GR` blocks -
one a rotation group, from section 50 - so at one request it has as many blocks as the hidden size has groups.
`k_prep_norm` launches `grid` blocks, which is one a stream, with `H / norm_e4` threads: at one request that is a
single block of 128 to 512 threads, one SM of 170, while the step waits. It carries the RMS norm, the Hadamard
rotation and the quantization, 170 microseconds of a pass.

It cannot be split the way the activation stage was, because there is nothing to split it by. `qblock(K)` makes the
rotation span the largest power of two that divides K, capped at 4096: for H = 2048 that is the whole vector, and
for the 9B's H = 4096 likewise. One rotation, one group, one block.

**What would split it: the rotation factors.** A Hadamard transform of 2048 points is a transform of 2048 = 128 x 16
points - 128-point transforms inside each of 16 contiguous slices, then a 16-point transform across the slices, for
each of the 128 positions. The kernel already works in exactly those terms, since its levels run innermost in
registers, then by warp shuffles, then across warps through shared memory. Cutting between the shuffle levels and
the shared-memory levels puts the first group of levels in 16 blocks that need no communication, and leaves the
second group needing one exchange.

The arithmetic a split would have to beat, at one request on the 2B:

  today        one block, 2048 floats through one SM, with the norm's reduction and the quantizer's atomics
  split        16 blocks of 128 floats, then an exchange, then 16 blocks again
  it costs     one more graph node a layer (0.63 us measured on a quiet card, 24 layers = 15 us a pass)
               plus one round trip of 8 KB through global memory a layer, which at 1.27 TB/s is nanoseconds of
               bandwidth and 1 to 2 us of latency
  it saves     the shared-memory levels and the norm's reduction spread over 16 SMs instead of 1

The levels keep their order under this split - the low levels still run before the high ones - so the additions
happen in the same order and the result is bit-identical. That matters: the portable check stays usable as the test
of whether the split is right, which it would not be if the sums were reassociated.

Two things to settle before writing it, both measurements that need a quiet card and are queued behind the Qwen4
pack:
1. The NORM_TH sweep (section 47) was prepared and never run here. If 512 threads on one block already recovers
   most of the stage, the split's ceiling is lower than this section assumes. The second card is running the same
   sweep at H = 4096.
2. How much of the stage's 170 microseconds is the rotation rather than the norm and the quantizer. The split helps
   all three, but by different factors, and a stage that is mostly atomics would want a different change.

A third option exists and is worse: rotate H in several smaller groups, as INTER already is. That would split the
stage with no exchange at all, but the rotation is part of the format, so it would need every model repacked and
its quality re-measured - and section 50 found the finer grouping improves quality, so it is not obviously a loss.
It stays the fallback if the two-stage split turns out to cost more than it saves.

## 52. Qwen4, one stream over HTTP with the block drafter: what a day of it found (2026-12-14)

Raw numbers and every intermediate step are in `bench/results/q4-where-we-stand.txt`. What is worth carrying forward:

| change | one stream |
|---|---|
| the drafter wired into the server, confidence-gated width, per-width graphs | 197 -> 235-476 tok/s |
| the drafter's pass as captured graphs; state stored after the settled column | 255-519 |
| attention in blocks of keys (target), the choice among blocks not launched under the budget | 277-581, plain 235 |
| the gate's norm a block and a scale a rotation group; the drafter's attention in blocks | 303-557 (706 on a code continuation), plain 246 |

**The step was never 4.34 ms.** It was timed over 128 tokens. Over 1,024 it grew 2.2 us a position - 6.46 ms at
position 940 - because the attention walked the cache one key at a time in every thread, each load waited for. A
block of 32 keys per (key head, eight query heads) and a second kernel that adds the blocks makes it flat: 4.16 ms
at every position, and 3.95 after the gate's norm lost its second kernel. The lesson is the measurement, not the
kernel: a step time is a function of the position until it has been shown not to be (`Q4_STEPT`).

**Exactness is checked three ways on every build:** chunks of eight columns against steps (0 of 256 differ), a
drafted run against an undrafted one (identical tokens), and the reply hashes over HTTP with and without the drafter.
The last one caught a fault the first two could not see - an `else` under the wrong `if` in the server, active only
with the block log off.

**Changes that reorder a float sum move this model's marginal choices** (13 of 414 forced positions), so they are
accepted on the held-out KL, not on a signature: 0.0634 / 0.0712 / 0.0687 / 0.0649 across four float-equivalent
builds, all inside one standard error (0.010 to 0.013).

**What an extra draft column costs is at the floor already:** 0.25 ms, the bandwidth of its eight experts. The slack
is in the fixed part of a launch: about 900 stage latencies of 4.4 us. That is why sibling columns were not built (a
second candidate yields a token 9 % of the time; a column pays above 10 %), and why fusing wide, cheap stages into
their neighbours gained nothing (write-backs into the norm: 3,945 against 3,951 us) while removing a kernel that sat
on one block gained 0.19 ms.

Distance to the floor of 1,215 tok/s: 4.9 x undrafted, 1.7 to 4.0 x drafted. Next: the remaining single-block
stages of the gate and the DeltaNet side, measured stage by stage with the skip map before anything is written.

## 53. Four warps a block, the rotation spread over the card, and a dropped prompt (2026-12-14, evening)

**The instrument.** `--bench` launches each stage of a layer 400 times in a captured graph on hot caches: the
stage's own latency, no memory in it. An empty kernel is 0.53 us. A layer's stages sum to about 64 us of the 85 it
takes in the step, so three quarters of the step is stage latency.

**The finding.** A multiprocessor moves about four warps at a time. Stages laid out as a few large blocks (8 to 32
warps) ran on a handful of the 170 multiprocessors; the same work as blocks of 128 threads on many of them is up to
twice as fast. Up-and-mix 5.13 -> 2.71 us, the products 15 to 30 % shorter at four warps a block, conv 2.02 -> 1.50,
router logits 2.07 -> 1.68; the DeltaNet state went from 27 barriers to 3 with the same float sums (4.88 -> 4.41).
All of that keeps the signature: 3,418 -> 3,186 us a step.

**The rotation.** The last stages on one block were the ones that rotate and scale a whole vector. The transform
factors as H(K) = H(K / 512) x H(512); taking the upper factor first, from the input, lets K / 512 blocks of four
warps each produce one piece, and the scale becomes one a piece, applied inside the product by the warp that owns
the piece. Norm 3.99 -> 1.81 us, rounds 1.96 -> 1.30 and 3.34 -> 1.68. The floats change; held-out KL 0.0656 +-
0.0116 and 91.0 % top-1 against 0.0649 and 90.1 %. Step 2,977 us (best 2,881).

**The bug.** The drafting server dropped the first launch of a prompt it had seen before: its host-side column lists
were cleared for the next round while that launch still waited behind the state reset. One synchronization before
the lists are rewritten fixes it at no cost, and the bench script now compares the reply of every run. Earlier
hash comparisons passed because a new prompt's rows are slow to fetch, which hid the race.

**One stream over HTTP:** 313 to 326 tok/s undrafted (was 276 to 285), 360 to 799 drafted. Floor 1,215 tok/s: 3.7 x
undrafted, 1.5 to 3.4 x drafted. Next: the argmax (14.9 us on one block), the head (158 us, a coarse first stage),
the gate's down product (sixteen warps a block because its slices share a reduce), and the drafter's own kernels.

**Later the same evening: the wide launch.** `--widthmap` (every stage left out at 1 to 8 columns, in one process)
showed the router's logits at 0.92 to 1.05 ms a launch above five columns: a kernel that loaded, used and loaded
again, eight streams a block. With the loads issued ahead and about 130 blocks at every width it is 0.3. A chunk's
DeltaNet layer lost two kernels (q and k are normalized in the convolution's own blocks; the ring is written
there in a draft launch). Launch of 1 / 4 / 8 columns: 3.22 / 4.48 / 5.82 -> 3.15 / 4.28 / 5.46 ms, floats
unchanged. HTTP with the drafter: 368 to 800 tok/s (story 368, explanation 496, code 700).

**The head without its logits.** A greedy pick keeps the best row of every set of sixteen in the head's own
epilogue and takes the best of 15,520 sets: argmax 14.8 -> 5.7 us, no megabyte a column written, the same pick.
`--bench` with a drafter times a proposal's stages: five layers are 270 us hot, the head and the candidates 220.
The drafter rounds with the wide rotation and takes its candidates from the head's sets; proposing 0.88 -> 0.84 ms.
HTTP with the drafter 375 to 838 tok/s. The second column of a launch costs 0.25 ms more than the third because
with two columns the experts fill the card and the shared expert's stages stop running beside them for free.

**Programmatic launch.** Every captured graph's kernel-to-kernel edges are programmatic; every kernel waits for
the one before it and, when its grid is at most one block a multiprocessor, releases the next one at once, so the
gap between kernels is spent while work still runs. The same bits. A step 2.95 -> 2.66 ms, eight columns 5.44 ->
5.20 ms. Over HTTP 353 to 367 tok/s undrafted, 396 to 872 drafted. The drafter's round queued behind the target's
launch (+1 %); a smaller drafter vocabulary lost more guesses than it saved time (off).

**The DeltaNet state over a cluster.** A timeline (Nsight Systems) priced the step's kernels as they run; the state
was 7 us a layer on 32 blocks. Four blocks a head as a cluster, the keys split by remainder mod 4 as the partial sums
already were and the norm's tree through distributed shared memory: the same bits, 2.65 -> 2.60 ms a step, HTTP
undrafted 362 to 374 tok/s. The context's own drafter and a cost model for the block's width did not pay (off).

**The draft launch's DeltaNet state in registers.** The lazy state kernel was 25 us a layer at 8 columns. Each
thread's 32 keys of its column in registers, the next column's inputs read ahead: 11.7 us, the same bits. An 8-column
launch 5.26 -> 4.77 ms; HTTP drafted 417 to 941 tok/s (before 396 to 872).

**The drafter's head over the sets a reply needs.** The head over the 4,096 sets of sixteen rows most frequent in a
corpus plus the sets of the context's own tokens: propose 0.67 -> 0.56 ms, 3.04 tokens a launch against 3.01 with the
whole head. HTTP drafted +1.2 % in the geometric mean (435 to 974 tok/s).

**Reads before the wait.** Under programmatic launch a kernel may start while its parents still run: what their
parents wrote is complete, and only the parents' own output has to wait (every edge between kernels is programmatic,
the side stream's too). The kernels on the chain now ask for everything else first - weights, signs, the jobs, the
state, the ring's taps. The DeltaNet convolution moved into the state kernel, and the n-gram gate spread over four
blocks a column. The same bits; a step 2.60 -> 2.38 ms. Over HTTP 392 to 410 tok/s undrafted, 451 to 1,031 drafted.
The products themselves do not gain from it (their first tile early: slower), nor did fusing the gate's norm with
its down product, nor the router's choice into its logits kernel.
