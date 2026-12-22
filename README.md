# Slipstream

Slipstream runs language models on a single NVIDIA GPU using handwritten CUDA kernels and CUDA graphs. It serves streaming text through a local HTTP API with OpenAI-compatible completion and chat endpoints.

The main target is a 32 GB GeForce RTX 5090. Qwen4 supports continuous batching and reuses conversation state. Mistral 5 Nano runs a 95.2B-parameter model on the same card by keeping most routed experts in host memory.

**Research project · Windows · NVIDIA CUDA**

[Quick start](#quick-start) · [Supported models](#supported-models) · [Performance](#performance) · [Mistral development](#mistral-development-snapshot) · [Build from source](#build-from-source) · [Design and validation](#design-and-validation)

## Supported models

The table describes `main` at [9d55d0d](https://github.com/robinandreeklund-collab/Slipstreams/tree/9d55d0de2e361de24427fa9d77e323b966ac2a1b). For the experimental Mistral UI, attention kernels and cache, see the [development snapshot](#mistral-development-snapshot).

| Model | Weight format | Serving capabilities |
| --- | --- | --- |
| Qwen3.5-2B | Slipstream 3–4-bit or MLX 4-bit | Continuous batching, streaming, sampling, conversation state reuse in Slipstream format, MTP drafting for a lone greedy request |
| Qwen3.5-9B | Slipstream 3–4-bit or MLX 4-bit | Continuous batching, streaming, sampling, conversation state reuse in Slipstream format |
| Qwen4-35B-A3B | Slipstream 4-bit, with embedding data in host memory | Continuous batching, streaming, sampling, DFlash2 block drafting, long conversation state reuse, reasoning and tool calls |
| Mistral 5 Nano (95.2B, 6.7B active) | Release-format weights, with routed experts split between VRAM and host memory | Experimental text server, streaming, sampling, reasoning and tool calls, optional MTP and copy-based drafting. Requests are processed sequentially. |

All four models have been run using real checkpoints. Current model support is text-only. Mistral rereads the complete prompt for each request on `main`.

The Qwen3.5 server's 2B build has also been compiled for Ampere and Ada (sm_86 and sm_89). Execution has been checked on Blackwell (RTX 5090 and RTX 5060 Ti). Build the Mistral server for `sm_120a`. See [running on another card](RUNNING-ON-ANOTHER-CARD.md) for portability checks and VRAM measurements.

## Quick start

### Qwen3.5-2B on Windows

The [2B packed weights](https://huggingface.co/raess1/Slipstream-Qwen3.5-2B) are available on Hugging Face (about 2 GB on disk). Download them with the Hugging Face CLI.

```powershell
hf download raess1/Slipstream-Qwen3.5-2B --local-dir weights
```

With a prebuilt Windows package or a server built as described below, run the server from the directory containing the executable and `ui/`.

```powershell
$env:V2_Q = "s3p5h"
$env:ENGINE_CTX = "4096"
.\serve.exe weights 8 8212
```

From a source checkout, use `.\engine\serve.exe` instead. The Windows package also includes a `start.bat` launcher. Allow about 3 GB of free VRAM for this configuration.

Open [http://127.0.0.1:8212/](http://127.0.0.1:8212/) for the chat interface. For compatible clients set the API base URL to `http://127.0.0.1:8212/v1`. The available model name is reported by `GET /v1/models`.

The Qwen servers provide a browser chat interface that streams answers, exposes sampling settings, and reports time to first token and generation speed from both the server and browser clocks. The UI exposes reasoning controls and Qwen4 tool interactions. The [UI documentation](ui/README.md) covers its features and the optional model-switching launcher.

The Mistral server on `main` is API-only and defaults to port 8213. To check a running server, use its port in this PowerShell example.

```powershell
$base = 'http://127.0.0.1:8212'
Invoke-RestMethod "$base/health"
$model = (Invoke-RestMethod "$base/v1/models").data[0].id
$body = @{
    model = $model
    messages = @(@{ role = 'user'; content = 'What is the capital of Sweden?' })
    max_tokens = 512
    temperature = 0
} | ConvertTo-Json -Depth 5
Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body $body
```

The servers also expose `GET /v1/info` and `POST /v1/completions`. Set `stream` to `true` in a client that reads server-sent events.

### Local MCP tools

The chat can connect to multiple local MCP servers over Streamable HTTP. Open **Settings → Local MCP servers**
and review each proposed call before it runs. The [quick demo](ui/README.md#local-mcp-tools) includes
a read-only inventory server and instructions for Qwen4 and Mistral 5.

Native clients can use [HTTP and stdio servers together](engine/MCP.md#run-http-and-stdio-together).
The optional engine endpoint supports up to eight configured servers and up to eight tool calls per request.
Set `mcp_max_calls` above the default of one for parallel lookups or dependent calls.
It is disabled by default.

## Performance

All figures below are measured on one RTX 5090 under Windows 11. Throughput means generated tokens per second. TTFT is time to first token. Numbers from different models or test workloads should be interpreted in the context of their individual measurement conditions.

### Dense Qwen models

Aggregate HTTP throughput with Slipstream's calibrated 3.5-bit format, measured using [`bench/loadgen.cpp`](bench/loadgen.cpp) with greedy decoding.

| Model | 1 request | 8 requests | 32 requests | 64 requests |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | 1,621 | 7,099 | 18,064 | 26,309 |
| Qwen3.5-9B | 361 | 2,451 | 5,753 | 8,891 |

The 2B single-request result uses MTP speculative decoding on predictable text. With drafting disabled (`SERVE_PAIR=0`), the same workload measured 961 tok/s. Recorded chat answers measured 1,435–1,534 tok/s. Sampling disables the lone-request pair pass. The 9B figures do not rely on an MTP drafter.

### Qwen4-35B-A3B

HTTP results from 2026-12-21 (commit `63f06f7`), median of three runs. Each request uses a different short prompt, with 256 generated tokens, greedy decoding, 16 slots and a 2,048-token context. The 4-bit matrices occupy 17.3 GB.

| Concurrent requests | Without drafter | With DFlash2 | TTFT with DFlash2 |
| ---: | ---: | ---: | ---: |
| 1 | 466 | 873 | 5.2 ms |
| 2 | 762 | 1,139 | 9.2 ms |
| 4 | 1,169 | 1,553 | 9.8 ms |
| 8 | 1,746 | 2,133 | 11.3 ms |
| 16 | 2,404 | 2,891 | 18.9 ms |

Speculative decoding verifies predicted tokens against the target model. In single-request greedy tests with longer replies (best of four, 2026-12-19), rates ranged from 631 tok/s for a story to 1,417 tok/s for a code continuation, depending on how many predictions were accepted.

**Conversation reuse.** The Qwen4 server can keep a conversation's existing model state for later turns. With DFlash2, eight slots and `ENGINE_LONG=262144`, the team measured median HTTP TTFT across six conversations.

| Existing conversation | Cold read | Next turn with state retained |
| ---: | ---: | ---: |
| 51,000 tokens | 1.58 s | 15.1 ms |
| 130,000 tokens | 4.26 s | 15.1 ms |
| 260,000 tokens | 9.46 s | 18.1 ms |

These measurements compare cold and retained conversation state on the same setup. Retained state depends on available memory, slots and matching conversation content.

### Mistral 5 Nano

Mistral's 63.3 GB checkpoint is larger than the GPU's memory. Slipstream keeps approximately 49.6 GB of routed expert weights in page-locked host memory and places as many experts as possible on the GPU. Experts are moved as needed. The generated packed directory is approximately 9 GB and retains references into the original checkpoint shards.

Single-request HTTP results with `--spec`, from commit `4585967` (2026-12-21), at stock GPU clocks. Each decode result is the median of three runs that produced the same text.

| Workload | Generated tokens | Decode rate |
| --- | ---: | ---: |
| Conversation, temperature 0.6 | 1,200 | 178.5 tok/s |
| Prose, temperature 0.6 | 1,200 | 185.2 tok/s |
| Structured text, greedy | 6,640 | 251.6 tok/s |

| Prompt length | TTFT (one run each) |
| ---: | ---: |
| 1,304 tokens | 0.50 s |
| 4,425 tokens | 0.54 s |
| 15,064 tokens | 0.96 s |
| 31,744 tokens | 1.98 s |

Peak total VRAM use during these measurements was 30,537 MiB, including other programs. The test machine has 128 GB of system RAM.

The engine uses the checkpoint's MXFP4 routed experts directly. The packer also precomputes the release's FP8 linear-weight rounding. At startup, the engine converts BF16 weights in the GDP mixers and output head to int8 by default. The release's BF16 values can be used via `--gdp-bf16 --head-bf16`.

See [MISTRAL5.md](MISTRAL5.md) for the model revision, validation, prefill and decode measurements, and complete development history.

### Quantization fidelity

The calibrated Slipstream format was evaluated against the floating-point checkpoint on held-out text. Lower KL divergence and higher top-1 agreement indicate closer output distributions. These metrics measure next-token distribution fidelity.

| Model | Slipstream format | KL divergence | Top-1 agreement | MLX 4-bit KL |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-2B | 3.5 bits | 0.096 | 86.0% | 0.178 |
| Qwen3.5-9B | 3.5 bits | 0.188 | 84.2% | 0.249 |
| Qwen4-35B-A3B | 4 bits | 0.065 | 91% | — |

The Qwen3.5 comparison uses 5,120 held-out positions per model. The reported effective bit rates describe the matrix codes. Embeddings, scales and remaining tensors add to the model's total footprint.

The [benchmark directory](bench/results/) contains raw measurements and historical experiments. For the complete measurement tables above, additional latency figures, benchmark methodology, and the settings used, see the [detailed README at 9d55d0d](https://github.com/robinandreeklund-collab/Slipstreams/blob/9d55d0de2e361de24427fa9d77e323b966ac2a1b/README.md). Draft acceptance, context size, prompt length, concurrent expert choices and GPU memory pressure all affect the observed rates.

## Mistral development snapshot

**[Development branch](https://github.com/robinandreeklund-collab/Slipstreams/tree/codex/mistral-next) · 2026-12-21.** The development server can serve the chat UI, reuse prompt state for a single trusted user and test two concurrent requests in a separate, non-speculative mode. The default is still one active request.

Two experimental CUDA kernels speed up attention over long contexts. One visits selected scores through a bitmap. The other groups the selected values while preserving the original summation order. We compared both kernels together against the same development build with both disabled.

| Prompt | Generated tokens | Mean HTTP time, baseline | Both kernels enabled |
|---|---:|---:|---:|
| 11,760 tokens, exact repeat | 192 | 1,581 ms | 1,409 ms |
| 32,368 tokens, exact repeat | 192 | 1,713 ms | 1,482 ms |
| 32,368 tokens, fresh prompt | 96 | 3,063 ms | 2,994 ms |

One RTX 5090, one HTTP stream, adaptive MTP, 21 GB expert cache, four server starts per suite in A/B/B/A order. The repeat rows cover six cache hits per setting and prompt. The fresh row covers two requests per setting. The two suites matched on response text, output token IDs and initial logit checksums across 84 requests. The repeat test reused identical inputs. Adding a new turn changes the input.

Fresh prompts still spend most of their time reading the input. At 32,368 tokens, the first streamed data took about 2.11 seconds with either setting. An optional prompt reader setting, `M5_GQ_FIT=1`, uses wider groups only when they fit the existing memory budget. It is separate from the attention measurements above.

To try the two attention kernels, build the Mistral server from `codex/mistral-next` using the [source instructions](#build-from-source). From the repository root, use the following launch command in place of the standard one.

```powershell
$env:M5_UI_DIR = (Resolve-Path .\ui).Path
$env:ENGINE_CTX = "8192"
.\engine\serve-m5.exe packed-m5 8213 --spec --soft-bits --mix-group
```

Open [the local chat](http://127.0.0.1:8213/). Set `ENGINE_CTX` to `32800` before launch to accommodate the 32k workload if memory permits. Prompt caching is off by default. Only enable it for a single trusted user because cached state is shared across requests. The two-slot experiment requires a separate launch with `ENGINE_CTX` at most 2048, `--slots 2 --no-long-read` and no `--spec`. Add `--batch-slots` to batch live decode rows.

See the [profiling notes](https://github.com/robinandreeklund-collab/Slipstreams/blob/codex/mistral-next/bench/m5_profiling.md), [cache settings](https://github.com/robinandreeklund-collab/Slipstreams/blob/codex/mistral-next/bench/m5_cache.md) and [end-to-end measurements](https://github.com/robinandreeklund-collab/Slipstreams/blob/codex/mistral-next/bench/m5_e2e.md).

## Image input

Qwen4-35B-A3B and Mistral 5 Nano now have an optional [native CUDA vision build](engine/VISION.md) for Windows. The server can encode images in-process without Python. A PyTorch reference launcher is also available. Attach PNG, JPEG or WebP images in the shared chat or use inline OpenAI-style `image_url` parts. This experimental path needs the original vision weights and one server slot. The ordinary text builds remain text-only.

## Build from source

Builds and benchmark measurements in this document use Windows, Visual Studio 2022 C++ Build Tools, and CUDA 13.5. For source builds, start in a Visual Studio Developer PowerShell (with `cl.exe` available), at the repository root. Packing requires Python and NumPy. Mistral's packer and pack checker also require PyTorch. The Qwen trellis encoder requires the CUDA toolkit and GPU.

Replace the paths in the examples with the locations of your downloaded checkpoints and packed directories. The engines compile model-specific dimensions into the executable.

### Qwen3.5

Build the server and run it using the published 2B pack.

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -I engine -o engine/serve.exe engine/serve.cu
$env:V2_Q = "s3p5h"
$env:ENGINE_CTX = "4096"
.\engine\serve.exe weights 8 8212
```

For another Qwen3.5 checkpoint (for example 9B), first prepare the MLX 4-bit weights and tokenizer. The optional second pack adds trellis-coded matrices from the float checkpoint.

```powershell
python engine/pack.py path/to/mlx-model packed
python tools/make_tok.py path/to/model packed

nvcc -O3 -std=c++17 -arch=sm_120 -o tools/trellis_enc.exe tools/trellis_enc.cu
python engine/pack_q.py path/to/float-model packed t3p5
```

Compile using the dimension flags written by the packer.

```powershell
$dims = (Get-Content packed/dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -arch=sm_120 @dims -I engine -o engine/serve.exe engine/serve.cu
$env:V2_Q = "t3p5"
.\engine\serve.exe packed 8 8212
```

Omit the `V2_Q` environment variable to use the packed MLX matrices. The plain `pack_q.py` encoder does not apply the calibration used in the published benchmark packs. The 2B MTP draft head can be packed separately using [`tools/pack_mtp.py`](tools/pack_mtp.py).

### Qwen4-35B-A3B

Prepare a Qwen4 float checkpoint and the matching DFlash2 checkpoint. The server requires the drafter's dimension flags at compile time. This example packs and enables the 4-bit drafter at runtime.

```powershell
nvcc -O3 -std=c++17 -arch=sm_120 -o tools/trellis_enc.exe tools/trellis_enc.cu
python engine/pack_q4.py path/to/qwen4 packed-q4 t4
python tools/make_tok.py path/to/qwen4 packed-q4
python tools/pack_dflash.py path/to/dflash2 packed-drafter t4

$dims = (Get-Content packed-q4/dims.txt -TotalCount 1) -split '\s+'
$draftDims = (Get-Content packed-drafter/dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -arch=sm_120 @dims @draftDims -I engine -o engine/serve-q4.exe engine/serve_q4.cu

$env:ENGINE_CTX = "2048"
$env:ENGINE_DRAFTER = "packed-drafter"
.\engine\serve-q4.exe packed-q4 t4 8 8212
```

The 41 GB n-gram embedding table remains in the original checkpoint files and is accessed from the host. Keep those files at their original paths. The encoder can resume after the last complete matrix. The example uses its ordinary, uncalibrated `t4` pack. The published performance and quantization measurements use a calibrated pack.

The following settings control runtime behavior.

- `ENGINE_CTX` controls the context per ordinary slot (default 2,048).
- `ENGINE_LONG` gives the first slot a larger context, subject to available memory.
- `ENGINE_DRAFTER` enables block drafting. Remove it for plain decoding.
- `ENGINE_TOOLDRAFT` can select an additional weight set trained on tool calls. The [released tools drafter](https://github.com/robinandreeklund-collab/Slipstreams/releases/tag/drafter-tools-1) and [training scripts](tools/drafter/) are available.
- `ENGINE_RESERVE` and `ENGINE_BRIEF` affect reasoning behavior for limited reply budgets and can change the generated text. Set both to 0 to disable these policies.

For a request with tools, Qwen4 can use a separate set of DFlash2 weights. Without that set, a tool request running alone can use the model's multi-token prediction (MTP) head if its files are available. The [server implementation](engine/serve_q4.cu) also handles transitions when another request arrives.

See the [detailed Qwen4 build and tuning reference](https://github.com/robinandreeklund-collab/Slipstreams/blob/9d55d0de2e361de24427fa9d77e323b966ac2a1b/README.md#build-and-run) for scheduling, drafting, context and memory controls.

### Mistral 5 Nano

The validated checkpoint is [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`.

```powershell
python -I tools/make_tok.py path/to/release packed-m5
python -I engine/pack_m5.py path/to/release packed-m5
python -I tools/check_pack_m5.py path/to/release packed-m5 --all

$dims = (Get-Content packed-m5/m5-dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -gencode "arch=compute_120a,code=sm_120a" -fmad=false -DM5_FLOAT_SUMS @dims -I engine -o engine/serve-m5.exe -lws2_32 engine/serve_m5.cu

$env:ENGINE_CTX = "8192"
.\engine\serve-m5.exe packed-m5 8213 --spec
```

Mistral's packer runs on the CPU. Keep the original release shards at the paths used during packing. Use `--spec` to enable MTP and copy-based speculation. `--long-read` controls the minimum prompt length for wide prefill (384 by default), and `--no-long-read` selects token-based reading.

By default the server processes one request at a time, queues concurrent requests and disables cross-request prompt reuse. The [optional prompt cache](bench/m5_cache.md) is for a private single-user server. It retains state across requests without session isolation. Wide prompt reading uses a different floating-point summation order and can change individual token choices, within the measured variability of the reference implementation.

The server leaves a 2,600 MB VRAM margin by default, configurable via `ENGINE_MEMFLOOR`. Less VRAM means fewer resident experts and potentially much lower speed, while other programs consuming VRAM after startup may cause Windows to move GPU allocations to host memory. Context length also consumes memory. More tests and build flags are documented in [MISTRAL5.md](MISTRAL5.md).

#### Optional expert cache for limited VRAM

For single-stream Mistral text generation, add `-DM5_REUSE_EXPERIMENT` to the server build above. In the server process, set `$env:M5_DECODE_BONUS = "116"` and run with `--spec`. This favors frequently used experts during generation. The counter resets for each response. Remove the variable and restart to restore normal eviction. Keep the default policy when most active experts fit in VRAM.

The [multi-turn benchmark](bench/m5_e2e.md#svensk-flerturschatt-mot-main) used 6.5 GB of expert storage within a 16 GB total budget on an RTX 5090. The setting `--expert-cache-gb 6.5` limits expert storage only. Leave room for the rest of the model, context, and other applications. The two Swedish conversations completed 8.5% sooner in aggregate, with most of the gain coming from long JSON responses. Physical 16 GB cards remain untested.

## Design and validation

- **Decode and prefill.** CUDA graphs reduce kernel launch overhead. Qwen servers continuously batch requests and share matrix reads across them. In Qwen4, requests routed to the same expert share its weights, while different expert routes increase the memory traffic.
- **Weight layout.** Slipstream applies a signed block Hadamard rotation, row scaling and trellis coding, storing 16 × 512 tiles. The matrix kernels decode values into integer tensor-core registers without materializing a decompressed floating-point matrix. Activations use the corresponding rotation and int8 quantization.
- **Specialization.** Qwen4 implements the model's residual mixing, gated DeltaNet, sparse attention and learned routing, with its large n-gram table in host memory. Mistral uses a separate execution engine with GPU expert residency and host-backed transfers.
- **Validation.** Qwen engines have been checked against independent reference forward passes, including layer activations and output token comparisons. The Qwen4 batch test compared 40 streams with isolated runs and obtained identical tokens. Tokenizer checks compared over one million tokens each for Qwen3.5, Qwen4 and Mistral with zero mismatches.
- **Mistral reference.** Validation compares the engine with a reference implementation and accounts for differences caused by floating-point accumulation order. The pack-check suite verifies all tensors and routed experts against the release's decoding.

The project's full technical and experimental history is recorded in [ANALYSIS-AND-MVP-PLAN.md](ANALYSIS-AND-MVP-PLAN.md), [MISTRAL5.md](MISTRAL5.md) and [bench/results](bench/results/).

## Repository guide

| Path | Purpose |
| --- | --- |
| [engine/v2.cu](engine/v2.cu), [engine/serve.cu](engine/serve.cu) | Qwen3.5 engine and HTTP server |
| [engine/q4.cu](engine/q4.cu), [engine/serve_q4.cu](engine/serve_q4.cu) | Qwen4 engine and HTTP server |
| [engine/m5.cu](engine/m5.cu), [engine/serve_m5.cu](engine/serve_m5.cu) | Mistral engine and HTTP server |
| [engine/qformat.py](engine/qformat.py), [engine/](engine/) | Weight format, packers and CUDA kernels |
| [ref/](ref/), [tools/](tools/) | Reference forward passes, tokenizer, chat, quality and correctness tools |
| [bench/](bench/), [bench/results/](bench/results/) | Microbenchmarks, HTTP load generator and measurement records |
| [ui/](ui/) | Local browser chat and model-switching tools |
| [RUNNING-ON-ANOTHER-CARD.md](RUNNING-ON-ANOTHER-CARD.md) | Build, validation and performance guidance for other GPUs |

## Attribution and model licenses

The Slipstream weight format uses the trellis codes from [FITQ](https://github.com/Morrowmake/fitq) (`t3p5` and `t4`, Apache-2.0) and the Hadamard rotation approach from [QTIP](https://arxiv.org/abs/2406.11235) (NeurIPS 2024). The kernel-oriented tile container and row-packing search are developed in Slipstream.

Model weights remain subject to the licenses of their original checkpoints. The Mistral checkpoint documented here is released under the Mistral 5 Ecosystem Open-Weight License. The FITQ attribution applies to the reused code. The published repository currently has no top-level license file.
