# Local image input for Qwen4 and Mistral 5 Nano

This experimental Windows path runs the original vision transformer and projector alongside the packed CUDA language engine. It answers questions about still images. It does not generate images. No external model service is used.

## Native CUDA build on Windows

The native path requires the matching original BF16 checkpoint shards, their safetensors index and the packed language model. It runs in the server process without Python, PyTorch or a separate encoder service. It uses Windows Imaging Component (WIC), cuBLAS and the CUDA runtime. Use a Visual Studio developer PowerShell with NVCC and the CUDA DLLs on PATH. The examples target an RTX 5090. Run one server at a time. Native Qwen4 supports one to four slots with images. Use one slot for Mistral.

Compile the shared encoder once from the repository root.

```powershell
nvcc -std=c++17 -arch=sm_120 -O3 -c engine/vision_native.cu -o engine/vision_native.obj
$vision = @("-DSLIPSTREAM_VISION", "-DSLIPSTREAM_NATIVE_VISION", "engine/vision_native.obj", "-lcublas", "-lole32", "-lwindowscodecs", "-lws2_32")
$env:ENGINE_CTX = "4096"
$env:SLIP_VISION_CACHE_MIB = "0"
```

For Qwen4-35B-A3B, substitute the actual tag of the text pack.

```powershell
$dims = (Get-Content packed-q4/dims.txt -TotalCount 1) -split '\s+'
$draftDims = (Get-Content packed-drafter/dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -arch=sm_120 @dims @draftDims -I engine -o engine/native-q4.exe engine/serve_q4.cu @vision
$env:SLIP_VISION_WEIGHTS = (Resolve-Path path/to/qwen4).Path
& engine/native-q4.exe packed-q4 t4 1 8212
```

For Mistral 5 Nano, start with a small expert cache if memory is constrained.

```powershell
$dims = (Get-Content packed-m5/m5-dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -gencode "arch=compute_120a,code=sm_120a" -fmad=false -DM5_FLOAT_SUMS @dims -I engine -o engine/native-m5.exe engine/serve_m5.cu @vision
$env:SLIP_VISION_WEIGHTS = (Resolve-Path path/to/release).Path
$env:M5_UI_DIR = (Resolve-Path ui).Path
& engine/native-m5.exe packed-m5 8213 --use-fixed --spec --expert-cache-gb 4.5 --vision-batch-max 256 --vision-tail --vision-side
```

- Vision initializes on the first image. Set `SLIP_VISION_WEIGHTS` to a trusted local checkpoint directory before launch. The fixed architectures match the two checkpoints above. An incompatible checkpoint can fail on the first request.
- The default streams BF16 tensors from memory-mapped shards and computes in FP32. Set `SLIP_VISION_CACHE_MIB=4096` before launch to reuse up to 4096 MiB of BF16 weights on the GPU. This budget excludes activations, cuBLAS, CUDA allocator overhead and the language engine. Leave headroom. It does not impose a total VRAM cap.
- The native encoder keeps the four most recent inline image strings and projected rows in host memory for chat history. Set `SLIP_VISION_NO_CACHE=1` to disable this independently of the GPU weight cache.
- Native preprocessing defaults to a 448-pixel thumbnail edge. For Qwen4 screenshots, set `SLIP_VISION_EDGE=1920` (range 448�1920). WebP requires the Windows WebP codec or an explicit absolute path to a trusted libwebp DLL in `SLIP_VISION_WEBP_DLL`. Codec rounding and resizing can differ from Pillow, especially for JPEG and transparency.
- To compare native projections against the optional FP32 PyTorch reference below, build the test probe and run it with each original checkpoint. This tests deterministic PNG fixtures before language generation. It does not require the server.

```powershell
nvcc -std=c++17 tools/vision_parity.cpp engine/vision_native.obj -lcublas -lole32 -lwindowscodecs -o engine/parity.exe
python tools/vision_parity.py engine/parity.exe q4 path/to/qwen4
python tools/vision_parity.py engine/parity.exe m5 path/to/release
```

### Four Qwen4 slots with screenshots

Set these variables in the same shell after building the native Qwen4 binary and setting `SLIP_VISION_WEIGHTS` as shown above. Substitute your actual model directories and pack tag.

```powershell
$env:ENGINE_CTX = "32768"
$env:ENGINE_DRAFTER = (Resolve-Path packed-drafter).Path
$env:ENGINE_LANES = "4"
$env:ENGINE_MTP = "0"
$env:ENGINE_TOOLMTP = "0"
$env:SLIP_VISION_EDGE = "1920"
$env:SLIP_VISION_CACHE_MIB = "0"
& engine/native-q4.exe packed-q4 s4 4 8212
```

The encoder processes one new image at a time. Each conversation has its own projected rows and spatial positions. Image requests bypass drafting and prompt snapshots. Text-only requests can still use DFlash. Reusing a slot for text clears its image layout. At 1920 � 1080 a screenshot consumes 2040 projected rows. The encoder divides attention into query tiles to keep score storage within 256 MiB.

Run `python tools/see_check.py 8212` and `python tools/check_q4_slots.py 8212` from a second shell with Pillow installed.

### Experimental BF16 linear layers

Set `$env:SLIP_VISION_BF16 = "1"` before launching a native server to test mixed-precision image encoding. Leave it unset or use `"0"` for FP32. The option feeds packed BF16 checkpoint matrices directly to cuBLAS and rounds input activations to BF16 for each linear layer. Accumulation, outputs, bias, attention and residual arithmetic remain FP32. This differs from running the entire PyTorch encoder in BF16. The language engine is unchanged.

Run the parity probe above with `--report-bf16` to validate FP32 and then measure mixed-precision drift against the same reference. FP32 always uses the original strict tolerance. The additional diagnostic checks shapes and finite output and reports relative L2 distance without certifying mixed-precision equivalence. Across four synthetic PNGs, distances were 0.021–0.041 for Qwen4 and 0.025–0.136 for Mistral. Use the default FP32 path for fidelity-sensitive work.

Median encoder milliseconds on the RTX 5090 for the 448 x 336 patterned fixture with projected-result reuse disabled. Each weight budget used fresh processes in FP32, BF16, BF16, FP32 order, three measured calls per process after warm-up. These numbers exclude language prefill and generation.

| Encoder | BF16 weight cache | FP32 | Mixed |
| --- | ---: | ---: | ---: |
| Qwen4 | 0 MiB | 74.3 | 64.9 |
| Qwen4 | 4096 MiB | 26.9 | 17.6 |
| Mistral 5 Nano | 0 MiB | 243.7 | 206.0 |
| Mistral 5 Nano | 4096 MiB | 69.8 | 31.5 |

With mixed precision, Mistral passed the 14 HTTP checks and 15 varied streams in both memory profiles. The smaller profile used 256-position image batches and peaked at 12760 MiB including the desktop. Qwen4 passed 28 of 29 checks. The 448-pixel OCR case still produced 633 for 683, as in native FP32. The BF16 Python launcher answered that fixture correctly. The mixed mode remains opt-in.

## Optional Python reference build and launch

Follow the [text build instructions](../README.md#build-from-source) to prepare the packs. Keep the matching original checkpoints including the model index, configuration, processor files and visual shards. A text pack alone cannot process images.

Use a Python 3.12 environment with PyTorch, NumPy and Pillow. Qwen4 also needs safetensors. Mistral needs OpenCV (opencv-python-headless is sufficient). Use a CUDA-enabled PyTorch build for `--device cuda`. The default `--device cpu` keeps visual processing off the GPU. Both options still require CUDA for the language engine.

From the repository root in a Visual Studio developer PowerShell with NVCC, build the server for the selected model with `-DSLIPSTREAM_VISION`. The examples use RTX 5090 build flags. Choose one server at a time and use exactly one slot. Substitute the original checkpoint directories and the tag used by your text pack.

### Qwen4-35B-A3B

```powershell
$dims = (Get-Content packed-q4/dims.txt -TotalCount 1) -split '\s+'
$draftDims = (Get-Content packed-drafter/dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -arch=sm_120 -DSLIPSTREAM_VISION @dims @draftDims -I engine -o engine/vision-q4.exe engine/serve_q4.cu
$env:ENGINE_CTX = "4096"
python engine/vision_server.py --family q4 --weights path/to/qwen4 --device cuda -- engine/vision-q4.exe packed-q4 t4 1 8212
```

Open [local Qwen chat](http://127.0.0.1:8212/). Text-only requests can still use the configured drafter. Image prompts use chunked prefill when enabled and preserve the original token IDs for the n-gram embedding. The image rows replace the image pad embeddings. Temporal, height and width rotary positions advance independently from physical KV offsets.

### Mistral 5 Nano

```powershell
$dims = (Get-Content packed-m5/m5-dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -gencode "arch=compute_120a,code=sm_120a" -fmad=false -DM5_FLOAT_SUMS -DSLIPSTREAM_VISION @dims -I engine -o engine/vision-m5.exe -lws2_32 engine/serve_m5.cu
$env:ENGINE_CTX = "4096"
$env:M5_UI_DIR = (Resolve-Path ui).Path
python engine/vision_server.py --family m5 --weights path/to/release --device cuda -- engine/vision-m5.exe packed-m5 8213 --spec --expert-cache-gb 14
```

Open [local Mistral chat](http://127.0.0.1:8213/). The example leaves space for the separate vision encoder on a 32 GB card. The 14 GB setting is for expert weights alone. Image rows use token 10 with row separators 12 and a final 13. Only the image rows replace the language embedding. These requests skip the long reader and speculative generation.

## Language prefill and follow-up questions

Qwen4 uses the existing mixed prompt reader for image inputs when chunking is enabled and the prompt fits the context. Both narrow and wide kernels use the physical column for KV storage and the merged image layout for rotary positions. Set `SLIP_VISION_STEPWISE=1` to return to single-column reading. Image requests never draft or use text-only snapshots.

Mistral can reuse one visual prompt on the single-slot server. Enable the existing checkpoint buffers before launching with `--spec`:

```powershell
$env:M5_REPEAT_CACHE = "1"
$env:M5_APPEND_CACHE = "1"
$env:M5_PREFIX_ANCHOR = "1"
$env:ENGINE_STAMPS = "1"
```

The repeat cache can restore the full prompt and its first-token logits. Prefix anchors can restore an earlier batch boundary for an edited question when the image precedes the edited text. Both require equal projected rows, image geometry and positions. Prefix restore additionally checks token IDs through the boundary and the cold batch schedule. A text request evicts the visual state. Changing or adding an image forces a fresh read. Requests longer than the indexer's top-k threshold bypass visual reuse. Image generation steps still run without speculative decoding. Set `SLIP_VISION_NO_REUSE=1` to bypass Mistral visual state reuse while keeping the encoder cache. `SLIP_VISION_NO_CACHE=1` disables both native projected-result caching and visual state reuse. With the Python launcher use both `--no-cache` and `SLIP_VISION_NO_REUSE=1` to disable both layers.

Run `python tools/vision_latency.py 8212` against a fresh server, substituting the actual port. It reports milliseconds to the first streamed text or reasoning delta, first nonblank answer content and stream completion. The first request warms up the encoder. Each subsequent triplet uses a new solid color, repeats the same request and edits the question with the image fixed. The next color uses identical image dimensions and the original question. Use the server's `ENGINE_STAMPS=1` log to separate template processing (including image encoding) from the language engine. Mistral logs the number of restored tokens in `cached=`.

## API and tests

The launcher starts the executable directly and passes two anonymous pipe handles to it. Check `GET /v1/info` for `"vision": true`. The server and launcher must be kept together. Without the launcher, images are refused. Use the paperclip, drag and drop, or paste in chat. The browser stores attachment data in IndexedDB for conversation history. Use New to clear that history.

Send inline PNG, JPEG or WebP data in a user message to `POST /v1/chat/completions`. Example using Python:

```python
import base64, json, urllib.request
from pathlib import Path
url = "data:image/png;base64," + base64.b64encode(Path("sample.png").read_bytes()).decode()
parts = [{"type": "image_url", "image_url": {"url": url}},
         {"type": "text", "text": "Describe the contents of this image."}]
data = {"messages": [{"role": "user", "content": parts}], "max_tokens": 512,
        "temperature": 0, "reasoning_effort": "low"}
req = urllib.request.Request("http://127.0.0.1:8212/v1/chat/completions",
                             json.dumps(data).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

- Up to four images including previous turns, 4 MiB each, 12 MiB total, 16 million pixels per image, at most 32:1 aspect ratio. Remote URLs, local paths and animations are rejected. The separate managed MCP endpoint has its own smaller request limit.
- Inputs are thumbnailed to a maximum edge of 448 pixels before model preprocessing. In the Python launcher, adjust with `--edge` (224–896). The total limit is 1024 projected rows plus the normal context limit. Small details can be lost when resizing.
- Text-only prefix caches and drafting are bypassed for image requests. The Python encoder retains up to four projected results in memory by content hash. Use `--no-cache` to disable this. No image bytes are written by the encoder. Encoding is synchronous on the server's request path and can delay other clients. This mode is intended for one trusted local user.
- Run `python tools/vision_check.py 8212 --ocr` or substitute the Mistral port. The optional digits check uses the Windows Arial font. Run `python -m unittest discover -s ui -p test_vision_chat.py` for an independent Chrome UI test with a simulated engine.

The GPU smoke suite on one RTX 5090 verified solid colors, square-canvas shapes, ordered pairs, two large printed numbers, streaming and a follow-up, text before and after images, and invalid input handling on both models. An earlier Qwen4 test identified a circle on a rectangular canvas as an oval. These small fixtures do not establish general OCR, document or photo accuracy.

## Original encoder validation on one RTX 5090 (before chunked image prefill)

For each family, four PNG fixtures (solid, patterned, transparent 32:1 and portrait) were compared with the FP32 PyTorch reference. Maximum relative L2 error was 0.000013 for Qwen4 and 0.000047 for Mistral. The ordinary Python CUDA launcher uses BF16 and its outputs can differ more. These checks cover projections, not generated answer equivalence.

The encoder-only benchmark decoded a 448 by 336 patterned PNG three times with projected-result reuse disabled after a separate warm-up image. Median wall time in milliseconds includes preprocessing and returning host rows. The CUDA path uses FP32 arithmetic with BF16 checkpoint weights. The Python baseline uses its usual CUDA precision.

| Encoder | Python CUDA | Native streaming weights | Native 4096 MiB weight budget |
| --- | ---: | ---: | ---: |
| Qwen4 | 409 | 76 | 25 |
| Mistral 5 Nano | 1272 | 241 | 69 |

The HTTP test used a single local slot, context 4096, Qwen4 with DFlash configured for text, and Mistral with fixed weights and speculation configured for text. Image requests bypass drafting. Each configuration ran the same `vision_check.py --ocr` sequence once. The warm median covers the seven non-streaming image questions after the first image, including a two-image request. Times include complete responses. Peak sampled GPU usage includes the desktop and other applications. These are small, sequential smoke runs with different server starts, not throughput or tail-latency estimates.

| Configuration | First valid image (ms) | Warm median (ms) | Sampled peak (MiB) |
| --- | ---: | ---: | ---: |
| Qwen4 Python | 1092 | 822 | 25181 |
| Qwen4 native, 4096 MiB vision budget | 695 | 380 | 25633 |
| Mistral Python, 14 GB experts | 2887 | 2036 | 22241 |
| Mistral native, 14 GB experts, 4096 MiB vision budget | 2013 | 694 | 25371 |
| Mistral native, 4.5 GB experts, streamed vision weights | 2249 | 1063 | 12769 |

The smaller Mistral profile was monitored against 16384 MiB on the same RTX 5090. It has not been validated on a physical 16 GB device. The tested Qwen4 language pack exceeds that budget.

## Streaming latency after language prefill changes

One RTX 5090, context 4096, single slot, fresh server per run. The baseline was commit `d7c71e5`. The two standard profiles kept up to 4096 MiB of visual weights on the card. Mistral used 14 GB of experts, or 4.5 GB with streamed visual weights for the smaller profile. Both Mistral profiles enabled the repeat, append and anchor options. Qwen4 had DFlash attached for text. The table shows median milliseconds to the first nonblank answer content for three colors per cell after one warm-up, measured from the HTTP client. Each new image was followed by an exact repeat and a changed question. These small fixtures test specific paths. They cannot establish general latency or accuracy.

| Model and size | New image before / after | Exact repeat before / after | Edited question before / after |
| --- | ---: | ---: | ---: |
| Qwen4 256 x 256 | 330 / 122 | 315 / 106 | 341 / 129 |
| Qwen4 448 x 448 | 602 / 142 | 582 / 114 | 591 / 136 |
| Mistral 256 x 256 | 636 / 644 | 589 / 112 | 655 / 657 |
| Mistral 448 x 448 | 1027 / 1027 | 944 / 116 | 960 / 259 |
| Mistral low VRAM 256 x 256 | n/a / 1023 | n/a / 217 | n/a / 869 |
| Mistral low VRAM 448 x 448 | n/a / 1646 | n/a / 212 | n/a / 539 |

For Qwen4 on new 448-pixel inputs, the median server engine stage fell from 501 to 32 ms. For Mistral, every color change restored zero tokens. Exact repeats restored all 138 or 300 prompt tokens. Edited 448-pixel requests restored 256 tokens. Edited 256-pixel inputs had no complete compatible batch inside the image prefix, so the engine reread them. New Mistral images still require a full prompt read.

### Independent image batch size

For Mistral, `--vision-batch-max 256` allows up to 256 prompt positions per batch only while reading an image request. The alternative is `128`. Omitting the option inherits `--batch-max` (default 128). The engine allocates scratch buffers for the larger of the two limits at startup. The visual prefix cache checks the same batch schedule as the image reader. The text reader and speculative decoder keep their own settings.

On the RTX 5090 with 4.5 GB of expert storage, streamed image weights and a 4096-token context, four fresh servers ran in order 128, 256, 256, 128. Each ran `tools/vision_latency.py` followed by `tools/vision_check.py --ocr` without timing instrumentation. For new 448 x 448 solid images (300 prompt tokens), median time to visible content across six requests per setting fell from 1665 to 1517 ms. The two 128 runs had medians of 1664 and 1665 ms, the two 256 runs 1518 and 1512 ms. Peak sampled total GPU usage increased from 12631 to 12744 MiB. A separate instrumented comparison using the global batch limit measured median expert payloads of 34.83 and 27.59 GB. The 138-token inputs never enter a 256-position batch. These measurements do not establish an advantage on arbitrary photographs or a physical 16 GB card.

With 14 GB of expert storage and a 4096 MiB vision weight cache, the same 448-pixel test measured 1044 ms at 128 and 1055 ms at 256 (three requests each). Keep the default for this profile. All six runs passed the stream and HTTP checks, including text controls before and after the image questions.

#### Mixed image validation

Run `python tools/vision_latency.py 8213 --varied` with Windows Arial installed. This suite checks streamed text before and after the image sequence, a warm-up, colored shapes on grid backgrounds, three printed numbers, three two-image prompts and the same pairs in reverse order. A wrong answer fails the suite even when later cases succeed. Reversed pairs exercise the encoder cache while requiring a fresh language read because image order changes.

On the same RTX 5090, all 90 Mistral checks passed across six fresh server runs. Values below are medians to first visible answer content in milliseconds. Each low-memory setting has six samples per column in 128/256/256/128 run order. Each 14 GB setting has three samples per column in 128/256 order. All fixtures are synthetic 448 x 448 PNGs except the warm-up.

| Expert storage | Visual limit | Shapes | Digits | Two fresh images | Reversed pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4.5 GB | 128 | 1816 | 1813 | 3353 | 2852 |
| 4.5 GB | 256 | 1617 | 1601 | 2960 | 2447 |
| 14 GB | 128 | 1218 | 1253 | 2241 | 2066 |
| 14 GB | 256 | 1176 | 1167 | 2388 | 2220 |

The smaller profile peaked at 12759 MiB with the wider batch. Its example uses 256. The 14 GB profile keeps 128 because two-image requests became slower at 256. The engine default is unchanged.

Qwen4 limitation on this suite: the 448 x 448 Arial fixture containing 683 was read as 633 with both native prefill modes and with the FP32 Python reference. The BF16 Python launcher read it correctly. All other cases passed in these runs. This difference merits precision testing before changing encoder arithmetic. It does not show that BF16 is generally more accurate.

#### Experimental single-batch visual suffix

Add `--vision-tail` to try processing the last 33–63 image-prompt positions as one batch when the normal memory, attention and context limits permit it. This avoids rereading experts for a series of smaller launches. The same schedule is used for prefix validation. Irregular widths bypass CUDA graph capture to avoid retaining a separate graph for each width. Text requests keep the normal schedule.

On the RTX 5090, a 300-token request in the smaller profile used 256 + 44 positions instead of 256 + 32 + 8 + 4. In a diagnostic pass the median estimated expert payload for new 448-pixel solid images fell from 27.59 to 25.35 GB. On an edited question reusing 256 tokens it fell from 11.46 to 9.58 GB. With 14 GB of experts and a 128-position ceiling the new-image payload increased from 14.67 to 15.03 GB, so the option is off by default.

For a correctness check, enable `M5_LOGIT_CHECK=1` with `--spec`. The server prints the same first-token logits checksum for comparison on both text and image paths. Run `tools/vision_latency.py` and `tools/vision_check.py --ocr` sequentially against each fresh server and compare the `prefill-logits` values in request order. All 31 accepted requests had matching checksums across five runs (both profiles with and without the option, plus the smaller profile with the option and `SLIP_VISION_NO_REUSE=1`). The two rejected requests per run never reached the model. This check covers the tested prompts only.

Four separate uninstrumented runs of the 448-pixel portion of the streaming test used off/on/on/off order with 4.5 GB of experts, 256-position visual batches and streamed vision weights. Median time to visible content across six requests per condition changed from 1525 to 1489 ms for new images and from 567 to 540 ms for edited questions. Exact repeats, which skip prefill, measured 218 and 222 ms. The differences are modest and may vary with the workload.

#### Overlap visual prefill with expert transfers

The optional Mistral server switch `--vision-side` extends the existing routed-expert side stream to uncaptured visual batches of at least 64 positions within the attention top-k window. With `--vision-tail`, the side stream also handles merged final batches of 33 to 63 positions. It requires the GPU-managed expert path with side batching enabled. The main stream computes attention or GDP and the shared expert, then waits for the routed result before combining the outputs. The two streams use separate quantization buffers. Text scheduling, graph-captured widths and the number of experts selected are unchanged.

Four diagnostic runs compared the option on and off in both profiles. All 31 accepted requests per run had matching first-token logits checksums. The two invalid requests were rejected in each run. For new 448-pixel solid images, the median instrumented prefill time fell from 1007 to 919 ms with 4.5 GB of experts, and from 797 to 733 ms with 14 GB. Estimated payload stayed at 25.35 and 14.67 GB respectively. The benefit came from overlapping work.

The separate client measurements below use the same RTX 5090, fresh servers, FP32 vision, context 4096 and no profiling flags. Each cell reports median milliseconds to the first nonblank answer over six requests. Each run warmed up with a yellow image, then used three fresh colors at each size and three fresh pairs from the varied suite. The 4.5 GB profile used streamed visual weights, 256-position batches and `--vision-tail` in off/on/on/off order for `--vision-side`. The 14 GB profile used a 4096 MiB vision cache and 128-position batches without tail merging, in on/off/off/on order.

| Expert storage | 256 x 256 off / on | 448 x 448 off / on | Two 448 x 448 images off / on |
| --- | ---: | ---: | ---: |
| 4.5 GB | 1031 / 996 | 1497 / 1406 | 2943 / 2783 |
| 14 GB | 648 / 609 | 1042 / 974 | 2226 / 2050 |

Peak sampled GPU usage with overlap in the smaller profile was 12757 MiB including the desktop. These are short synthetic tests on a 32 GB GPU, not measurements on a 16 GB device.

The table above predates overlap for merged tails. A follow-up isolated that change with both switches enabled in both profiles. Each variant used two fresh servers and six samples per case after warmup, with the same batch sizes and vision caches as above. The smaller profile ran old/new/new/old and the larger one ran the reverse order. Median milliseconds to first visible text for 448 x 448 inputs were as follows.

| Expert storage | New image before / after | Changed question before / after | Exact repeat before / after |
| --- | ---: | ---: | ---: |
| 4.5 GB | 1411.8 / 1402.5 | 538.1 / 523.5 | 218.3 / 215.2 |
| 14 GB | 976.4 / 964.0 | 239.5 / 233.7 | 123.3 / 126.0 |

Exact repeats skip the merged batch. Small differences there illustrate timing noise. In four separate diagnostic runs, all 31 accepted prompts produced matching first-token logit checksums across both versions and profiles. The change left the estimated median expert payload for new images at 25.35 GB and 15.03 GB respectively.

### Profiling Mistral expert transfers

For a diagnostic run, set `ENGINE_STAMPS=1` and `M5_TIME_FORKS=1` before launch, add `--fetch-stats` to the server command and run `tools/vision_latency.py`. Each image request logs separate `image-prefill` and `image-decode` records to stderr. Match them by request ID to the server's `e2e` record. `read` is measured in milliseconds. Profiling synchronizes the stream at phase boundaries and adds device timestamps. Use ordinary runs to compare user-visible latency.

- `fetch_bytes` estimates expert payload from card-managed and host-managed fetch counts. It excludes other PCIe traffic.
- `serial_fetch_ns` covers inline GPU fetches, including wide prefill batches. `fork_fetch_ns` covers the fetches scheduled on the side stream. The latter can overlap useful work. `exposed_ns` estimates an upper bound on the removable side-stream wait if all other durations stay fixed.
- The two layer counts are counts of timed invocations. Timing counters require `M5_TIME_FORKS=1`. Discard runs with nonzero `bad`. Zero expert transfers on an exact cache hit are expected.
