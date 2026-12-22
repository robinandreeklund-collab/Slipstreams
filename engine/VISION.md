# Local image input for Qwen4 and Mistral 5 Nano

This experimental Windows path runs the original vision transformer and projector alongside the packed CUDA language engine. It answers questions about still images. It does not generate images. No external model service is used.

## Build and launch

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

Open [local Qwen chat](http://127.0.0.1:8212/). Text-only requests can still use the configured drafter. Image prompts use single-column prefill and preserve the original token IDs for the n-gram embedding. The image rows replace the image pad embeddings. Temporal, height and width rotary positions advance independently from physical KV offsets.

### Mistral 5 Nano

```powershell
$dims = (Get-Content packed-m5/m5-dims.txt -TotalCount 1) -split '\s+'
nvcc -O3 -std=c++17 -gencode "arch=compute_120a,code=sm_120a" -fmad=false -DM5_FLOAT_SUMS -DSLIPSTREAM_VISION @dims -I engine -o engine/vision-m5.exe -lws2_32 engine/serve_m5.cu
$env:ENGINE_CTX = "4096"
$env:M5_UI_DIR = (Resolve-Path ui).Path
python engine/vision_server.py --family m5 --weights path/to/release --device cuda -- engine/vision-m5.exe packed-m5 8213 --spec --expert-cache-gb 14
```

Open [local Mistral chat](http://127.0.0.1:8213/). The example leaves space for the separate vision encoder on a 32 GB card. The 14 GB setting is for expert weights alone. Image rows use token 10 with row separators 12 and a final 13. Only the image rows replace the language embedding. These requests skip the long reader and speculative generation.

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
- Inputs are thumbnailed to a maximum edge of 448 pixels before model preprocessing. Adjust with `--edge` (224–896). The total limit is 1024 projected rows plus the normal context limit. Small details can be lost when resizing.
- Text-only prefix caches and drafting are bypassed for image requests. The encoder retains up to four projected results in memory by content hash. Use `--no-cache` to disable this. No image bytes are written by the encoder. Encoding is synchronous on the server's request path and can delay other clients. This mode is intended for one trusted local user.
- Run `python tools/vision_check.py 8212 --ocr` or substitute the Mistral port. The optional digits check uses the Windows Arial font. Run `python -m unittest discover -s ui -p test_vision_chat.py` for an independent Chrome UI test with a simulated engine.

The GPU smoke suite on one RTX 5090 verified solid colors, square-canvas shapes, ordered pairs, two large printed numbers, streaming and a follow-up, text before and after images, and invalid input handling on both models. An earlier Qwen4 test identified a circle on a rectangular canvas as an oval. These small fixtures do not establish general OCR, document or photo accuracy.
