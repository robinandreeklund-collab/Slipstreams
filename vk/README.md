# Slipstream in Vulkan, for the ROG Flow Z13

Qwen4-35B-A3B on the Radeon 8060S of a Ryzen AI Max+ 395, on the same weight files as the CUDA engine. It is a command
line program that takes tokens and gives tokens: one stream, a token a step, and
prompts up to 1,024 tokens a launch. There is no drafter yet. `--serve` keeps it loaded, and [serve.py](serve.py) is the chat page and an OpenAI-style API on it, with images. What is checked and what is not: the last table of [Z13-PLAN.md](../Z13-PLAN.md).

## What it needs

- A Radeon with a Vulkan 1.3 driver, subgroups of 32 and packed integer dot products. The programs use the ordinary graphics
  driver and nothing else.
- About 21 GB of graphics memory, and 12 GB of free ordinary memory for the n-gram table, which Windows maps from its file.
  On a 128 GB Z13, 64 GB set aside for graphics in AMD's driver panel is plenty.
- The weights, [raess1/Slipstream-Qwen4-35B-A3B](https://huggingface.co/raess1/Slipstream-Qwen4-35B-A3B): 30.3 GB
  without the `drafter` folder, which this engine does not use yet.

## Build

On any Windows machine with the MSVC 2022 build tools (it does not have to be the Z13):

1. [glslang](https://github.com/KhronosGroup/glslang/releases) 16.7.0 for Windows and the
   [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers/releases) 1.4.371, unpacked anywhere.
2. From the top of the repository:

```
.\vk\build.ps1 -Glslang <folder>\bin\glslang.exe -Headers <folder>\include
```

It gives `vk\q4vk.exe`, the engine, and `vk\vk-probe.exe`, the measuring program. Both stand alone.

## Run

```
hf download raess1/Slipstream-Qwen4-35B-A3B --exclude "drafter/*" --local-dir packed-q4
vk\vk-probe.exe --check
vk\q4vk.exe packed-q4 s4 --test
```

`--test` asks for the capital of Sweden in one sentence, compares the 8 tokens of the answer with the reference's and
generates on, 200 tokens in all, for the time of a step. Other options are at the top of [q4vk.cpp](q4vk.cpp); `--profile` gives the time by stage.

`--read 500,4000 --same 500 --file prompt.txt` times prompts of those lengths, taken from a file of token ids, and reads those up to 500 tokens once more a
token at a time: the state and the logits must be the same, bit for bit. `--widths 1,8,64,256,1024` are the launches to record.

`--serve` stays loaded and takes token ids on stdin, a line a request, and writes each new id as it comes; the lines are described at the top of
[q4vk.cpp](q4vk.cpp). A prompt that goes on from the last conversation is read from where it parts from it, and gives the reply a cold start gives.

Speed depends on ASUS's profile (Silent, Performance, Turbo) and on the charger. Say which when you give a number.

## Chat page, API and images

```
python tools/get_visual_q4.py qwen4-visual
python vk/serve.py --weights packed-q4 --vision qwen4-visual --vision-python <a Python with torch, Pillow and safetensors> --vision-device cuda
```

The page is at http://127.0.0.1:8212 and the API at `/v1/chat/completions`. The server itself needs only the package `regex`; without `--vision` it
reads text. User messages take PNG, JPEG or WebP as `image_url` with a `data:` URI: 16 images and 4,096 rows of 32 x 32 pixels a prompt at most, which is
two full 1080 x 1920 frames. `--vision-edge` (1920) makes larger images smaller first.

[see.py](see.py) encodes the images with `engine/vision_q4.py` in a process of its own, and the engine puts the rows in the place of the image tokens' embeddings, with the
rotary positions of `engine/q4.cu`. Keys and values stay where the token is. What was read with other images is never used again, even if the token ids are the same.
`--vision-device cuda` is also the name of a Radeon in PyTorch for ROCm; `cpu` works but is slow.

| Radeon 8060S, PyTorch 2.9.1 for ROCm 7.2.1 | |
|---|---|
| Encoding 448 x 796 (350 rows) | 2.6 s, on the processor 32 s |
| Encoding 1080 x 1920 (2,040 rows) | 9.3 s |

`python tools/see_check.py 8212` asks about pictures with known answers: numbers, order, place, colour, six random codes from 96 down to 28 pixels in a full frame, a
follow-up, and what must be refused. `--see` with `--read --same` compares the widths on a prompt with images, as it does for text.

Not compared with a reference implementation layer by layer for images; mixed-precision differences of the encoder between cards are not measured.

## The files

| | |
|---|---|
| `vk.h` | The base: device, memory by address, kernels, recorded command buffers |
| `serve.py`, `see.py` | The chat page and API, and the image encoder beside it |
| `qwen4.h` | The model: files, the recorded step, the n-gram rows |
| `shaders/mmq.comp` | The product: trellis tiles decoded and multiplied, one subgroup of 32 for 16 rows |
| `shaders/emit.comp` | What feeds a product: signs, rotation, int8 |
| `shaders/fold.glsl` | 32 sums over a subgroup's lanes at once |
| `shaders/q4_*.comp` | The other stages |
| `../tools/vk_check.py` | The product against the reference, bit for bit |

The whole step against the reference, layer by layer on the same input:

```
vk\q4vk.exe <packed> <tag> --tokens 1,2,3 --new 20 --widths 1 --hs hs.f32 --dump vk.json
python tools/q4_ref.py <original model> --q <packed> <tag> --tokens 1,2,3 --new 20 --force hs.f32 --dump ref.json
python tools/compare_q4.py ref.json vk.json
```
