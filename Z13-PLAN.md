# Slipstream on the ROG Flow Z13 (Ryzen AI Max+ 395, 128 GB): plan

Branch `z13`. Written 2026-12-17, and Vulkan with Qwen4 first was decided the same day. The probe
and the engine have run on a Z13: **72 tokens a second** with the second build (56 with the first), one stream, no drafter,
in Turbo on the charger ([measurement](bench/results/z13-q4-turbo-2.txt)). It reads prompts at **about 690 tokens a second** up to 2,000 tokens and 560 over 128,000
([fifth build](bench/results/z13-q4-turbo-5.txt), whose single steps are slower, 56 a second; the sixth is to mend that). The other tokens-a-second figures below are **ceilings worked out from bytes**. How to build and run: [vk/README.md](vk/README.md).

## Recommendation

1. **Vulkan compute**, with our own shaders in GLSL compiled ahead of time to SPIR-V. Not HIP.
2. **Qwen4-35B-A3B first**, brought up on the 72 MB tiny pack, then on the real weights. 2B and 9B afterwards.
3. **The same weight files.** No new format and no repacking to begin with.
4. First on the Z13, before any engine is built: a small probe that measures bandwidth, the product kernel's rate and
   the cost of a dispatch. It decides the shapes, as `bench/` did for the 5090.

## The machine

| | Value | Source |
|---|---|---|
| Processor | Ryzen AI Max+ 395, 16 cores | [ASUS][asus] |
| Graphics | Radeon 8060S, 40 compute units (2,560 lanes), gfx1151, RDNA 3.5, up to 2.9 GHz | [Chips and Cheese][cc1], [AMD][hip] |
| Memory | 128 GB LPDDR5X-8000, 256 bits: 256 GB/s in theory, shared with the processor | [ASUS][asus], [Chips and Cheese][cc1] |
| Bandwidth **measured on the test Z13** | 234 GB/s plain reads, 224-244 GB/s of weights decoded and multiplied, in the Silent profile on the charger, 222 after a minute. Turbo: the same memory (222-228, 213-238), steady for a minute | [Silent](bench/results/z13-probe-silent.txt), [Turbo](bench/results/z13-probe-turbo.txt) |
| What others reached | about 215 GB/s, **on a Framework Desktop under Linux**, not a Z13 | [lhl][lhl] |
| Cache | 32 MB Infinity Cache, filled by the graphics part only, just under 1 TB/s; 2 MB L2 (one article says 4) | [Chips and Cheese][cc2] |
| Memory for graphics under Windows | up to 96 GB dedicated, set in AMD's driver panel | [AMD][vgm] |
| The Z13 the port is tested on | 128 GB, 64 of them set aside for graphics; Vulkan 1.4, driver 26.11.2, a 74 GiB device heap | read from the machine |
| Power | reviews say 45-70 W in Performance, 60-90 W in Turbo, about 85 W sustained in Manual. ASUS gives no figure | [Hostbor][host], [Ultrabookreview][ubr] |
| Integer products | packed 4x8-bit dot product, signed and mixed, accelerated | [Vulkan report, Windows][vk] |
| Largest single allocation in Vulkan | 2 GiB | [Vulkan report, Windows][vk] |
| Cooperative matrices | the extension is there; the report does not list the sizes or types | [Vulkan report, Windows][vk] |

The clock under sustained load on battery and on the charger is unknown, and it decides how fast prompts are read. When the
test machine was read it was in ASUS's Silent profile, so every measurement has to name its profile.

Room is no constraint: the 4-bit weights, the dense part and the 4-bit n-gram table are 30 GB together.

## The ceiling

Bytes one step of one stream reads, summed from the manifest of the 4-bit pack (decimal MB):

| Part | MB | Share |
|---|---|---|
| Eight experts in each of 40 layers | 503 | 24 % |
| Other coded matrices, without the head | 812 | 38 % |
| Residual gates, up part (bf16, never coded) | 340 | 16 % |
| Output head | 254 | 12 % |
| DeltaNet state, read and written | 126 | 6 % |
| Router (bf16) | 84 | 4 % |
| **Sum** | **2,119** | |

Keys and values, the drafter and activations are not in the sum. The 1.475 "GB" floor in the README counts the coded
matrices only, and in GiB; on a machine where bandwidth is the wall, the rest has to be counted too.

| One stream, no drafter | At 256 GB/s | At 234 GB/s, measured | At 215 GB/s |
|---|---|---|---|
| 4-bit pack as it is | 121 tok/s | **110 tok/s** | 101 tok/s |
| 3.5-bit pack | | | 112 tok/s |
| Gate's up part coded in 4 bits too (about 255 MB less) | | | 115 tok/s |

The chain adds to that. A step is a chain of about 830 stages, each waiting for the one before, and the probe gives 0.5 to 0.6 us each: roughly half a
millisecond on top of the 9.1 ms the bytes take at 234 GB/s.

**With the drafter.** A pass of eight columns reads the fixed part once and the experts its columns choose between
them. How many distinct experts that is has not been counted; the table shows what it would mean at 215 GB/s, without the
drafter's own reads:

| Distinct experts a layer | Bytes a pass | 2 tokens kept | 3 kept | 4 kept |
|---|---|---|---|---|
| 8 | 2.1 GB | 203 tok/s | 304 | 406 |
| 20 | 2.9 GB | 150 | 224 | 299 |
| 32 | 3.6 GB | 118 | 178 | 237 |

So drafting matters, but less than on the 5090: there the step was far from its bandwidth, here every extra expert costs
time. The length of a draft must be chosen again for this machine.

**What AMD reached on this chip.** AMD [tuned vLLM][hyper] on Linux for an earlier model of the same shape, Qwen3.5-35B-A3B in int4, on a Ryzen AI
Max+ 395: from 111 to 304 tokens a second with 15 requests at once, and from 31 to 73 for a single one, both with the model's own draft heads
(two tokens a draft) and rewritten kernels for the experts. Another model, system and bit width, so a landmark and not a comparison. Two things carry over: drafting is
the largest single gain there (+71 % at 15 requests), and the experts' product is the kernel worth most work.

**Reading prompts.** A launch wide enough to touch every expert reads the whole model, 17.6 GB or 82 ms, so a launch
should hold thousands of tokens. The arithmetic limit, if every lane did one packed dot product a clock and nothing
else, is about 11,000 tok/s at 2.9 GHz and 7,800 at 2.0. Decoding the weights, attention and the DeltaNet come out of
that; expect a good deal less.

**Does decoding the trellis tiles fit?** A step holds 3.1 billion weights. At a guessed 16 to 24 lane cycles for four
weights, that is 1.7 to 3.7 ms between 2.9 and 2.0 GHz, against 9.9 ms for the memory. Our shader measured about 19 on an RDNA 2
part (`bench/results/vk-desktop-radeon.txt`). **On the Z13 it fits**: the product runs at the speed of plain reads, and from
the cache at 386 (`t4`) and 414 GB/s (`t3p5`), in Silent. Four vectors at once cost almost nothing more (222),
eight a third (163). Turbo leaves the memory as it is and lifts the arithmetic by a quarter: eight vectors then run at 217.

**The other models.** Every weight is read for every token in 2B (1.11 GB loaded) and 9B (4.07 GB). 9B therefore has a
ceiling near 50 tok/s without a drafter, and that is the reason to start with the mixture of experts: it is the larger
model and still reads half as much.

## Why Vulkan

| | Vulkan compute | HIP on Windows |
|---|---|---|
| Support on this part | the ordinary AMD driver, Vulkan 1.4 | AMD lists gfx1151 for HIP SDK 7.2 on Windows, runtime and SDK |
| What the user installs | nothing beyond the driver | runtime libraries shipped along, tied to a version |
| Can be checked without the Z13 | yes: the same shader binaries run on an RTX 5090 and on the Radeon in a desktop Ryzen, with AMD's own driver and compiler | the gfx1151 code cannot run on either |
| A fixed chain of hundreds of kernels | one command buffer, recorded once and submitted every step: the counterpart of our CUDA graph | hipGraph; we found no statement of its support on Windows APUs |
| Work decided on the device (which experts) | indirect dispatch | the grid is laid out for the most jobs |
| Reuse of our kernel source | rewritten in GLSL | much could be kept, but not the tensor-core, cluster and launch parts, which is where the speed is |
| Close to the hardware | no pointers to registers or assembler; the driver's compiler decides | inline assembler, all instructions |

HIP works on this part under Windows; one project reports a model running [there][strata]. The last row is its real
advantage. If the probe shows the driver's compiler making a poor product kernel that we cannot repair, HIP for that
one kernel is the fallback. The weight format, checks and host code are the same either way.

Linux is not needed, but the same program should run there.

## What is shared and what is new

| Part | |
|---|---|
| `engine/tok.h`, `json.h`, `chat_q4.h`, `net.h`, `ui/` | Shared unchanged: plain C++ |
| Weight files, `q4-dense.bin`, `tok.bin`, `dims.txt`, n-gram table | Shared unchanged |
| `engine/serve_q4.cu` | The protocol, slots and conversation cache carry over. It includes `q4.cu` directly, so the engine behind it needs an interface. Proposed to the session that owns `engine/` rather than changed here |
| `engine/q4.cu` and its parts | Rewritten: about fifteen kernels for one stream and prompts, not the eighty variants that were tuned for the 5090 |
| `tools/q4_ref.py` | Shared: the reference for every kernel |

Where CUDA carries the speed today, and what replaces it:

| On the 5090 | On the Z13 |
|---|---|
| Trellis tiles decoded into `mma` registers; a tile is cut for a warp of 32 lanes | Same tiles, subgroup size pinned to 32. `t4` and `t3p5` values stay below 128, so a signed packed dot product takes them as they are. `t3` goes up to 255 and needs the mixed form |
| Tensor cores, 8 columns an instruction | Packed dot products. One stream has one column, where a matrix instruction has nothing to win. For prompts, cooperative matrices are worth a measurement |
| Programmatic launch, 0.8 us a kernel | No counterpart. Fewer and larger kernels, barriers only where data crosses; the cost of one is measured first |
| Clusters and 170 multiprocessors | 40 compute units: simpler grids |
| N-gram rows mailed from host memory | Host and graphics share the memory: the 16 rows are written where the shader reads them |
| Loading through pinned buffers | Read from disk straight into mapped buffers, one or more a layer because of the 2 GiB limit |
| 96 MB L2 | 32 MB Infinity Cache. One layer's DeltaNet state is 2 MB, all thirty are 63 MB, so it does not stay there between steps |

Two savings matter here and hardly on the 5090: the gates' up part in 4 bits (12 % of the bytes) and a shorter
head. Both change the arithmetic, so both need a quality measurement and belong after a correct engine.

## Steps, and how each is checked

| | Step | Done when | Where |
|---|---|---|---|
| 0 | Probe: bandwidth, product kernel on real tiles, dispatch and barrier cost, sustained clock | Numbers in `bench/results/z13-*.txt` | Z13 |
| 1 | Vulkan base: device, buffers, loader, recorded step | Files on the device equal the files on disk | Any |
| 2 | Product kernel for `t4` and `t3p5` | Integer sums equal `engine/qformat.py` exactly | Desktop Radeon, 5090 |
| 3 | All stages, tiny pack | Layer by layer against `q4_ref.py --force`, same tokens | Same |
| 4 | Real weights | Same tokens as the reference on its prompts; residual difference at the level the CUDA engine has | Same, then Z13 |
| 5 | Prompts in wide launches | Same tokens as one position a step | Same |
| 6 | Speed | Each change measured on a Z13, with the bytes and share of bandwidth stated | Z13 |
| 7 | Server and chat page | The reply over HTTP equals the engine's | Z13 |
| 8 | Drafter, then sampling, 2B and 9B | Same text with and without drafts | Z13 |

Float rounding differs between makers of graphics parts, so the bar is the reference's tokens and the layer-by-layer
difference, not the CUDA engine's bits. The integer sums must be exact.

## Needed

- **To build:** MSVC 2022 build tools, glslang 16.7.0 (12.7 MB) and the Vulkan headers 1.4.371 (3.5 MB), both from Khronos on
  GitHub, and `vk/build.ps1`. The whole Vulkan SDK (278 MB) is not needed.
- **On the Z13:** for step 0 one program of 0.3 MB, `vk-probe.exe`, and no installation. From step 4 the weights, about 30 GB with
  the n-gram table.

## Verified, and waiting

| Verified | Waiting |
|---|---|
| Byte counts, from the manifest | Tokens a second under sustained load, and on battery |
| Z13: the rotation and the product kernel give plain C++'s answers on random tiles, `t4` and `t3p5` | Z13: the sixth build: the one-token step |
| Z13, Silent and Turbo: bandwidth, the product's rate, the cost of a dispatch, a minute under load | Z13: the same on battery |
| Desktop Radeon: the product kernel against the reference on the packed matrices, bit for bit (`tools/vk_check.py`) | `t3p5` on real weights |
| Z13: the engine on the real weights: the reference's answer, 72 tok/s in Turbo, 68 in Silent | |
| Desktop Radeon: the whole step on both test models (512 wide with 8 layers; the real widths with 4): the reference's 40 tokens, the same experts in every layer | Distinct experts among drafted columns |
| Desktop Radeon: the real weights, 35 tokens of prompt and 24 generated: the reference's tokens ([details](bench/results/vk-desktop-radeon-q4.txt)) | |
| Desktop Radeon: prompts in launches of 8 to 256 tokens leave the same state and logits as a token a launch, bit for bit, up to 9,000 tokens on both test models ([details](bench/results/vk-desktop-radeon-wide.txt)) | |
| Z13: the real weights, prompts of 500 and 2,500 tokens in launches of 1 to 1,024, and a conversation continued with `--serve`: the same state and logits, bit for bit | Long prompts against the reference itself on the real weights |
| The sparse attention's choice of blocks, on the test models (their budget is 8 tokens) | |

[hyper]: https://rocm.blogs.amd.com/software-tools-optimization/hyperloom-radeon/README.html
[asus]: https://rog.asus.com/laptops/rog-flow/rog-flow-z13-2025/spec
[cc1]: https://old.chipsandcheese.com/?p=37385
[cc2]: https://old.chipsandcheese.com/?p=37437
[lhl]: https://raw.githubusercontent.com/lhl/strix-halo-testing/main/llm-bench/README.md
[vgm]: https://www.amd.com/en/blogs/2025/amd-ryzen-ai-max-upgraded-run-up-to-128-billion-parameter-llms-lm-studio.html
[host]: https://hostbor.com/asus-rog-flow-z13-2025-review/
[ubr]: https://www.ultrabookreview.com/70442-amd-strix-halo-laptops/
[vk]: https://vulkan.gpuinfo.org/displayreport.php?id=39163
[hip]: https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html
[strata]: https://github.com/Niko1221/Strata/pull/919
