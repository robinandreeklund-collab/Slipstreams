# Running Slipstream on another card

Slipstream is an inference engine written straight against the hardware: CUDA kernels, no framework in the hot
path, one CUDA graph a decode step. Every number in `bench/results/` was measured on an RTX 5090 (sm_120, 32 GB,
1,792 GB/s). This page is what another machine needs to build it, prove it computes the right thing, and measure it.

**The question worth answering on a new card is not "how many tokens a second".** The engine is bandwidth-bound: a
decode step reads the whole weight stream once, so the time is bytes divided by achieved bandwidth. The interesting
number is therefore **what fraction of the card's peak bandwidth the engine reaches**, because that is what carries
across cards - and where it falls short of the 5090's figure, the reason is a shape fitted to 170 SMs that does not
fit 28.

## The two cards, and one of them has a real obstacle

| | GeForce RTX 5060 Ti | GeForce RTX 3060 | Titan RTX |
|---|---|---|---|
| architecture | Blackwell, **sm_120** | Ampere, **sm_86** | Turing, **sm_75** |
| multiprocessors | 36 (measured) | 28 | 72 |
| memory | 8 or 16 GB, 448 GB/s | 12 GB, 360 GB/s | 24 GB, 672 GB/s |
| builds `engine/v2.cu` | yes, unchanged | yes, `-arch=sm_86` | **no** |

A 5060 Ti has run it: the logits hash and the token line match bit for bit, and one stream takes 2,471 us a step,
405 tok/s. Read `bench/results/rtx-5060-ti.txt` before measuring a new card - it says which knobs moved and which
did not, and it is the reason the question below is put the way it is.

**A 5060 is the same architecture as the card these numbers come from**, so every instruction the engine uses is
there and the build line needs no change at all - `-arch=sm_120`. It has 30 SMs against 170 and a quarter of the
bandwidth, which is exactly what makes it a useful test: the shapes are fitted to the big card, not to the
architecture. Confirm the architecture with `nvidia-smi --query-gpu=compute_cap --format=csv` before building.
Its 8 GB holds the 2B model (2.1 GB of files) with room for a long context, but **not** the 9B model, whose files
are 8.5 GB.

**A 3060 also runs the whole engine**, with `-arch=sm_86`; 12 GB holds the 2B and the 9B model both.

This was an inference for most of the project's life and is now a tested build. Until commit 414a6aa the engine did
not compile for sm_86 at all: `PDL_SYNC` emitted `griddepcontrol`, which ptxas accepts only from sm_90, and a build
of `serve.cu` for Ampere failed with 445 errors, all of them that one line. Programmatic dependent launch is an
overlap optimisation - the intrinsics wait for a predecessor the launch attribute nominated, and the stream's own
ordering already guarantees what they wait for - so below sm_90 the macro now compiles to nothing and the host turns
the attribute off, printing `[pdl] this card is sm_86: programmatic dependent launch is off (it needs sm_90)`.
Checked by building `engine/serve.cu` for **sm_86, sm_89 and sm_120**, all three, and by the 2B portable check being
unchanged on this card. What a card below sm_90 gives up is the overlap, which `bench/results/pdl.txt` measured at
1.60 against 1.21 microseconds a short kernel on a card that has it.

Caught by the chat-interface session while building a Windows binary for the site, which is the only reason anybody
tried. A claim in a table is not a build.

**One binary for three generations.** With the guard in place the engine builds as a fat binary that carries a cubin
for each architecture and picks the right one at load:

```
nvcc -O3 -std=c++17 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  -cudart static -Xcompiler /MT \
  -I engine -o slipstream-serve.exe engine/serve.cu
```

163 seconds and 26.8 MB here. `cuobjdump --list-elf` shows the sm_86, sm_89 and sm_120 cubins, the PTX for
compute_120 lets a later architecture load it, and `dumpbin /DEPENDENTS` lists **WS2_32.dll and KERNEL32.dll and
nothing else** - the static runtime means no CUDA redistributable and no Visual C++ runtime, so the whole dependency
list for whoever downloads it is a driver. It serves on this card from its sm_120 cubin, checked.

What that build does NOT establish: that the sm_86 and sm_89 cubins compute the right thing. Nobody on this project
has a card of either generation. The test is the one in this document - the portable check's logits hash, which a
second card has already reproduced bit for bit on sm_120 - and until somebody runs it on Ampere or Ada, a download
should say which architectures were built and which were run. Compiling is not running.

The dimensions are compiled in, so one binary serves one model: the 2B by default, the 9B only from a build carrying
every flag in its `dims.txt`. A single download cannot be both.

**What fits, by context and streams.** The engine prints what it holds at startup - `[memory] 1.86 GB on the card:
4096 tokens of context x 8 streams` - as the difference between the card's free memory before it allocated anything
and after, which is a figure no other process on the card can move. Add about 0.43 GB for the CUDA context the
driver sets up, which is real and which nvidia-smi counts, to get what the card must have free:

| | 1,024 | 2,048 | 4,096 | 8,192 tokens |
|---|---|---|---|---|
| 2B, 1 stream | 1.34 | 1.37 | 1.42 | 1.53 GB |
| 2B, 8 streams | 1.53 | 1.63 | 1.86 | 2.29 |
| 2B, 16 streams | 1.74 | 1.94 | 2.35 | 3.16 |
| 9B, 1 stream | 4.40 | 4.65 | 5.16 | 6.16 |

So an 8 GB card holds the 9B at one stream and 8,192 tokens with room to spare - 6.16 plus the context is about 6.6
of 8.0 - and holds the 2B at sixteen streams and 8,192 tokens four times over. A 12 GB card holds both models at
once if two processes are wanted, which is what this document claimed before anybody had measured the context
dimension at all. Nothing here is non-linear: every doubling of context costs what the one before it cost, which is
the answer to a jump of 2.44 to 4.45 GB this project published for an hour and then withdrew, having measured it
against an idle reading while another process had the card.

**The Titan RTX cannot run v2 as written**, and it is worth knowing why before spending an evening on it. The
products are integer tensor-core instructions - `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` for the quantized
matrices and `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` for the attention - and **both shapes, and bf16
itself, arrived with Ampere (sm_80)**. Turing has `mma.m8n8k16` for integers and no bf16 at all. On top of that the
engine asks for 96 KB of dynamic shared memory a block; Turing's ceiling is 64 KB. Compiling for sm_75 fails on
the first of these, and that failure is the answer, not a problem to work around in an afternoon. Measured again
after the sm_90 barrier above was removed, in case that had been the only thing in the way: `-arch=sm_75` still
gives 6,005 errors, now led by `Feature '.bf16' requires .target sm_80 or higher` and the two mma shapes. So the
engine's floor is Ampere, sm_80, and it is the tensor-core instructions that put it there rather than anything
incidental.

What to do on that machine instead:
1. Build `engine/v1.cu` (`-arch=sm_75`), the earlier stage of the engine. It reads the 4-bit MLX format out of
   `weights.bin` and uses no tensor cores, so it should run. Report its step time; it is a fair Turing number.
2. Report the sm_75 build error for v2 verbatim. It tells us exactly which instructions a Turing port would need.
3. Do **not** start porting v2 to `m8n8k16` unless asked. It touches every product kernel and the weight layout
   (the format's fragment order is written for k32), so it is a project, not a build flag.

## What to install

- An NVIDIA driver and the **CUDA toolkit, 12.0 or newer** (13.x is what the 5090 numbers were taken with). `nvcc`
  must be on the path, or `CUDA_PATH` set.
- A host compiler: on Windows the **Visual Studio Build Tools** (the C++ workload); on Linux gcc.
- **Python 3 with numpy**, only if you pack weights yourself or run the quality tools. Running the engine needs none.

## Getting a packed weight directory

The engine reads a directory of its own format, not a checkpoint of anyone else's. The 2B weights are published in
that format, so the machine only has to download them:

```
hf download raess1/Slipstream-Qwen3.5-2B --local-dir packed-2b
```

2.0 GB, and nothing else is needed to run. The format is machine-independent, so these are the same bytes every
number in `bench/results/` was measured on:

| file | what it is | 2B size |
|---|---|---|
| `weights.bin` + `manifest.txt` | norms, embedding, convolution, and the 4-bit matrices | 1.06 GB |
| `q-<tag>.bin` + `q-<tag>.txt` | the trellis-coded matrices of one tag, which is what `V2_Q` selects | 828 MB (`s3p5h`) |
| `tok.bin` | the tokenizer tables the HTTP server needs | 6 MB |
| `chead-4.bin` / `chead-2.bin` | the coarse copy of the output layer (optional, `V2_CHEAD`) | 128 / 64 MB |
| `mtp.bin` + `mtp.txt` | the draft head (optional, `V2_PAIR`) | 34 MB |
| `dims.txt` | the compile flags of a model that is not the 2B (the 2B uses the defaults) | - |

Building a directory from scratch instead - for a model that is not published, or to change the encoding - needs
both the MLX 4-bit checkpoint and the float checkpoint of the model, and GPU time for the encoder:

```
python engine/pack.py <MLX 4-bit model dir> <packed dir>          # weights.bin + manifest.txt
python tools/make_tok.py <model dir> <packed dir>                 # tok.bin
nvcc -O3 -std=c++17 -arch=sm_86 -o tools/trellis_enc.exe tools/trellis_enc.cu
python engine/pack_q.py <float model dir> <packed dir> s3p5       # q-s3p5.bin, beam search on the GPU
python tools/pack_head_coarse.py <packed dir> 4                   # chead-4.bin (optional)
```

## Building and running

Windows (PowerShell), from the repository root - note that a path holding `(x86)` must not go inside a
double-quoted PowerShell string:

```
$cmd = '"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul && "%CUDA_PATH%\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_86 -I engine -o engine\v2.exe engine\v2.cu'
cmd /c $cmd
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:PATH"
```

Linux: `nvcc -O3 -std=c++17 -arch=sm_86 -I engine -o engine/v2 engine/v2.cu`, and the same for `engine/serve.cu`.

```
v2 <packed dir> <new tokens> <streams> <token id> [id ...]
v2 <packed dir> 1 4 --docs <file of token ids> --logits <output file>
```

`V2_Q=<tag>` picks the quantized matrices (without it the engine runs the 4-bit format). A model other than the 2B
also needs the flags in its `dims.txt` on the nvcc line.

## Prove it computes the right thing, before timing anything

With the `s3p5h` tag and the packed directory copied from the 5090 machine, these two must match exactly.

```
v2 <packed dir> 1 4 --docs bench/portable-check.txt --logits ref.bin
```
3 documents, 42 rows of 248,320 float32 (41,717,760 bytes), and the SHA-256 of `ref.bin` must be

```
FBA0FC301283F65516A712893784F23C2EB357487EAA5DFDB0C84CC5034BBA5D
```

The products are integer arithmetic and the epilogue sums in a fixed order, so this is expected to be bit-identical
on any card that runs the same kernels. **If it differs, stop and report it** - that is a finding about the engine,
not about the card, and it matters more than any timing.

```
v2 <packed dir> 16 1 248045 846 198 7734 1206 4838 264 2716 6160 13 248046 198 248045 74455 198
```
must print `TOKENS 0: 248068 271 248069 271 332 7734 1206 332 369 264 2716 11 19760 88 1857 421`.

## The measurements, and how to take them

Nothing else may use the card. **The first run after a pause is 1.5 to 2.6 times slow** - a cold clock, and the
driver still placing the graph - so take the **minimum of at least three runs** of 200 steps and say so.

1. One stream, the main target: `v2 <dir> 200 1 <the 15 ids above>`, minimum of 3. Report `us/step` and `tok/s`.
2. Many streams: the same at 8, 32 and 64.
3. Over HTTP, which is the number that counts, with `engine/serve.exe` built from the same source:
   `pwsh bench\serve-bench.ps1 -Exe engine\serve.exe -Dir <dir> -Q s3p5h -Slots 64 -Levels 1,8,32,64 -Tag <card> -MaxTokens 256 -Runs 3`
   (slots must be 8..64 in steps of 8, or 96..256 in steps of 32).
4. `ENGINE_PROFILE=1` once, for the time of each stage. That is what says *where* the card differs.

What to expect - and the first card to try it showed the expectation was wrong in an interesting way. Scaling the
5090's 960 us a step by peak bandwidth predicted 3.8 ms on a 5060 Ti; it measured **2.471 ms, 1.55 times faster than
that**, reaching 75 % of its peak bandwidth where the 5090 reaches 48 %. The fraction of peak does not carry across
cards, because a step is not only bytes: a fit through both cards is about **460 us of fixed time a step** plus the
weights at some 92 % of peak. On a slow card that fixed part hides inside the reading; on a fast one it is most of
what is left to win, which is exactly where the stage profile points (the norm stage alone is 157 us of a 960 us
step). So report `ENGINE_PROFILE=1` as well as the totals: the stage times are the part that travels. Faster than that means the 5090 run is
leaving bandwidth on the table; slower means a kernel shape is wrong for the card, and step 4 says which.

## The knobs, and why they are probably wrong for your card

Every default was fitted to 170 SMs. A 3060 has 28, so the shape of each product almost certainly wants to change,
and the sweep is the main work on a new card. Each is an environment variable:

| knob | what it chooses |
|---|---|
| `V2_LAYOUT` | rows a warp and warps a block, per product - the first thing to sweep |
| `V2_NO` | output tiles a warp holds at once |
| `V2_QT` | threads a block in the quantized products |
| `V2_ACT_TH` | threads in the activation stage (values a thread = the block's width over it) |
| `V2_NORM_TH` | the same for the norm stage: 512, 256 or 128 |
| `V2_CHEAD` | the coarse output layer: 4 (two bits a weight) or 2 (one bit) - saves 95 or 159 MB a step |
| `V2_PAIR`, `V2_MTP` | the draft head: two tokens a pass when it agrees |
| `V2_BAR` | how the stages join between products |

Sweep one at a time against the one-stream step time, keep what wins by more than the run-to-run spread, and write
the result as a file in `bench/results/` named for the card.

## What to send back

A file in `bench/results/` named for the card, holding: the card, driver and CUDA version; the hash check and the
token line; the step times and tok/s at 1, 8, 32 and 64 streams, over HTTP as well; the stage profile; which knobs
you swept and what they did; and the fraction of the card's peak bandwidth the one-stream number works out to. If
something did not build, the error itself is the result - send it verbatim.
