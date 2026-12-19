# Mistral 5 Nano in Slipstream: where it stands

Model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`
(95.2B parameters, 6.7B active a token; 63.3 GB in four shards; Mistral 5 Ecosystem Open-Weight License).
State of 2026-12-19. Nothing here is a speed claim: this version exists to be right.

## What is there

| Part | File | Proof |
|---|---|---|
| Tokenizer (Tekken) | `engine/tok.h`, `tools/make_tok.py` | 17,504 strings, 1,135,042 tokens, 0 mismatches against `mistral_common` 2.0.0rc1 (`tools/tok_suite.py`) |
| Chat protocol | `engine/chat_m5.h` | 3,000 conversations, 448,742 tokens, 0 mismatches; 6,581 assistant turns read back, 0 mismatches (`tools/check_chat_m5.py`) |
| Reference forward pass | `tools/m5_ref.py` | written from the published reference implementation's source; gives correct, sensible text on the real weights |
| Packer | `engine/pack_m5.py` | `m5.bin` 8,897,626,112 bytes, 1,193 tensors, 37 s; all tensors and all 14,848 experts equal the reference's decoding, 79,340 checks, 0 failed (`tools/check_pack_m5.py --all`, 706 s) |
| Engine, first forward pass | `engine/m5.cu` | see below |

The routed experts (49.6 GB, MXFP4) are not copied: the pack holds an index into the release's shards.
Not there yet: the drafter (multi-token prediction), images, contexts beyond 2,048 tokens on the real model, a server,
experts resident on the card or in host memory (this version copies the routed experts from the files for every token).

## The fixed prompts

Ids in `<packed dir>/fixed-prompts.txt`: three chat requests at reasoning effort low ("What is the capital of France?
Answer in one short sentence.", "Write a Python function that returns the n-th Fibonacci number.", "Vad heter Sveriges
huvudstad?") and the plain continuation of "The capital of France is".

Reference, greedy, CPU: " Paris. It is the largest city in France and one of the most populous" for the continuation;
the chat requests open `[THINK]` and reason correctly about the question, in terse English, also for the Swedish one.
About 8 to 10 s a token.

## Engine against reference (RTX 5090, 2026-12-19 20:15 to 20:24)

Build: `nvcc -O3 -std=c++17 -arch=sm_120 -fmad=false <flags of m5-dims.txt> -I engine -o m5.exe engine\m5.cu`, about 10 s.

| Test | Result |
|---|---|
| Tiny synthetic release (`tools/m5_tiny.py`), rounding off | 212 tensors within 1e-5, the same greedy tokens |
| Tiny, rounding on | the same greedy tokens; tensors drift apart from the second greedy step |
| Real model, rounding off (`--no-bf16 --no-act-quant --no-kv-quant`), continuation prompt, 6 + 16 tokens | 6,239 tensors within 1e-3 (typically 1e-6), the same experts chosen, 16 of 16 greedy tokens equal |
| Real model, rounding on, the four prompts | equal greedy tokens up to the first difference: 14 of 16, 34 of 48, 6 of 40, 27 of 40 |

Every one of the four differences is at a near tie: the reference's margin between its first and second choice there was
0.06, 0.18, 0.23 and 0.13 logits, and the engine's logits are 0.1 to 0.4 from the reference's at the same context.
Why: tokens 0 and 1 are bit-identical through the layers. At token 2, four of 3,072 values of the first norm land one
BF16 step away (a sum in another order than PyTorch's), and from there the roundings of the following layers flip.
That is noise at the level of the model's own rounding, not an error of arithmetic; a CPU reference in PyTorch cannot be
matched token for token with the rounding on, and neither can the published GPU kernels.

Time a token about 0.5 to 0.8 s (41 s for 28 + 48 tokens, loading included); 8.6 GB on the card at most (sampled every 5 s).

## Commands

    python -I tools/make_tok.py <release> <packed>
    python -I engine/pack_m5.py <release> <packed> --threads 2 --low-priority
    python -I tools/check_pack_m5.py <release> <packed> --all
    python -I tools/m5_ref.py --release <release> --ids <ids> --greedy 16 --keep-weights --dump <ref dir>
    m5.exe <packed> --ids <ids> --greedy 16 --dump <engine dir>
    python -I tools/compare_m5.py <ref dir> <engine dir>

## Open points of the reference

The reference is a reading of the published source, with no independent run of that source to check it against.
Settled by the runs above: the 8-bit weights are rounded at load (the stored 16-bit values are not on the grid), the
MXFP4 packing, the order of reads and writes in a block. Not settled, because an error there still gives sensible
text: whether the experts' hidden values are quantised again before the second product, a few rounding points
(residual factors, K/V cache, softmax), ties in the top-k beyond 2,048 tokens, and the drafter's input.
