# Mistral STREAM pilot · 32 experts

Keep the RC3 format for now. This CPU screening experiment uses reference
MXFP4 decoding, not the live CUDA server. No full model was converted.

## Measured results

The baseline is 32 RC3 row2 payloads of 3,203,072 bytes each, total
102,498,304 bytes. This excludes global tables. The pilot counts actual
serialized bytes including each record header, compressed E8M0 scales,
selectors, codebooks and masks where present. It excludes any future
container index, alignment, staging buffers or GPU decoding cost.

| Candidate | MB | Saved | Effective bits | Relative weight error | Relative output error | Worst expert output error |
|---|---:|---:|---:|---:|---:|---:|
| Lossless | 101.96 | 0.52% | 4.052 | 0 | 0 | 0 |
| Fixed 3.75 | 96.46 | 5.89% | 3.833 | 7.15% | 11.74% | 22.81% |
| Fixed 3.50 | 90.17 | 12.03% | 3.583 | 11.67% | 18.52% | 35.65% |
| Fixed 3.35 | 86.39 | 15.71% | 3.433 | 14.21% | 22.15% | 39.72% |
| Fixed 3.00 | 76.80 | 25.07% | 3.052 | 20.53% | 33.65% | 77.32% |
| Adaptive | 86.24 | 15.86% | 3.427 | 10.44% | 16.92% | 31.13% |
| Adaptive all | 80.74 | 21.23% | 3.208 | 14.05% | 23.03% | 48.76% |

For each expert, compute ||candidate-reference||₂ / ||reference||₂ over
both flattened matrices or the concatenated pre-routing-weight outputs
of all selected token positions. Average those ratios equally across
experts. These numbers do not estimate a percentage loss of model quality.

## Method and limitations

Eight experts at each of sublayers 6, 24, 46 and 67 were drawn from
those activated by the archived f1 through f4 prompts. Two experts per
frequency quartile using the meng routing trace. This gives 94 expert
calls, 24/29/17/24 per layer. Prompt coverage is small. This is not a
blind held-out validation set. The test replays the shortcut reader
before the mixer, checks router logits and all top-10 IDs against the
dumps and uses the reference down projection, MXFP8 activation rounding,
clamped squared ReLU and both expert matrix products. The lossless control
matched float32 weight bits and expert outputs. No GPU work was needed.

Fixed candidates use one 8-level codebook on groups of 32. The number
in the name is the nominal average index width. High squared error blocks
retain the original 4-bit values. The adaptive variant learns 16 FP16
codebooks on a deterministic weight subsample per expert. Each narrow
block selects one dictionary. Adaptive keeps the worst quarter of blocks
at 4 bits. Adaptive all narrows every block. Adaptive had lower output
error than Fixed 3.35 for all 32 sampled experts at similar byte counts.
The record format is an in-memory prototype for trusted inputs only.

Before scaling, measure a held-out end-to-end hybrid with unchanged
experts elsewhere. Compare teacher-forced logits, KL, perplexity and
task behavior. Track actual hits on replaced experts. Avoid a second
quantization back into MXFP4. No inference speed, routing drift after
perturbation, language quality or GPU savings have been established.

## Reproduction

Use the Mistral reference environment with CPU PyTorch and NumPy.
The default cache root is ~/.cache/inferensmotor. Supply --base to change
it. Input directories are mistral5-nano-release and mistral5-ref-out.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '2'
$env:CUDA_VISIBLE_DEVICES = '-1'
$python = "$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe"
& $python -B bench/test_m5_stream_pilot.py
& $python -B tools/m5_stream_pilot.py --out replay.json
```

Two complete passes produced identical JSON including 224 record hashes.
The JSON contains metrics and hashes only. Tests cover bit layout,
lossless reconstruction, adaptive selector decoding and rejected damaged
payloads or mismatched expert IDs.
