# Mistral STREAM last-layer screening

This is a CPU reference test using frozen earlier layers. It selects the
32 most frequent experts from a separate meng routing trace at sublayer
67. Only 23 were used in the archived f1 through f4 replay. These experts
are a different sample from the four-layer weight pilot. Unselected
experts use the release weights. The test replays the weighted sum in
expert order, routed normalization, up projection, stream write, both
remaining GDP and dense blocks, and the 262144-way output head.

The four prompts and 144 forced continuation tokens cover 229 positions.
There were 288 selected expert calls at 134 positions. Only 81 next-token
labels within the prompts contribute to the perplexity column. Repeated
prompt prefixes are included. Greedy continuations are excluded from
that column because their labels came from the model.

| Format | Mean KL, nats | KL on hits | Top-1 changes / 229 | Prompt perplexity change |
|---|---:|---:|---:|---:|
| Lossless | 0 | 0 | 0 | 0 |
| Fixed 3.75 | 0.000328 | 0.000472 | 0 | +2.03% |
| Fixed 3.35 | 0.000473 | 0.000675 | 2 | +3.32% |
| Adaptive | 0.000374 | 0.000524 | 1 | +0.96% |
| Adaptive all | 0.000394 | 0.000541 | 2 | +1.05% |

Perplexity change is exp(mean NLL candidate minus mean NLL reference)
minus one. KL uses the full reference distribution as the first argument.
The first screen does not clear the proposed 0.5% perplexity threshold.
The prompt sample is too small for a model-wide decision.

## Controls and scope

Comparisons above use weights decoded through the same local reference
and identical input states. The lossless control matched all hidden
states and logits exactly. Head recomputation from the saved final
states matched saved logits to a maximum absolute error of 0.0000124.
The original archived downstream blocks did not replay bit-for-bit.
Running the current tail from saved layer 67 gave KL 0.0000337 and one
changed top choice relative to the archived states. Reconstructing the
original expert layer versus using saved layer 67 in the same tail
gave KL 0.000000191 and zero changed top choices. Do not compare the
lossy replay directly with historical logits. A new single-sequence
dump must match the reconstructed and archived states exactly.

This last routed layer cannot measure downstream routing changes.
Earlier-layer perturbations, novel documents, task tests, server
correctness and GPU performance still need separate evaluation.
No global quality or speed conclusion follows from this sample.

## Commands

Use the CPU environment in m5_stream_pilot.md.

```powershell
& $python -B bench/test_m5_stream_suffix.py
& $python -B tools/m5_stream_suffix.py --out replay.json
```

For a new sequence, encode UTF-8 text with the release Tekkenizer,
strip outer whitespace, use BOS and omit EOS. Store comma-separated
token IDs at .stream-lab/sv/ids.txt. Use a fresh directory per run.

```powershell
$release = "$HOME/.cache/inferensmotor/mistral5-nano-release"
$fields = 'emb,sub65_moe_streams,sub66_gdp_streams,sub67_moe_topk_ids,sub67_moe_topk_weights,sub67_moe_shared,sub67_moe_streams,final_normed,logits'
& $python -B tools/m5_ref.py --threads 2 --release $release --ids '@.stream-lab/sv/ids.txt' --dump .stream-lab/sv --dump-only $fields
& $python -B tools/m5_stream_suffix.py --dump .stream-lab/sv --out sv.json
```

## Fresh Swedish sequence

The 380-token Swedish narrative in m5_stream_sv.txt was encoded with
the release Tekkenizer. It was written after the codec was frozen and
was not used for dictionary fitting or expert selection. Both fresh
hidden-state controls matched exactly. Recomputing the head from saved
states differed by at most 0.0000091 logits. The original and lossless
paths produced identical logits. Of 32 selected experts, 12 were used
in 2425 calls at 379 positions.

| Format | Mean KL across 380 positions | Top-1 changes | Perplexity change over 379 labels |
|---|---:|---:|---:|
| Lossless | 0 | 0 | 0 |
| Fixed 3.75 | 0.001559 | 6 | +0.912% |
| Fixed 3.35 | 0.003898 | 11 | +1.010% |
| Adaptive | 0.002152 | 9 | +0.820% |
| Adaptive all | 0.003399 | 13 | +0.687% |

None of the lossy variants cleared the proposed 0.5% perplexity gate
on this text. The lower perplexity change for Adaptive all occurred
alongside higher KL and more top-choice changes. One document cannot
rank the methods reliably. Keep RC3 unchanged. The next fixtures cover
Python source and serialized Swedish tool messages as forced text.
These measure distribution drift, not tool execution or code generation.

## Code and tool-message sequences

The fresh controls had zero KL and unchanged top choices. Python source
covered 274 positions and 273 next-token labels. Only 65 positions used
selected experts (82 calls across 14 experts). Serialized tool messages
covered 221 positions and 220 labels, including 120 positions with
selected experts (475 calls across 12 experts).

| Format | Code KL | Code changes | Code PPL delta | Messages KL | Message changes | Message PPL delta |
|---|---:|---:|---:|---:|---:|---:|
| Lossless | 0 | 0 | 0 | 0 | 0 | 0 |
| Fixed 3.75 | 0.000097 | 2 | -0.117% | 0.000540 | 4 | -0.348% |
| Fixed 3.35 | 0.000097 | 2 | -0.152% | 0.000908 | 3 | -0.376% |
| Adaptive | 0.000067 | 1 | -0.072% | 0.000697 | 6 | -0.323% |
| Adaptive all | 0.000115 | 2 | -0.150% | 0.001069 | 3 | +0.041% |

PPL on these two documents did not reproduce the Swedish regression.
Six changed top choices in the tool transcript motivate structural
checks before any deployment. No generated calls were executed. Keep
the Swedish and archived failures visible and evaluate each fixture
separately. The calibration fixture is separate from all scored texts.

## Activation-weighted candidate

Use --calibration .stream-lab/calibration to add a paired experiment.
Encode m5_stream_calibration.txt as above and produce its own reference
dump. The calibration input must differ from each scored sequence.
The added candidate changes which blocks keep the original four bits.
It preserves the adaptive dictionaries, compression ratio and record
layout. Rank each block by squared weight error times the empirical
second moment of each input channel, normalized to mean one within
each matrix and blended with a 25% uniform prior. W1 uses the projected
calibration inputs. W2 uses those inputs after the original expert's
first product, activation and MXFP8 rounding. Every selected expert sees
every calibration position to avoid unreliable estimates for rare routes.

Check original and lossless equality, identical byte counts and stable
per-expert hashes across sequences. Compare all four documents or sets
separately. Do not waive the 0.5% perplexity or 0.01 mean KL gate for
a regression on a single fixture. Further held-out sequences are needed
for model-wide conclusions.

## Activation result

All earlier controls and candidate metrics reproduced exactly. The 26
distinct experts reached by any of the four sets had consistent encoded
hashes across repeats. Activation and Adaptive used the same byte count
per expert. Verify with python bench/check_m5_activation.py.

| Sequence | Labels | Activation PPL change | KL | Top choice changes |
|---|---:|---:|---:|---:|
| Swedish | 379 | +0.5168% | 0.002035 | 9 |
| Code | 273 | -0.0837% | 0.000094 | 1 |
| Tool messages | 220 | -0.3207% | 0.000609 | 5 |
| Archive | 81 | +0.8338% | 0.000365 | 0 |

Reject promotion. The Swedish and archive deltas remain above 0.5%.
The Swedish difference from the threshold is small for a single text.

## Frozen whole-expert protection experiment

At approximately the same payload budget as Adaptive, retain eight
of the 32 experts in original precision. Narrow all blocks of the
other 24 using Adaptive all. Select the eight either by frequency in
meng or by squared expert-output error on the separate calibration
sequence, weighted by squared routing contribution plus a frequency
prior. No scored text participates in the selection. The frozen plan
stores payload hashes for all 32 candidates and a calibration token
digest. Each replay checks active payloads against these hashes.

The limited 32-expert sample costs 86,113,569 bytes by frequency and
86,106,512 by sensitivity, including row2 strides for retained experts.
These are payload estimates before outer index and alignment. The
replay substitutes original MXFP4 reference values for retained experts.
Neither memory usage during production inference nor speed follows
from the sample. Count compressed calls and touched positions to avoid
attributing unchanged predictions to successful compression.

Generate the plan once with tools/m5_stream_protection.py --calibration
.stream-lab/calibration --out bench/m5_stream_protection.json. Replay
tools/m5_stream_suffix.py with --protection bench/m5_stream_protection.json,
the same --dump selection as the control, and a fresh --out path.

## Whole-expert results

Both policies matched the lossless and Adaptive-all controls on all
existing masks. The independent audit recomputes affected positions
from the recorded routing IDs. Run python bench/check_m5_protection.py
from the root with the archived dumps available.

| Fixture | Protected by | Compressed calls | Affected positions | PPL change | Mean KL | Top-1 changes |
|---|---|---:|---:|---:|---:|---:|
| Swedish | Frequency | 1012 | 335/380 | +0.3317% | 0.0008443 | 5 |
| Swedish | Sensitivity | 359 | 216/380 | +0.4174% | 0.0004545 | 4 |
| Code | Frequency | 34 | 30/274 | -0.0402% | 0.0000996 | 2 |
| Code | Sensitivity | 28 | 24/274 | -0.0273% | 0.0000881 | 1 |
| Messages | Frequency | 155 | 59/221 | -0.1729% | 0.0002849 | 3 |
| Messages | Sensitivity | 57 | 38/221 | -0.0628% | 0.0002073 | 2 |
| Archive | Frequency | 158 | 106/229 | +0.7298% | 0.0002993 | 2 |
| Archive | Sensitivity | 138 | 95/229 | +1.2186% | 0.0003079 | 3 |

Both plans clear the two probability thresholds on the three fresh
fixtures. Both still fail the archive perplexity gate. Keep RC3.
The protection policies reduce exposure to compressed weights by
different amounts. A lower average KL here does not establish a
better codec per accessed expert. The 15.99% savings apply to the
32 selected payloads only. Measure new Swedish and Python sequences
(ferry and routes) against the frozen plan before further changes.

## Independent replication and archive diagnostics

The protection plan was frozen before writing these two documents.
All identity and coverage checks passed. Both policies cleared both
numerical thresholds on both new texts. The Python fixture executed
its own assertions before tokenization. No generated code was tested.

| Fixture | Protected by | Compressed calls | Affected positions | PPL change | Mean KL | Top-1 changes |
|---|---|---:|---:|---:|---:|---:|
| Ferry | Frequency | 888 | 275/294 | +0.0437% | 0.0008574 | 12 |
| Ferry | Sensitivity | 267 | 183/294 | +0.1602% | 0.0004534 | 6 |
| Routes | Frequency | 83 | 74/247 | -0.0601% | 0.0001376 | 2 |
| Routes | Sensitivity | 96 | 72/247 | +0.0511% | 0.0001308 | 2 |

The archive replay with --diagnostics reproduced all prior report fields
exactly. The files f1, f2 and f3 share 13 scored chat header tokens.
Together they account for 39 of 81 labels. The remaining 42 labels
include three closing instruction delimiters with distinct contexts.
Deduplication assigns each occurrence a weight of one divided by the
number of identical context/target pairs. Generated positions have no
label weight. See m5_stream_archive_labels.json.

| Protection | All 81 | Repeated 39 | Unique 42 | Deduplicated 55 |
|---|---:|---:|---:|---:|
| Frequency | +0.7298% | +1.7365% | -0.1961% | +0.2574% |
| Sensitivity | +1.2186% | +1.8113% | +0.6712% | +0.9395% |

These exploratory splits do not replace the original gate. Both policies
still fail the archive test. The next paired reference uses identical
Swedish text with and without the same low-effort chat wrapper. Log
body-only and full-prompt changes separately. The wrapper's inclusion
can also shift the model's hidden states throughout the subsequent text.

## Technical prompt under two templates

Both runs use the same 74 Swedish body tokens. Plain adds only BOS.
Chat adds the fixed settings and instruction prefix and the closing
delimiter. Its 88 labels include 14 wrapper labels. The audit verified
that weighted body and wrapper log losses sum to the full prompt loss.

| Protection | Plain PPL change | Chat body | Chat wrapper | Whole chat |
|---|---:|---:|---:|---:|
| Frequency | -0.6660% | +0.1288% | +1.3253% | +0.3182% |
| Sensitivity | +0.1801% | +0.1813% | +1.0906% | +0.3254% |

Both full prompts pass. Relative changes compare each hybrid with its
own template-matched original. Higher wrapper loss replicated on a new
body, but the settings tokens themselves recur. Exposure also changed
with context. Frequency used compressed experts 231 times in plain and
78 in chat. Sensitivity used them 81 and 20 times respectively.
The aggregate archive failure stands.

The next protection plan will use the equal-weight mean of normalized
scores from the original calibration and an independent English chat
about seedlings. Common template tokens are intentionally shared.
This calibrates for a known format and cannot demonstrate generalization
to unseen template tokens. Retain the same 32 experts, eight protected,
fixed byte accounting and all existing evaluation gates.

### Equal calibration blend

Normalize each calibration score vector by its sum, then average the two.
The independent chat body shares the low-effort template. Expert 316
replaces 460. The resulting 86,107,362 bytes cover only the selected 32.

| Case | PPL delta | mean KL | top-1 changes |
|---|---:|---:|---:|
| queue_chat | +0.3254% | .0005590 | 1 |
| queue_plain | +0.1801% | .0006151 | 0 |
| archive | +1.2186% | .0003058 | 3 |
| sv | +0.4174% | .0004545 | 4 |
| ferry | +0.1602% | .0004534 | 6 |
| code | -0.0483% | .0000612 | 0 |
| tools | -0.0628% | .0002073 | 2 |
| routes | -0.1313% | .0001395 | 2 |

Reject. Archive still fails the +0.5% limit. Frequency, lossless and
adaptive-all controls reproduced across all eight replays.

### Fixed header coverage experiment

Freeze four mandatory experts from the 13 predictor positions of the
calchat settings prefix, then fill four by blended calibration score.
The shared template is known. These are development regressions.
Check all eight cases with the same limits and require fresh validation
before extrapolating. No change to the original expert sample.

### Fixed header result

Reject. Eight audits passed, but archive PPL rose 0.9102% (KL .0003090,
two top-1 changes). Queue chat, plain, sv, ferry, code, tools and routes
deltas were -0.7152%, +0.1047%, +0.3229%, +0.0076%, -0.1041%, -0.1846%
and -0.0901%. The repeated labels still rose 1.5886%. At zero-based
position 9 the archived routes include 67 where current calibration
includes 419 despite identical input tokens. These are frozen upstream
differences, not caused by changing expert weights at this layer.

Next development trial includes the first runner-up at every header
position. In calibration, 67 is rank 11 with gap about 0.00033, and 128
also enters the mandatory set. The hypothesis was prompted by archive
analysis, so use fresh data before claiming generalization.

### Runner-up result

All eight development cases pass the preset quantitative screen. The
32 sampled experts take 86,111,759 bytes versus 102,498,304 in row2
(-15.987%). Other layers and experts remain unchanged. The archive
delta is +0.0559%, repeated labels 0%, but prompt 3 alone is +0.6972%.
Worst case-level delta +0.3688% (sv), worst mean KL .0010559 (queue
chat). There were 22 changed top-1 positions across these replays.
This is no evidence of unchanged generated answers or server throughput.

Freeze the reserve plan at e414303. Use the three new prompts below,
same low-effort settings, 12 greedy steps each. Require unchanged greedy
tokens through EOS or the measured prefix and the existing per-case
limits. Report reference answer errors separately. Never execute calls.

### Frozen prefix validation

All three prompts retokenized exactly. All 12 greedy predictions per
case matched the original under reserve. No EOS or closed reasoning
block in any trace. This tests prefixes only. Prompt PPL deltas for
Swedish arithmetic, English JSON and English Python were -1.1813%,
+0.2437%, +0.2383%. Mean KL .0015398, .0002155, .0000944 respectively.
Language and task are confounded. Add matched cross-language tasks.

### Matched language screen

Freeze reserve at e414303. Use eight translations of the same Swedish
arithmetic task (known Swedish control, seven new translations). Reuse
the Swedish prefill only. Score each language independently with the
existing PPL, KL, coverage and size gates. Require the first predicted
token to agree. Report body-only PPL changes separately from the fixed
settings. This measures prompt sensitivity, not arithmetic correctness
or general language proficiency. Do not select policies on these results.

### Matched language result

Reject reserve. One shared arithmetic task, prompt only. The first
predicted token matched across all languages. Swedish prompt metrics
reproduced the earlier holdout exactly. All mean KL values are below
0.01. French and Spanish fail the unchanged +0.5% PPL threshold.

| Language | Prompt PPL delta | Body PPL delta | Mean KL |
|---|---:|---:|---:|
| EN | -0.4299% | -0.5760% | .0005863 |
| SV | -1.1813% | -1.1502% | .0016701 |
| DE | +0.0890% | +0.4461% | .0014945 |
| FR | +2.9516% | +3.6737% | .0023930 |
| ES | +0.5377% | +0.6365% | .0020753 |
| ZH | -2.0363% | -2.4178% | .0036670 |
| JA | +0.2887% | +0.2782% | .0026424 |
| AR | +0.2180% | +0.3385% | .0047342 |

French also failed frequency (+2.4606%) and adaptive-all (+1.7927%).
This single example cannot establish a systematic language effect.
Keep the failed cases. No EOS or speed qualification.

### Predictor exposure

All eight replays reproduced frozen reports exactly before adding the
split. In French, positions routing to a compressed expert contributed
+1.875 nats net (4.409 absolute) across 32 labels, versus +0.220 net
(1.332 absolute) across 40 other labels. Spanish totals were +0.269
(2.290 absolute) across 27 and +0.101 (1.184 absolute) across 42.
The peak positive change was exposed in both. This is association,
not attribution. Earlier perturbations can propagate through the tail.

### Fixed-byte restoration calibration

Keep reserve expert selection fixed. Restore 11,776 of 196,608 blocks
per compressed expert to original precision. The existing bitmap handles
this without an extra index. Added bytes = 24 x 41,216 = 989,184.
Both candidates total 87,100,943 bytes (15.02% saved on the sample).
Rank by scaled squared error or by that error weighted using activation
second moments from calibration only. Compare the sum of squared errors
of the combined routed contributions before final rounding and RMS norm.

| Corpus | Reserve | Restore | Activation-weighted restore |
|---|---:|---:|---:|
| calibration | 1088.011 | 950.144 | 881.793 |
| calchat | 19.170 | 13.065 | 12.307 |

Freeze restore-weighted for replay. Both inputs previously informed
expert protection. These are calibration results, not quality evidence.

### Restoration result

Reject activation-weighted restoration. Five unit tests passed. All
eight replay controls including locality matched exactly. First token
unchanged throughout. Prompt PPL deltas in percent and mean KL below.

| EN | SV | DE | FR | ES | ZH | JA | AR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.1777 | -1.5055 | +0.7098 | +2.7000 | -0.6724 | -2.4429 | +0.0061 | +0.1871 |
| .000681 | .001376 | .001294 | .002044 | .001604 | .003685 | .001590 | .002897 |

German and French exceed the prompt PPL limit. Improving calibration
error alone does not establish quality. Keep all existing gates.

### Per-expert restoration budget

Test a discrete allocation with 0, 1, 2, 4, 8 or 16 units per expert,
each 11,776 blocks. Dynamic programming spends exactly 24 units at
87,100,943 bytes. The objective uses only the first calibration trace
and the existing frequency prior. The uniform control reproduced all
24 payload hashes and both combined squared errors exactly.

The proxy fell from 6.5662 to 5.3367. Experts 438 and 40 took 16 of 24
units together. Routed squared error fell from 881.793 to 665.187 on the
fitted trace, but rose from 12.307 to 12.765 on calchat, which was
excluded from this allocation objective. Reject this allocation before
language replay. Changing precision based on one trace alone looks
fragile. Calchat was previously used for expert selection.

### Matrix isolation

Run tools/m5_stream_restore.py --split. Change only W1, only W2, or
both. All manifest bytes, hashes and combined errors reproduced. With
weighted restoration, W1-only squared error was 704.939 vs 193.415
for W2-only on calibration, and 10.099 vs 2.184 on calchat. The
combined errors were 881.793 and 12.307. These are counterfactuals,
not additive components. Prioritize input projection sensitivity.

### Propagated sensitivity

Use a diagonal approximation to the squared derivative of clamped
squared ReLU multiplied by W2 column energy. Scale both matrix scores
to output units and retain a quarter uniform prior. Fit on calibration
only. Five tests pass including the gain check against autograd. All
previous hashes and combined errors match. At 87,100,943 bytes the
errors are 607.031 and 11.766 versus 881.793 and 12.307 with weighted
restoration. Freeze for paired replay. Rounding is evaluated in replay
and omitted from the derivative approximation.

### Propagated restoration result

Reject. All eight first tokens and previous control metrics matched.
Prompt PPL deltas in percent and mean KL follow.

| EN | SV | DE | FR | ES | ZH | JA | AR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.1714 | -0.4483 | +0.8834 | +3.0542 | -0.0812 | -1.5767 | +0.8337 | -0.5187 |
| .000671 | .001058 | .001243 | .002383 | .001879 | .003307 | .001887 | .003269 |

German, French and Japanese exceed the limit. Lower local calibration
error did not predict improved prompt coverage. Stop selecting further
variants by this proxy alone. Measure full greedy agreement separately
on existing holdouts. It cannot override the failed PPL gates.

### Greedy answer checks

Run tools/m5_stream_answer.py code with the CPU reference environment,
then tools/m5_stream_suffix.py with --dump .stream-lab/answer_code,
--protection bench/m5_stream_reserve_plan.json and --diagnostics,
writing --out .stream-lab/answer_code-replay.json. Run
bench/check_m5_answer.py code in the tokenizer environment. Stop at
EOS or 192 steps. The first 12 steps must reproduce prior frozen data.
Greedy agreement is exact only while every previous token agrees.
After a mismatch, candidate correctness is unknown. The exposure count
covers the last prompt position through the prediction of EOS, excluding
the extra prediction after EOS.

The Python expression matched the expected items[-1]. All 20 steps
including EOS were identical for reserve, frequency and adaptive-all.
Reserve touched compressed experts 9 times over 5 prediction positions.
This checks one short output via reference replay, not live service
throughput or multilingual quality.

The English JSON selection task matched the exact lookup object with
integer ID 714. All 53 steps including EOS agreed for reserve, frequency
and adaptive-all. Reserve used 15 compressed expert calls across 10
predictor positions. This is serialized output only. No tool was invoked.

The Swedish arithmetic reference returned 235 in 51 steps. Reserve
first differs at step 40 (one-based), frequency at step 18 and
adaptive-all at step 25. Lossless agrees throughout. These divergences
do not establish a wrong final answer. The reserve replay exposed 23
predictor positions to 32 compressed calls along the reference path.

### Lossless coding check

tools/m5_stream_entropy.py counts 201,326,592 values across both
matrices of the same 32 experts. Preserve both signed zeros. Independent
zlib level 1 streams for each matrix and its scales round-trip exactly
in 99,901,787 bytes, saving 2.53% against row2 before container costs.
Ideal empirical symbol coding conditioned on block scale plus ideal
scale coding would take about 97,260,691 bytes (5.11% saved) before
tables, headers and alignment. The 15% threshold is 87,123,558 bytes.
Neither approach meets it. This estimate applies only to the tested
histogram model. Other dependencies could change the result.

### Free-running Swedish answer

tools/m5_stream_free.py uses the same reserve manifest and checks the
actual compressed record digests. The CPU hybrid followed its own tokens
from the start. It reproduced the predicted first divergence at step 40
and terminated at 52 steps, versus 51 for the original. Eleven compressed
experts were active. The visible token sequence exactly matched the
verified reference answer 235. This resolves the output on this example,
while the strict all-token identity check still fails.

### Independent dispatch screen design

Before further policy changes, freeze eight translations of a different
task with a corrected delivery instruction. Expected destination P.
Use reserve unchanged, same wrapper, exact routing and reference
controls, per-language PPL delta at most +0.5%, mean KL at most .01,
at least one compressed exposure, at least 15% payload saving and
unchanged first prediction. Report body deltas separately. This initial
screen covers prompts only. Do not count it as a correct answer test.
Run bench/prepare_m5_fare.py --suite dispatch with the tokenizer.

### French free-running arithmetic check

tools/m5_stream_free_fare.py fare_fr ran fresh independent greedy
reference and reserve trajectories. The reference prefill logits
matched the archived array exactly. Both stopped at 52 steps, with
identical token choices and correct visible answer 235. The hybrid
used 12 distinct compressed experts. bench/check_m5_free_fare.py
checked the frozen plan, prompt, routing coverage and report consistency.
This confirms a correct answer on the case with +2.9516% prompt PPL.
The failed likelihood screen stands.

### Cross-language aggregation

bench/report_m5_paired.py --fare-only recomputes the original reserve
screen, validating each prompt separately. Weight mean NLL by label
count before converting to PPL. The pooled fare delta is +0.0242%
(+0.1093% body only). This hides the French and Spanish regressions.
Only 14 of 24 compressed experts were used at positions predicting
body labels. Keep the individual gates and track coverage separately.

The Spanish free run also reached the correct 235 in both trajectories,
with 48 identical steps through EOS and 12 distinct compressed experts
in the hybrid. This does not resolve its +0.5377% prompt PPL failure.

The two calibration traces routed to 23 of the 24 compressed experts.
All 293 compressed calls at fare body predictor positions hit experts
seen in calibration. The only missing expert (106) never contributed
at those positions, including in the failed French and Spanish cases.
This checks expert identity coverage only, not activation similarity.

### Four complete arithmetic answers

English produced 38 identical greedy steps and 11 distinct compressed
experts. The English, French and Spanish trajectories matched at all
138 steps combined. The Swedish run differed at step 40. All four
hybrid answers matched the reference and the expected 235. This is
one arithmetic problem translated four ways. It supplies no evidence
of broad task accuracy or production speed. The French and Spanish
likelihood failures remain in the screen.

### Dispatch result

Reserve passed five of eight translations (957 prompt labels). German
+1.1735%, Chinese +0.5297% and Japanese +0.7097% exceeded the limit.
All first-token choices matched. Pooled prompt delta was +0.2354%.
Twenty of 24 compressed experts participated at body predictor positions,
including 12 calls to expert 106 absent from the calibration routes.
Japanese had no such calls. Failure sets differ across the two tasks,
with 11 of 16 prompt cases passing. No full dispatch answer was scored.

### Earlier layer routing

Separate frequency experiment at sublayer 65. Preserve the eight most
frequent meng experts and compress ranks 9 to 32 using adaptive-all.
Among 85 archived prompt positions, 35 used at least one such expert
(63 calls to 14 distinct experts). Lossless preserved every stream.
Reconstructed original routes at sublayer 67 matched archived routes.
The hybrid changed expert ordering or membership at 13 positions.
Two positions exchanged one expert each, and one changed the highest
ranked expert. Seven exposed positions had a score gap exceeding twice
the maximum score perturbation, sufficient for stable membership.
The other positions were not necessarily unstable. This test isolates
the next router and does not measure final output quality.

### Sublayer 65 through the output head

The reference and both interventions use the same local forward path.
The archive is diagnostic only (PPL +0.2274% vs current original).
Recompute all subsequent blocks. For the counterfactual, select the
original layer 67 expert IDs but renormalize their current scores.
Dynamic and manually reconstructed routed outputs agreed exactly.

| Comparison | PPL delta, 81 labels | Mean KL, 85 positions | Top-1 changes |
|---|---:|---:|---:|
| Dynamic vs original | +0.6519% | .0007531 | 0 |
| Original membership vs original | +1.2718% | .0007509 | 0 |
| Dynamic vs original membership | -0.6122% | .0000275 | 0 |

Both interventions exceed the PPL gate. Forcing membership back
increased loss here. The two replacements therefore cannot explain
the overall regression as a simple penalty. Do not lock expert IDs.

### Two-layer interaction

On the same reconstructed prefix, 81 labels across four prompts,
the frequency intervention at 65 raised PPL 0.6519%, reserve at 67
alone raised it 0.0606%, and both together raised it 0.6859%. The
interaction in mean NLL was -0.00026845 nats. The original 65-only
report reproduced exactly. All 85 top choices agreed in every arm.
The combined case fails. Layer and selection strategy vary together,
so these data do not isolate an intrinsic difference between layers.

### CUDA decoding control

Built tools/m5_stream_unpack.cu with nvcc 13.5 for sm_120 on the RTX
5090. From a Visual Studio x64 developer prompt in .stream-lab run
`nvcc -std=c++17 -arch=sm_120 --shared --cudart static -O3 ../tools/m5_stream_unpack.cu -o m5_stream_unpack.dll`.
Run bench/run_m5_cuda_unpack.ps1 from the pilot root in a fresh worktree
with the shared GPU lock available and a writable output path. The
runner refuses to overwrite an existing report. For 24 frozen reserve
experts both decoded matrices were bitwise identical to CPU decoding
(150,994,944 float32 values). Explicit device buffers used 27,820,288
bytes. Highest sampled whole-device use was 1,529 MiB, not a peak bound.
The host validates records, inflates scales and removes the all-ones
mask. Only the all-narrow mode 3 payload goes through this GPU kernel.
This is correctness evidence for the decoder only. No inference speed
or equivalence to original uncompressed weights is implied.

### GPU expert arithmetic check

Run bench/run_m5_cuda_unpack.ps1 -Mode experts with the same DLL
and shared lock. Across 16 frozen prompts, 20 distinct compressed
experts were selected for 588 actual calls at sublayer 67. Keep each
expert's original per-prompt batch shape and use FP32 matmul without
TF32. Compare outputs before multiplying by router weights. These are
reference PyTorch forwards. CUDA-decoded weights round trip through
host memory here, so no fused-kernel performance is implied.

With both forwards on the RTX 5090, all 451,584 output floats matched
bitwise between CPU-decoded and CUDA-decoded weights. For each comparison
below, pool squared differences and reference energy across all calls
before taking the square root of the ratio.

| Comparison | Relative L2 error |
|---|---:|
| Original CPU vs GPU | 0.00000267% |
| Compressed CPU vs GPU | 0.00001082% |
| Original vs compressed on CPU | 24.013900% |
| Original vs compressed on GPU | 24.013900% |

The large change is in the compressed weights, not the decoder path.
This is a local expert-output metric, not a 24% loss of model quality.
Torch peak allocated bytes were 87,762,944. Highest sampled whole-device
memory was 1,751 MiB. The shared lock was released.

### Block input moments

Keep all 24 compressed experts, dictionary contents, block sizes and
record lengths fixed. Select a dictionary per block by minimizing the
quadratic residual using 50% empirical uncentered input second moment,
25% diagonal and 25% isotropic prior. Fit on calibration only. This
changes 39.22% of selectors. Combined routed squared error fell from
1088.011 to 649.121 on calibration and 19.170 to 11.642 on calchat.
22/22 active experts improved on calibration and 10/11 on calchat.
Freeze all hashes before replay on both existing multilingual screens.
These are regressions, not new unseen inputs.
### Block moment replay result

At 86,111,759 bytes for the same 32 experts, the new selectors reduced
mean KL on all 16 cases. Across 1,567 positions, the position-weighted
mean fell from .00162442 to .00098467 (-39.38%). Top-1 changes fell
from 24 to 15. All first predictions agreed. Thirteen cases passed
versus eleven previously. Reject promotion because the PPL increases
on fare Arabic (+0.8600%), dispatch Swedish (+0.5143%) and dispatch
Japanese (+0.7746%) exceed +0.5%. No answer generation in this screen.

### Block moment CUDA check

On the same RTX 5090, all 588 routed calls reproduced the original
CPU/GPU control metrics. CPU-decoded and GPU-decoded candidate weights
gave identical GPU output bits. Pooled relative L2 error versus original
GPU expert outputs fell from 24.0139% to 16.0390% at unchanged bytes.
This measures expert arithmetic before router weighting. Use
bench/run_m5_cuda_unpack.ps1 -Mode moments to run this diagnostic.

### Moment selector regression suite

All prior reserve controls matched. All three 12-step greedy prefixes
agreed. Tool prompt PPL rose 0.5073% and plain queue PPL rose 0.5703%.
Ferry changed its first prediction under both reserve and moments.
Eight of eleven cases pass with the additional first-token screen on
single prompts. Historical archive generation is excluded from that
screen. The short Swedish prefix reuses the fare input. Do not combine
these counts as independent samples. Full local prefix reports are
under .stream-lab/moments_hold_*.json. Only the summary and comparison
metrics are retained in bench/m5_stream_moments_prefixes.json.
### Complete moment-selector answer replays

The synchronized controls and the first 12 candidate predictions match
the earlier audit. Code (20 steps) and simulated JSON tool selection
(53 steps) match the correct reference through EOS. Swedish arithmetic
first differs at zero-based index 39, as with reserve. Subsequent
teacher-forced predictions cannot establish the candidate's final answer.
Run bench/check_m5_moments_answer.py with code, tool or sv in the
tokenizer environment after replaying the respective answer dump with
diagnostics and the frozen moment manifest. No tool is executed.

The independent CPU run (tools/m5_stream_free.py --moments) rebuilt
the Swedish prompt state and reproduced the first differing prediction.
It visited 11 compressed experts and reached EOS after 52 steps, versus
51 for the reference. The visible answer matched the verified reference
235 exactly. This is a functional pass and a trajectory mismatch. The
multilingual quality failures remain disqualifying.

### Fixed-book coordinate sweep

With the same moment selectors, minimize the quadratic residual over
the eight existing reconstruction choices for each coordinate once,
in ascending order. Ties keep the current value. The scalar exhaustive
oracle in bench/test_m5_stream_sweep.py checks the vectorized decisions.
Run tools/m5_stream_moments.py --mode sweep. The summed squared error
of weighted expert contributions fell from 649.12 to 536.27 on calibration
and 11.64 to 8.47 on calchat at identical payload size. These are local
calibration measurements, not downstream quality or throughput results.

The locked RTX 5090 check (bench/run_m5_cuda_unpack.ps1 -Mode sweep)
matched all 150,994,944 decoded values bitwise against the CPU unpacker.
The two decoder paths produced identical outputs with GPU arithmetic
on 588 routed calls. Using the original experts as the reference,
sqrt(sum SSE / sum reference energy) before router weighting went
from 24.014% (reserve) to 16.039% (moments) to 13.580% (sweep).
Sampled total device usage reached 1,738 MiB. This checks local error
and decoding correctness only. No end-to-end speed claim follows.

### Sweep multilingual regression

Run bench/report_m5_moments.py --tag sweep with the frozen suite reports.
The 16 existing prompt screens across eight languages all pass, versus
13 for moments and 11 for reserve. The largest PPL increase is +0.2864%
(dispatch Arabic). All first tokens agree. Across 1,567 positions,
top-choice differences drop from 24 to 15 to 11 and pooled KL from
0.00162442 to 0.00098467 to 0.00095152 nats. Fare mean KL rose slightly
relative to moments. This panel has been evaluated repeatedly and covers
only two task families. It does not certify fresh tasks or free generation.
The 15.99% byte reduction applies only to the 32-expert sample.

### Frozen transfer tasks

The transfer panel is frozen before inference with sweep calibration
450c698. Each language tests a different task, so do not interpret
differences as language rankings. Use bench/prepare_m5_fare.py --suite
transfer to verify the round trip. Compare prompt loss, KL, exposure and
first prediction per case with the same gates as fare. Score full answers
separately by visible text stripped at the ends against transfer_expected.
Record reference mistakes separately. Never invoke a generated tool.

### Sweep development regressions

Nine of eleven screens pass. The three 12-step answer prefixes match
including mock tool selection. The separate Swedish narrative exceeds
the PPL gate (+0.6275%). Ferry changes its next token despite a small
PPL delta (-0.0039%). Do not pool these with the earlier language
screens or promote the format from the multilingual outcome alone.

### Full sweep trace controls

Run bench/check_m5_moments_answer.py KEY --tag sweep with the tokenizer.
All three old moments summaries were reproduced. Sweep preserves the
correct 20-step Python answer and 53-step simulated tool selection
through EOS. The Swedish sample first differs at zero-based index 39,
so it requires an independent run. No model output is executed.

### Transfer panel results

Run bench/report_m5_transfer.py after paired reserve and sweep replays
with diagnostics and prompt-only on each transfer fixture. These eight
tasks cover 551 positions. The measured body exposure is 85 compressed
calls at 70 predictors, covering 11 of the 24 compressed experts.
All first predictions agree. Sweep passes 7/8 versus reserve 6/8.
Mean KL falls from 0.000418 to 0.000301 nats but top-choice differences
increase from three to five. Pooled prompt PPL rises by 0.0642% vs
0.0262% for reserve. Chinese character extraction fails the per-case
limit at +0.9294% despite just two compressed calls. Spanish and Arabic
pass with sweep. No threshold was changed. Do not equate prompt
agreement with complete answers or infer language rankings from this set.

The independent sweep run (tools/m5_stream_free.py --sweep) reproduced
the first difference at index 39, reached EOS at 52 steps, and used
11 compressed experts. Its visible answer matched the reference 235
exactly. The separate Swedish narrative PPL regression is unchanged.

### Two-call interventions

Run tools/m5_stream_isolate.py for transfer_zh, transfer_en and
transfer_ja, then bench/check_m5_isolate.py. These are all three
transfer prompts with exactly two compressed calls on distinct
predictors. Change one position at a time in the routed sum, retaining
the original elsewhere, and replay both downstream blocks. Joint and
reserve prompt scores match the frozen controls. All preceding logits
are unchanged. Values below sum NLL differences in nats.

| Task | Experts by position | First alone | Second alone | Interaction | Joint |
| --- | --- | ---: | ---: | ---: | ---: |
| zh | 420, 420 | +0.20065 | +0.32881 | -0.00214 | +0.52733 |
| en | 420, 40 | -0.14552 | +0.01327 | -0.12394 | -0.25619 |
| ja | 420, 356 | +0.32262 | -0.07389 | +0.01325 | +0.26198 |

On Chinese extraction, +0.29874 nats accrue on the two exposed
predictors and +0.22859 elsewhere. Expert 420 has opposite effects
on two other tasks. This is diagnostic only. Keep the plan frozen
and evaluate sensitivity on independent calibration inputs before
changing selection. No per-task exemptions.

### Prespecified sweep restoration experiment

Use the fixed sweep payload as the starting point. For each block,
apply the regularized 32-channel calibration moment to the scaled
residual. Multiply W1 scores by the existing smoothed output gain.
Restore the highest 11,776 blocks per compressed expert exactly, with
stable index tie breaks. This adds 41,216 bytes per expert and yields
87,100,943 bytes for the sample (15.02% saved). Dictionaries, scales
and every other three-bit index stay fixed. Only the CPU mixed decoder
supports this layout so far. The small synthetic MSP1 test checks the
mixed decode against originals and unchanged swept blocks bitwise.

Before downstream testing require a reduction versus sweep in summed
squared routed error on both calibration and calchat, with no expert
exceptions. The latter was used to select the original protection plan.
Neither is an independent quality test. Run bench/test_m5_sweep_restore.py
using the CPU Torch environment. No model results for this variant yet.

### Transfer free generation

Use tools/m5_stream_free_fare.py transfer_LANG, then verify using
bench/check_m5_free_fare.py transfer_LANG. Each trajectory starts from
a clean state. Check reference prefill logits bitwise, verify the
hybrid's first prediction agreement against frozen prefill and score
only the visible answer after EOS against the frozen target.

Chinese extraction matched through all 53 steps including EOS, with
seven compressed experts active overall. Both answers were correct.
This does not reverse the +0.9294% prompt PPL failure. The prompt
and the generated answer cover different prediction positions.

### Mixed block addressing on CPU

For a future mixed decoder, replace the persistent narrow bitmap in
memory with 6,144 little-endian 32-bit wide masks. Each word gets a
16-bit exclusive prefix count of wide groups. A lookup needs one
population count of the lower bits plus the prefix. This adds 12,288
transient bytes per compressed expert, or 294,912 bytes for the 24
in the sample. It does not change file size. Include this metadata
separately from expanded scales in any runtime memory estimate.

Run bench/test_m5_stream_rank.py. Every group in one synthetic
196,608-block expert matched a sequential cursor. Boundary cases
verified selector nibbles, packed triples and raw offsets. CPU only.
No mixed CUDA kernel or throughput claim.

The independent MixedView CPU reader decodes a single 32-weight block
directly from either stream. Six synthetic layouts (0, 2, 32, 62, 126
and 128 wide blocks out of 128) matched the dense decoder bit for bit
over 768 randomized block reads, including signed zeros. Calibration
also checks the first and last blocks of each stream and both sides of
the W1/W2 boundary. See bench/test_m5_mixed_view.py.

For an audited progress summary run bench/report_m5_transfer_answers.py.
The prompt failures list covers completed pairs only. Pending tasks
and runs stopped at the token bound are reported separately. An equal
truncated prefix does not count as equality through EOS. The --save
option requires all eight paired reports and refuses to overwrite an
existing summary.

The English Python representation task matched across all 170 greedy
steps including EOS. Both independent runs gave the exact target.
The hybrid exercised 12 compressed experts over the full trajectory,
compared with only two compressed calls during prompt processing.

### Sweep route coverage

bench/report_m5_sweep_coverage.py counts calls from the stored routes
for 33 distinct non-archive prompts, including replayed continuation
rows (also the post-EOS row). It counts the reused Swedish prefill only
once. These are execution counts, not counts of independent predictions.
Of 2,717 compressed calls across 3,940 positions, 1,715 went to just
three experts (40, 438 and 155). Experts 48, 376 and 439 were absent.
Adding the older archive gives exactly two calls for each missing expert.
The fresh fixtures therefore exercise 21/24 compressed experts, and the
archive fills the gap sparsely. The two translated panels reproduce the
588-call CUDA sample. Keep separate coverage checks for new prompts and
archived data. Do not select compression exceptions from these counts.

### Prospective coverage panel

The breadth panel freezes eight new prompts before any routing or
logit inspection. They cover C++, meeting minutes, unsorted event
logs, a finite automaton, simulated tool selection, document revisions,
order updates and time arithmetic. Run bench/prepare_m5_fare.py
--suite breadth to check tokenization and reject repeated inputs.
Score every case with the existing prompt, exposure, KL, PPL and
first-token gates. Report per-expert calls separately for these eight
fixtures and compare their union with the previous non-archive census.
Retain all cases even if they exercise no additional experts. This is
a prompt-only panel. It cannot certify the generated answers.

The Swedish label-revision task produced the exact visible target in
both runs. The trajectories first diverged at the third prediction.
The reference reached EOS after 93 steps, the hybrid after 84, with
17 compressed experts active. Different sequence lengths do not
establish a throughput improvement.

The German simulated tool-selection case produced the exact status
request for booking 409 on both paths. No tool was executed. Four
compressed experts were active. The first difference was at index 98
and the reference and sweep runs finished in 111 and 112 greedy steps.
The visible JSON tokens matched exactly.

### Mixed reader on real data

bench/check_m5_mixed_view.py uses the first non-protected expert in
the frozen sample (316) and calibration inputs only. It reproduced
the sweep digest, restored 11,776 blocks and read all 196,608 blocks
in a seeded random permutation. All 6,291,456 float32 bit patterns
matched the dense CPU decode of the same mixed record. The reference
here is the mixed decoder. The result establishes no accuracy or
throughput improvement. Compare the record digest against the later
full sample calibration before reusing the result.

The French dependency-order task completed correctly in 70 steps on
both paths, with no greedy difference and 13 compressed experts active.

### Mixed CUDA decoder preflight

Build from a VS x64 developer prompt in .stream-lab using
`nvcc -std=c++17 -arch=sm_120 --shared --cudart static -O3 ../tools/m5_stream_unpack_mixed.cu -o m5_stream_unpack_mixed.dll`.
Run bench/run_m5_cuda_unpack.ps1 -Mode mixed at the repository root.
This separate decoder consumes 11,776 wide groups per expert, using
the transient rank index. The locked RTX 5090 check covered synthetic
wide-prefix, wide-suffix and randomized layouts. It matched 18,874,368
float bit patterns and rejected two malformed inputs. No mixed model
weights were evaluated. This diagnostic expands to FP32 and does not
measure fused inference performance.

### Direct matrix-vector product preflight

The mixed CUDA path now shares unpack8 between a dense decoder and
a warp-per-row matrix-vector kernel. Each lane unpacks eight values
and accumulates into a register. The projection allocates no dense
weight matrix. The two projections are tested independently. This
does not implement nonlinearities, activation quantization or routing.

Build from an x64 developer prompt in .stream-lab with
`nvcc -std=c++17 -arch=sm_120 --shared --cudart static -O3 -Xptxas=-v ../tools/m5_stream_unpack_mixed.cu ../tools/m5_stream_gemv.cu -o m5_stream_gemv.dll`.
Run bench/run_m5_cuda_unpack.ps1 -Mode gemv from the repository root.
Both specializations compiled without spills. The locked synthetic
test verified dense unpack bit patterns and 14,592 exact dyadic dot
products across three layouts. The largest relative L2 deviation
on Gaussian inputs versus float64 was 2.15e-7. The projection wrapper
uses 2,752,000 device buffer bytes for a single expert and vector pair.
The wrapper allocates and transfers per call and is for correctness
only. No model quality or throughput conclusions follow.

The Spanish elapsed-time task matched the frozen answer in 64 steps
on both paths. All predictions including EOS matched. Twelve compressed
experts were active.

### Eight independent transfer answers (sweep)

Both models reached EOS and gave the same correct visible tokens in all
eight tasks, one per language. Five matched at every step including Japanese
(56 steps). Swedish, German and Arabic diverged at zero-based indices 2, 98
and 130. Arabic used 154 reference steps and 138 hybrid steps. The Chinese
prompt still fails the +0.5% perplexity limit at +0.9294%. These results
do not establish equivalence beyond this panel or test the mixed format.

### Mixed blocks on the 32-expert sample

Restoring 282,624 blocks costs an extra 989,184 bytes over sweep. The
sample occupies 87,100,943 of 102,498,304 bytes, saving 15.02%. Routed
squared error fell 46.58% on calibration and 21.11% on calchat against
sweep. Expert 316 matches the frozen random-access probe digest.

On the RTX 5090, direct CUDA projections on 588 paired fare/dispatch
expert calls with CPU activation between projections reduced pooled
relative L2 vs original weights from 13.580% (sweep, CPU) to 11.225%
(mixed, CPU or direct). No individual fixture had higher squared error.
This is before router weighting. The chained CUDA vs dense mixed CPU
relative L2 was 1.057e-7, with four changed MXFP8 activation values.
Highest device-wide memory sample was 1531 MiB. This checks arithmetic
only. Downstream perplexity, answer quality and speed need separate tests.
Reproduce the comparison with python bench/report_m5_cuda_direct.py.

### CUDA-only paired prefill panel

Run bench/run_m5_cuda_unpack.ps1 -Mode panel -Cases breadth_sv,transfer_zh
from the repository root. Repeat with remaining fixture keys. Existing
reports are skipped. Audit with py -3.13 -B bench/report_m5_cuda_panel.py.
The CUDA runner evaluates the full prompt prefix once and branches at
sublayer 67. It repeats the unmodified tail, checking exact routing and
final hidden states, then compares mixed and original on the same GPU.
GPU memory is capped for the PyTorch allocator at 30% of total. File I/O,
record framing, scheduling and metadata checks remain on the host.

These are prompt-only tests. CUDA and CPU trajectories can differ.
For breadth_sv, the original mean NLL was 7.18013 on GPU and 7.14267
in the CPU archive. Never attribute a difference between the old CPU sweep
scores and the CUDA mixed scores solely to the codec. The timer includes
weight transfers and the duplicated control, and excludes process startup.
It is not a production throughput measurement.

The complete CUDA prefill panel covers 4,894 positions across 39 cases,
with 21 of the 24 modified experts active. All 39 first predictions match.
Mean position-weighted KL is 0.00055646 nats and pooled prompt perplexity
changes by -0.1087%. Four cases still exceed the individual +0.5% limit:
transfer_sv +0.5479%, transfer_de +0.9821%, transfer_es +1.1041% and
fare_ar +0.6226%. Keep the gate closed. Total measured case time was
650.13 seconds. The 39 cases include seven development inputs.

### CUDA free answers and diagnostics

Both branches reached EOS with identical correct visible answers for code,
tool JSON and Swedish. Code matched all 20 steps and tool JSON all 69.
Swedish diverged at zero-based index 17, ending after 52 reference and
48 mixed steps. No generated code or tool call was executed.

For the four failed prompts, replay reproduced both full controls before
restoring each active expert individually. Restoring expert 40 on transfer_sv
reduced the PPL increase to 0.0571%. Restoring 442 on transfer_de brought
it to 0.0149%. Restoring 234 gave 0.1326% on transfer_es and -0.7575%
on fare_ar. These single-case interventions change the byte budget and
are diagnostics only. They cannot select a policy using evaluation data.

### Mixed CUDA multilingual answers

All eight mixed outputs reached EOS and matched the frozen target after
stripping whitespace. Seven reference outputs completed within 192 steps.
All seven had identical visible tokens across branches. Five matched
through EOS. The English reference reached the limit without EOS while
mixed completed correctly in 189 steps, so English pairwise agreement
remains unknown. Three transfer prompts still exceed the PPL threshold.
### Rejected row gains and extended English reference

The per-output W2 gain trial (one signed byte per row) reduced calibration
SSE 3.11% but increased calchat SSE 0.82%. It did not enter prompt replay.
A separate longer English reference run verified the expected answer at
203 steps. Mixed had answered correctly at 189. The original 192-step
result is unchanged. Token equality cannot be inferred from separate scores.

### W2 column-group calibration

Fit one signed byte per group of eight adjacent W2 input columns, with a
fixed scale of 1/1024 around unity. Estimate each contribution by projecting
the full mixed residual onto that group's output, regularized by one quarter
of the mean group energy. The training trace supplies the coefficients.
The separate chat calibration trace is a selection gate. Both mixed control
SSEs exactly replicated the previous run. Group gains reduced routed SSE
by 7.05% and 6.55% respectively, costing 12,288 additional bytes across
24 experts (87,113,231 bytes total). This does not establish a prompt or
generation improvement. The eight confirmation tasks remain sealed.

Grouped W2 gains passed 37/39 paired CUDA prompts across 4,894 positions.
The Swedish and German transfer cases and Arabic fare case recovered.
French transfer newly failed (+0.7923%) and Spanish transfer still failed
(+1.0505%). All 39 first predictions matched. Pooled perplexity changed
by -0.1750% relative to original, but mean KL rose from 0.00055646 for
Mixed to 0.00056428 for grouped gains. This variant does not pass.
### Rejected ternary column gains

One trit per hidden column and one scale byte per 64 columns cost
884 bytes per expert, including padding. GPU unpack reproduced every
quantized correction. Compared with Mixed, calibration SSE fell 17.08%
and chat SSE fell 2.74%. The latter was worse than grouped gains
(7.2044 versus 6.9226). The two-trace comparison rejected this variant
before prompt replay. No confirmation data was used.
### Grouped free answers and joint regression

The two prompts over the perplexity limit still matched reference generation
exactly through EOS in French (64) and Spanish (95). Grouped gains also
matched the code (20) and tool (69) traces exactly. Swedish gave identical
correct visible tokens after divergence at index 17 (52 vs 48 steps).
Solving the full regularized 512-group system on CUDA instead of the
diagonal approximation increased both routed errors (267.657 vs 266.369
and 6.9557 vs 6.9226). No downstream replay for the joint variant.

### Resident CUDA and 512-expert engineering baseline

On 24 real expert records using seeded random inputs, matched single-warp
projection kernels were timed with CUDA events, rotating order across
15 trials of 64 launches. At 10 experts the sum of W1 and W2 medians
was 41.40 us for raw MXFP4, 55.75 us for Mixed and 54.23 us after the
exponent shortcut. This is a hot-buffer microbenchmark, not a production
kernel comparison. Native MXFP4 wins. Compile tools/m5_stream_resident.cu
with nvcc -std=c++17 -arch=sm_120 --shared --cudart static -O3 into
.stream-lab/m5_stream_resident.dll and run -Mode fastresident.

The separate weights-only pilot at sublayer 67 packs all 512 experts
using GPU-learned dictionaries with 11,776 original blocks per expert.
It ignores activation sensitivity and has no protected experts. The
read-back CUDA decoder matched all 3,221,225,472 intended quantized
values bitwise. This does not imply equality with the source model.
MSP1 files including their headers total 1,306,232,705 bytes versus
1,639,972,864 ROW2 bytes. The device layout requires 1,399,062,528
bytes versus 1,711,276,032 raw. The 25.08 s loop includes writes and
read-back, excluding startup. Only routed W1/W2 tensors are included.

### Full layer CUDA quality and rotating access

The uncalibrated 512-expert version passed only 8 of 39 prompts despite
matching the first prediction on all 39. There were 48,940 calls to 472
distinct experts. Mean KL was 0.01655 and pooled perplexity rose 0.833%.
Thirty fixtures exceeded the KL limit and twenty exceeded the PPL limit.
This rejects the weights-only policy for further layer expansion.

With 512 real records resident and ten experts per step, median microseconds
per pair of independent projections across 12 samples of 843 steps were

| Schedule | MXFP4 | Mixed | Fast Mixed |
|---|---:|---:|---:|
| Repeated ten | 42.50 | 56.71 | 57.30 |
| Rotating through 512 | 45.65 | 62.78 | 62.54 |
| Recorded routes, 339 experts | 45.92 | 60.80 | 60.37 |

The schedule rotates through more bytes than fit in L2. It does not force
cache eviction or include PCIe, model routing or activations. Fast Mixed
is 31.5% slower on recorded routes. The weights-only format saves bytes
but its current decoder loses on resident projection time in all three tests.
Compile tools/m5_stream_rotate.cu as a shared library as for the resident
benchmark and run -Mode rotate.

The next diagnostic retains 132 original experts selected by normalized
routed squared errors on the eight calibration prompts alone. Its projected
ROW2 plus mixed file cost including a 64-byte bitmap is 1,392,283,473
bytes (15.10% saving). The mask covers 6,848 of 8,430 calibration calls.
This is a budget estimate before assembly, not a measured model size.
### Protected layer and CUDA activation-aware packing

Holding 132 calibration-selected experts at original precision improved
the weights-only policy from 8 to 19 passes over 39 prompts. Of 48,940
routed calls, 15,897 used 341 distinct compressed experts. Mean KL fell
to 0.002505 and pooled PPL rose 0.351%. No first answer token changed,
but twenty per-case PPL failures remain. Aggregate scores hide failures.

The next pack keeps that same mask and uses 843 calibration positions
to select dictionaries by regularized 32-column Gram loss, refine each
code by coordinate descent and restore high-impact blocks. The GPU pack
loop generated and verified all 512 records in 32.98 seconds. All
3,221,225,472 decoded values matched the intended quantized tensors
bitwise. The calibration input pass precedes the timed loop. The
protected panel uses only 380 of these records, with the remaining
132 served from the original weights.

### Sublayer 67, activation-aware calibration and host traffic

With the same 132 protected experts and the 380 remaining records fitted
using calibration activations, 32/39 paired CUDA probes pass (19/39 before).
Mean KL 0.001242, pooled PPL -0.055%, no first-token flips. Seven individual
PPL regressions exceed 0.5%, worst +1.295%, including a Swedish transfer
failure. See m5_stream_cuda_moment_summary.json. Reject for full packing.

RTX 5090, 12 rotating trials on the same 843 calibration positions,
1,582 cold transfers with the 132 protected experts assumed resident.
Pinned preframed host data to GPU, medians per input position including
empty positions: copy alone 110.60 -> 90.80 us, copy plus two independent
projections 178.17 -> 161.22 us (-9.51%). Single stream, no cache management,
host unpack, protected computation, nonlinearity or overlap. This is a
cold-path microbenchmark only. Keep MXFP4 resident as the control.

### Sublayers 65 and 67, first controlled replay

Generation with the protected layer 67 gave 10/10 correct visible answers
among completed cases, all identical to the CUDA reference. English was
incomplete on BOTH sides at 192 steps, with no token divergence. Keep this
as incomplete even if a separate longer diagnostic succeeds.

Sublayer 65: 512 CUDA records packed in 33.469 s, bitwise checked all
3,221,225,472 intended values. Protected payload estimate 1,392,358,281
bytes including mask, before any optional corrections. The first eight
diagnostic cases deliberately include five prior problem prompts.
Original and 67-only results reproduced. In 215/1431 positions the 67
top-ten set changed after intervening at 65; 235/14310 slots replaced.
Both layers: pooled PPL +0.135%, 6/8 pass; fare_fr and dispatch_en fail.
Mean KL 0.00555 vs 0.00186 for switched vs stable positions. Association
alone cannot isolate the router contribution. Keep full packing blocked.

### Expansion and correction ablations

On a recorded 160-call trace (33 mixed), direct CUDA expansion into
PyTorch output removed the decoded host round trip. All 512 original
and 380 compressed experts matched prior CUDA decoders bitwise. Median
time per expert in the protected replay fell from 3831 to 1651 us;
raw-only went from 1071 to 1091 us. Includes host preparation, no GEMV.
Do not infer production token speed from diagnostic expansion.

Rejected 4096 signed correction bytes per compressed W2. Routed squared
error fell 19.59 to 18.26 on calchat but rose 3222.76 to 3235.89 on
calibration, so the 39-case panel was correctly skipped.

### Same-position transfer overlap

With 132 MXFP4 experts resident and 1,582/8,430 selections transferred,
12 interleaved runs on 843 calibration positions gave medians per position:
serial raw 218.72 us, mixed 204.52 us; overlapped raw 193.01 us, mixed
177.04 us. Mixed cut time 8.27% vs equally overlapped MXFP4. Verified
all outputs against their own indexed device controls. No future-token
lookahead. Preframed pinned inputs, precomputed routing, two independent
synthetic GEMV inputs per slot. No activation or inference throughput claim.

### Snapshot replay control

Across eight fixed sublayer-67 snapshots, both decoding paths reproduced
every prior panel metric and expert count. The direct/old elapsed-time
ratio had median 0.673 (one alternating-order comparison per case).
This accelerates diagnostics. It excludes the prefix and is not an
inference speedup. Use direct expansion for the validated mixed records
only, retaining the original CUDA MXFP4 path.

### Full paired development panel and route intervention

39/39 controls reproduced on CUDA (4,894 positions). 65-only passed
25 cases, 67-only 32, both 29. Both layers together preserved every first
token but failed 10 per-prompt PPL checks, worst +2.214%. Pooled PPL
-0.057% hides these tails. Of 48,940 expert selections, 643 changed
across 601 positions. Fixing sublayer-67 membership to the unperturbed
top ten, while still using the perturbed gate scores for weighting, cut
mean KL from 0.003091 to 0.002784 (9.93%). Passes fell from 29 to 28.
This oracle is diagnostic, not deployable. Prioritize reconstruction
across weight blocks at constant bytes over a router-only workaround.

### English control and cross-block reconstruction

The separate 384-step replay completed at step 203 for both the unmodified
and protected layer-67 variants, correct with identical token trajectories.
The original 192-step result remains incomplete. Cross-block discrete
refinement preserved the exact 380-expert payload and improved calchat
routed squared error 19.59 to 15.62, but increased calibration error from
3222.76 to 3237.56. Rejected before evaluation.

### Re-rank on actual moment-quantized records

Use the normalized per-expert routed error of the fitted weights instead
of the weights-only proxy. With 134 protected experts (two extra fit),
the 67-only layer projects to 1,393,575,059 bytes including the 64-byte
mask, saving 15.0245%. Passes rose from 32 to 34/39. Mean KL 0.001195,
pooled PPL -0.0524%, worst +1.6474%, no first-token flips. This combines
a reranking with a slight budget change; it is not a pure ranking ablation.

### Indexed layer file and unseen-expert experiment

Mode 4 omits the constant bitmap for all-narrow records. Applied to
173 experts absent from the eight calibration traces, this allowed 152
experts to remain unmodified. Those 173 still received 2,789 calls on
the development panel. The candidate passed only 31/39 vs 34/39 for 134
protected with mixed records, despite lower pooled KL (0.001129).

Actual 512-record sublayer-67 file: 1,389,431,296 bytes, including 8,256
bytes of header/index and 16,191 padding. All records read back. Saving
15.2772% vs 512 ROW2 payloads. The protected records use lossless mode 0
with zlib scales instead of the earlier ROW2 budget estimate. This file
is a diagnostic artifact, not a deployment format or a full-model ratio.

### Reallocation at measured byte limits

Two actual indexed layer files with lossless protected records and mode 3
mixed weights measured 1,393,455,872 bytes (65, 140 protected) and
1,389,615,872 bytes (67, 134 protected). Savings relative to ROW2 were
15.032% and 15.266%. Both files were read back. Joint CUDA evaluation
passed 28/39, KL 0.003058, worst PPL +1.827%, no first-token changes.
This did not improve the prior 29/39 pass count.

Added a separate set of eight calibration inputs (842 positions). The
16-prompt policy swaps 21 protected experts per layer at unchanged byte
counts. Combined normalized calibration error improved in both layers,
while the original eight inputs alone got worse. Hold quality conclusions
until the independently scored development panel completes.

### Sixteen-prompt allocation and linked CUDA microbenchmark

Joint protection calibrated on 16 prompts achieved 27/39 on both layers
vs 28/39 at the same bytes with eight calibration prompts. KL decreased
from 0.003058 to 0.002929, worst per-prompt PPL rose to +2.482%. Rejected.

For the earlier 134-resident policy, replaying 842 new input positions
(8420 routed calls, 1866 host transfers) now links actual W1, clamped
squared ReLU, BF16 rounding, MXFP8 quantization, W2 and weighted sum.
Median CUDA time with same-position overlap: MXFP4 218.49 us, hybrid
200.49 us, -8.24%. Weighted output relative L2 vs each respective Torch
CUDA control was below 2.1e-7. This checks kernel arithmetic, not the
quality of lossy weights. Excludes routing, host scheduling, framing,
shared experts, residuals and the rest of the model.
### Cache-only acceleration with unchanged MXFP4 weights

Use 144 raw expert slots per layer (481,296,384 bytes of weights). Compare
a 144-slot dynamic LRU against fixed admission for 96 calibration-ranked
experts and a 48-slot LRU for the rest. On the 842-position second set,
median linked times fell 190.27 to 184.26 us (65) and 171.83 to 156.24 us
(67). On the 843 calibration positions they fell 1.03% and 5.88%. The
96+48 split won among six tested splits in all four replays. With 65,
the split fetched more records but allowed overlap of transfers and
fixed expert execution. Individual W2 outputs matched resident control
bitwise; aggregate relative L2 below 6e-8 vs the reordered control.

These tests replay per-position routing from prefill and preserve cache
across prompts. Plans use only current and past positions; their creation
and the static seed are outside the timer. The 30% reduction vs no reuse
on the second set is NOT a comparison to the engine: its place_core
already manages a shared LRU. Test global capacity and online scheduling
before inferring any end-to-end benefit.

### Shared CUDA cache replay (original weights)
Rank on calwide, replay 842 calplus prompt positions as serial tokens over 28 layers.
With 4032 global slots and identical equal-layer seed sets, fixing 96/layer
cuts continuous misses from 44235 to 41939. Resetting per prompt reverses it
(39211 to 40600). Including initial load, 45971 transfers exceed empty LRU
(45671). At 2016 and 6048 slots the same fixed fraction also loses against
seeded LRU. Do not deploy this policy based on isolated-layer timings.
This measures transfers, not throughput or real decode. Validate on generated routes.

### Demand-loaded retention, calibration only
All eight calplus CUDA prefill traces match their earlier hashes. Captured 48
actual greedy decode positions each, 384 total. With serialized prefill,
permanent 96/layer pinning in 4032 slots increases decode misses from 18276
to 22288. Reject. For batched layer-major prefill the new CUDA replay uses
one stamp per distinct layer visit, matching serial CUDA at chunk 1 and
independent PyTorch GPU placement on two batched prompts. Start empty.
Freeze the following policy before separate answer traces: rank globally by
calwide frequency, give the top 3360 of 14336 experts 112 visits of eviction
credit on access at 4032 slots. At chunk 32 decode misses 18546 -> 17689
(7/8 improve), total 64985 -> 63606. At chunk 256 decode 21385 -> 19052
(8/8), total 62044 -> 58962. These are exploratory minima on calplus, no
wall-clock gain established. Default LRU reference, no speculative decode.

### Answer traces, placement and mapped-host transfer
All 11 original CUDA answers passed the existing scorer (956 decode inputs,
including the 203-step English answer). Confirm remains unused. The frozen
calwide-frequency retention rule loses on chunk 32 (36666 -> 37751 misses,
continuous). On default chunk 128, empty 4032-slot reset, misses fall from
40689 to 39499. After token 16 only 29754 -> 29412. Ordered calwide preload
and other budgets are in cuda_seedcache. Neither 2016 nor 5964 slots is an
actual memory-limited serving test. No draft routes are present.

Isolated place_core from engine/m5.cu, exact per-visit CUDA simulator checks,
default chunk 128. Position-weighted per-case medians in us/decode token:
original 106.06 vs credited 139.71. Preload eight eviction keys per thread
once per layer visit, remove selected winners in registers, CUDA warp mins:
88.91 LRU and 104.72 credited. Diagnostic only: fixed 4032 slots, bounded
20-bit visit stamp, rejects overflow. No production kernel edits.

Real k_fetchl transfers with 4032 physical GPU slots; one 512-expert layer
of pinned original MXFP4 payload reused across 28 logical layers, metadata
only during prefill. Check changed resident bytes on GPU. Two ABBA cycles
after warmup. Original vs naive credited 2991.92 -> 2952.27 us; paired
original vs register credited 3016.85 -> 2952.56 us (-2.13%, 8/11 faster).
No projection math, concurrent mixer, draft, or E2E timing. Rebuild DLLs
with bench/build_m5_stream_replay.cmd in an x64 MSVC + CUDA environment.

Next freeze a different rule on calplus: rank by prompt count, tie by
calwide, top 3360 receive credit 224 only AFTER prefill. Chunk 32 reset
18548 -> 16478, chunk 128 reset 21264 -> 19072. The same 11 answer traces
are diagnostic reuse, not a new independent quality set. Exclude ranking
and initial credit installation from decode timing.

### Frozen prompt-local policy on reused answer traces
Original placement vs register credit applied only after prefill (224 visits,
top 3360 by prompt count, tie by calwide). 956 decode positions, misses
40689 -> 37762. Position-weighted per-case median of 4 CUDA samples per
arm 3008.00 -> 2812.48 us (-6.50%), lower on 11/11 cases. Same transfer
limitations above. Ranking and installation are not timed. Next independent
decode routes from eight breadth/dispatch prompts. No quality promotion.

### Fresh decode prompts and longer clocks
Eight different inputs (four breadth, four dispatch), all SHA distinct from
calwide/calplus and previous answers. 493 generated decode visits per layer
(4 capped at 96, 4 reached EOS, no answer quality claim). Credit 224, top
3360 ranked on actual prompt usage, installed after prefill. Including CUDA
ranking + installation (~311 us per prompt), weighted medians 3212.52 ->
3061.80 us per token for placement and transfer only (-4.69%, 8/8; ABBA
cycles -4.66/-4.72%). Against register LRU: 3182.95 -> 3055.86 (-3.99%,
8/8). Misses 23218 -> 22054; after 16 tokens 14329 -> 13647.
Independent simulator parity on every visit. No draft or E2E result.
Full-clock variant validated on two traces at 512,2016,4032,5964,8192 slots,
three clock origins through UINT32_MAX including the former 20-bit limit.
Swedish misses increased 5693 -> 5773 at 512 slots. Avoid universal enable.

### Full clock and variable capacity
The same eight traces using 46-bit keys against original LRU gave -3.47%
at 4032 physical slots, -2.69% at 2016, both 8/8. The 2016-slot test
reserved 8774483968 bytes in PyTorch at peak. These are isolated replay
budgets, not whole-model VRAM or token throughput.

### Scale-conditioned entropy screening
CUDA joint histograms over all 512 experts each at 65 and 67. Ideal
empirical entropy coding conditioned on block exponent saves ~5.1% vs
ROW2 preserving every nibble, ~7.4% merging signed zero. This applies
only to the tested contexts. Enumerated 64 symmetric magnitude partitions
per exponent, matrix and expert, with FP16 centroids and 16 bytes estimated
metadata per live context plus 64 per expert. At lambda .064 the estimated
savings are 19.25/19.58% at 6.78/6.94% relative weight L2. No encoded file
or GPU decode speed is implied. Check reconstruction quality before any
physical encoder work.

### Reject unprotected scale-conditioned centroids
Same table digests on all 39 inputs, reference NLL exactly matched. At
lambda .064 only 23/39 pass each single-layer test and 10/39 pass both.
Both layers: mean KL 0.012115, worst PPL +6.090%, 1111 changed routing
positions, no greedy first-token change. No physical pack warranted.

### Fixed 16.5% empirical savings target
Calwide frequency protection chose 117/130 exact experts: 21/39 pass
both, mean KL 0.004214, worst PPL +3.383%. Independent W1/W2 protection
by measured routed calibration error improved this to 24/39, KL 0.003343,
worst +3.265%, 522 switched positions. W1-only protection chosen 95/112
times vs W2-only 2/2. Neither candidate meets the gate. These are ideal
rates from histograms with estimated metadata, not on-disk results.
### Tiered expert allocation
Allowing three reconstruction rates per W1 and W2 on 16 calibration inputs
gave 28/39 at estimated 16.5% savings (355 route changes, mean KL .001839,
worst +1.762% PPL). Diagnostic 10% savings gave 30/39 (129 changed, mean
KL .001374, worst +1.790%). Neither passed. At 16.5%, no W1 took the
coarsest quantizer, suggesting a W2-only experiment with finer assignment.

### Channel precision screen
Kept W1 exact, compressed about 56% of W2 input channels by calibration
energy after weighted squared ReLU and MXFP8, smoothed with W1 row norm
to the fourth power. Independent recomputation reproduced both masks.
Actual masked histograms imply 16.54/16.57% ideal savings including
estimated metadata. No file was built. Both layers passed 23/39, mean
KL .003328, worst +3.420% PPL, 440 route changes. Reject.
### Real adaptive MTP schedules
Rebuilt the unmodified CLI and recorded the same eight prompts, 523 generated
tokens. The first replay incorrectly counted prefill history as expert work.
spec_read passes experts=false. After correcting that boundary, CUDA replay
matched every CLI aggregate transfer count and choice count. At 4031 empty
slots 27330 -> 26576 decode loads, but draft loads 1423 -> 1471. With the
same real mapped-host transfer protocol, placement and fetch 3569.74 ->
3498.74 us/token including setup, -1.99% (5/8; ABBA -1.84%, -2.23%).
Frozen schedules exclude policy feedback on speculation, not E2E.
Exploratory sweep: simply tie-break on ID, with no draft bonus, gives
26498 at 4031, 49345 vs 51372 at 2030, 15033 vs 16325 at 5974. Reducing
draft misses by preferential retention often costs more trunk misses.

### Adaptive draft cache budgets
Same recorded 523 generated tokens. ID tie break without corpus dependencies.
At 5974 physical slots, 16325 -> 15033 misses and 2156.39 -> 2026.61
us per generated token, including setup (-6.02%, 7/8). At 2030 slots,
51372 -> 49345 misses and 6348.16 -> 6149.21 us (-3.13%, 8/8).
Draft misses increased 1356 -> 1382 and 1806 -> 1972 respectively.
Measured placement and mapped transfers only, not service performance
or whole-model memory limits. Next verify actual unchanged-weight CLI
token and route parity with deterministic single-draft windows.

### Fixed single draft, real CUDA CLI
Fresh processes at 4031 slots, unchanged MXFP4. All 523 emitted IDs
and all routed expert sequences matched across eight prompts. Both
CLI counts independently reproduced in CUDA replay. Total transfers
89704 -> 88930 (-0.86%, includes prompt). No speed claim from traces.

### Fixed single draft at 5974 slots, 32 independent CLI processes
ABBA/BAAB balanced across eight prompts, two samples per arm per prompt,
identical output digests and choice counts to the 4031-slot control.
Pooled decode after first token 152.22 -> 154.93 tokens/s (+1.78%),
7/8 prompts faster, French -1.08%. Prefill sum 11.363 -> 11.378 s,
cold first token mean 22.463 -> 22.511 s including process model setup.
Peak whole-device samples 26524 -> 26388 MiB. Short generations and
low repeat count, exploratory only. No server or long-context claim.

### Fixed single draft at 1885 slots and replay controls
32 fresh CUDA processes, observed whole-device peak 13498 MiB on
RTX 5090. Pooled decode 89.98 -> 91.40 tokens/s (+1.58%, 6/8 wins).
Order AB +1.04%, BA +2.13%. Omitting any one prompt +1.35 to +2.03%.
Cold first token mean 22.592 -> 22.667 s. Mixed result, small decode
benefit only. Identical output digests and choice counts for both budgets.
Independent GPU replay matches all 64 CLI transfer counts including
prefill. Decode loads 55644 -> 53538 (1885), 16805 -> 15453 (5974).
At 5974 AB +1.58%, BA +1.97%, omit-one +1.45 to +2.16%. Payload is
the logical MXFP4 fetch size, not a hardware PCIe counter. A memory
budget on 5090 cannot predict throughput on a different GPU.

### Reuse credit diagnostic (GPU replay only)
Three saturating hit increments after prefill, reset on eviction.
At 1885, adding 28 per hit to initial 224 reduces 53538 -> 52945
decode transfers, late half 25566 -> 24983. At 5974 it regresses
15453 -> 15460. Zero increment matches prior fixed CLI controls.
Do not promote this incremental change without real timing.

### CLI phase attribution
Summed rounded milliseconds per round times the corresponding round
counts, 606 rounds per arm, not end-to-end request time. With prompt
credit the window batch accounts for 87.14% at 1885 slots and 80.18%
at 5974. The window batch saves 197.62 / 124.93 ms over each panel
versus unmodified LRU, while draft steps cost 17.01 / 4.94 ms extra.
This does not isolate fetch time from GPU compute or stream overlap.

### Fixed single draft at 2436 slots (16 GiB guard)
8.2 decimal GB expert budget, same 32 balanced CLI launches.
99.68 -> 101.54 tokens/s (+1.87%, 7/8 prompts, AB +1.88%, BA +1.86%).
Omit-one gains +1.67 to +2.33%. All greedy hashes matched. Whole-card
observed peaks 15157 / 15107 MiB. Independent CUDA replay exact,
46414 -> 44347 decode loads. Window batch 86.45 -> 85.94% of round
time. Candidate 91.40 -> 101.54 tokens/s across separate 1885 -> 2436
slot series, not an interleaved comparison. CLI decode on 5090 only.

### Adaptive CLI at 2436 slots
32 ABBA/BAAB launches on RTX 5090, all greedy outputs identical.
100.04 -> 102.44 tokens/s (+2.40%, 7/8), peak 15308 / 15110 MiB.
Rounds 702 -> 685, guard pauses 103 -> 52, drafts 632 -> 664.
Windows of width 1/2/4: 327/348/27 -> 286/371/28. Batch verification
86.18 -> 85.40% of round time. Unlike the fixed-depth test, wall time
feeds back into scheduling, so the change includes different decisions.
No direct paired adaptive vs fixed comparison or 5080 inference.

### Fixed single draft, measured side stream
Generated credit diagnostic CLI only. CUDA global timer stamps reset
after prefill. Both capacities 8484 trunk visits, zero invalid stamps,
identical output hashes, choices and transfers to uninstrumented builds.
At 2436 slots 42529 trunk misses, 2742.16 ms fetch summed, of which
623.14 ms intersects the shared expert. Removing transfers while holding
other durations fixed would save at most 1717.62 ms (3.28 ms/generated
token). At 5974 slots 14140 misses, 952.12 ms fetch, 226.40 ms overlap,
368.71 ms exposed upper estimate (0.70 ms/token). The two fractions
are not complementary. Instrumentation affects scheduling. Excludes MTP
draft transfers, prefill and any savings from changes to compute.

### Offline future visits diagnostic
Same LRU prefill followed by prompt224. After protecting all requested
experts, favor the nearest future visit within the horizon. CUDA next
indices via stable sorting. Small eviction self-test, LRU and prompt224
controls passed. Fixed schedules, no answer information used in engine.
At 2436 slots current/29/116/all visits: 44347/42340/38598/27589
decode transfers. At 5974: 15453/15226/14753/12409. Perfect prediction
of just one next visit saves only 98 and 7 loads respectively. This is
a diagnostic, never a causal policy or measured speedup.

### Loaded model, sequential CLI
Eight prompts twice in each process, ABBA, 128 requests with exact
greedy output and choice counts. Expert residency across requests,
no KV reuse. Second pass 2436 slots: mean first token 809.23 -> 809.29
ms, decode 100.14 -> 102.50 tokens/s, including prompt 45.02 -> 45.48.
5974 slots: mean first token 541.52 -> 539.27 ms, decode 156.72 ->
160.07, including prompt 68.65 -> 69.44. Most latency remains in
prefill for these short responses. No service, queue or networking.
The first runner name collided with an existing microbenchmark, so
use warmcli for this run. The old microbenchmark remains unchanged.

### Prompt temporal feature screen
All CUDA replay controls exact. Eight temporal bins plus a rank ramp
gave 44105 vs 44347 transfers at 2436, 15257 vs 15453 at 5974.
At 1885 the best candidate was a different rule (53304 vs 53538).
No promotion. Focus on prompt processing latency.

### Side-stream transfer grid
ABBA, same credit binary and exact choices, misses and outputs across
128 requests. Switching M5_FORK_FETCH_BLOCKS from 128 to 64 increased
decode from 101.76 to 102.47 (2436) and 158.39 to 160.51 (5974).
Including prompt, 45.13 -> 45.29 and 68.03 -> 68.45 tokens/s.
Small effect, no default change.
### Exact-width prefill for 114?158 tokens
128 resident requests, ABBA, identical output hashes and choice counts.
Second pass at 2436 slots: mean first token 806.19 -> 652.01 ms,
decode 102.53 -> 100.56 tokens/s, including prompt 45.59 -> 50.59.
At 5974: 552.48 -> 529.45 ms, 156.95 -> 157.94 and 67.91 -> 69.77.
An independent 16-request CUDA audit at 2436 matched 954700 ordered
expert IDs and 18022 normalized visits against the original fixed CLI,
after regrouping only the prefill segments. No long-context claim.

### Causal credit during single-pass prefill
GPU replay replaced the post-prompt global ranking with per-layer
request counts, used only after the layer was visited. Cold decode
loads 46669 -> 43987 for scale 16 at 2436 slots, 15929 -> 14623
for scale 32 at 5974. Selected on these prompts. Verify live timing
and a separate panel before recommending either setting.
### In-kernel prompt weighting on the one-pass panel
128 resident calls, paired fixed MTP. With 2436 slots, the second pass
improves from 99.23 to 102.53 decode tokens/s and 50.00 to 50.79 with
prefill. First pass with prefill falls slightly (49.34 -> 49.07).
At 5974 slots second pass improves from 158.41 to 162.76 decode and
70.08 to 70.86 including prefill. Both first cold requests match the
independent per-layer simulation. Greedy hashes and choices match all
controls. These are development results on the selection panel.

### Separate eight-prompt performance panel and scored functions
New performance prompts 104?186 tokens, including Swedish. Stock vs
one-pass plus layer credit, ABBA, 128 requests across both budgets.
All greedy IDs and choice counts match. At 2436 slots mean first token
784.81 -> 640.39 ms, decode 99.78 -> 103.07 tokens/s, including
prompt 47.64 -> 53.67 (+12.67%). At 5974 slots 519.32 -> 507.19 ms,
160.37 -> 164.13 decode, 74.07 -> 75.83 including prompt (+2.37%).
Separately, 11 functional prompts including code, tool JSON and Swedish,
extended one-pass floor to 48 with non-power-of-two graph capture off.
All four arm/budget combinations passed exact visible answers and EOS.
All 44 generation hashes and choice counts match the original per task.
No sealed confirm, prefix reuse, long-context or HTTP claim.

### Ordered routing audit with per-layer credit
The combined one-pass and causal credit builds at 2436 and 5974 slots
each matched all 954700 IDs and 18022 visit boundaries of the earlier
one-pass audit on the original performance panel. Separate captures,
same SHA-256. The baseline uses normalized prefill boundaries only.

### Wider chat panel
The first raw text trial ended immediately with EOS on the original
engine, yielding no decode sample. Replaced with identical chat turns
asking both arms to summarize verified English/Swedish excerpts.
Lengths 296,316,269,384,243,255,256,257. All 128 fixed-MTP continuations
matched for 96 tokens, all reached the cap. No completed-answer or
quality claim. At 2436 slots mean first token 1518.72 -> 1001.31 ms,
decode 95.86 -> 98.36, request throughput 38.25 -> 48.80 tokens/s.
At 5974 slots 1080.72 -> 882.20 ms, 152.24 -> 157.43 and 56.31 ->
64.62. Whole-device peaks 15351 / 26571 MiB for the candidate.
CLI only, the server can use a separate long reader at 384.

### Adaptive MTP, 16 distinct prompts, ABBA (128 requests)

Both arms use adaptive speculation. Same greedy outputs within the test
limits despite different window decisions. Exact prefill + layer retention
at 2436 slots: mean TTFT 801.7 -> 667.4 ms, decode 99.09 -> 100.51,
including prompt 46.01 -> 50.97 tokens/s (+10.8%), sampled peak 15170 MiB.
5974 slots: 538.6 -> 524.6 ms, 155.99 -> 161.04 decode, 70.24 -> 72.29
including prompt, peak 26432 MiB. Sequential CLI, no HTTP or KV reuse.

### Isolating --one-pass in the pilot CLI

Default off. Rebuild the wide panel with build_m5_stream_widecli.py before
build_m5_stream_onepass.cmd. MSVC initially hit C1061 in the main argument
chain, fixed by parsing the flag before the chain. Direct CLI smoke matched
the greedy hash and 74,250 route entries including boundaries. ABBA, same
resident binary, both with --batch-max 384, ordinary cache, fixed MTP,
128 requests. Generated IDs (96-token cap) and choice counts match controls.
2436 slots: mean TTFT 1298 -> 1018 ms, decode 96.25 -> 95.45 tokens/s,
incl prompt 42.01 -> 47.69 (+13.5%), peak candidate 15487 MiB.
5974 slots: 993 -> 881 ms, decode 149.99 -> 141.75, incl prompt
59.03 -> 61.89 (+4.8%), peak candidate 26572 MiB. The decode regression
matters for longer outputs. Keep opt-in pending more workloads. No change
to server policy. These comparisons do not include layer retention.

### Balanced chunks at --batch-max 384 (generated CLI only)

Eight repeated excerpts 385..1280 tokens, two cycles per process, ABBA
per budget. Fixed MTP, same binary and allocation. All 128 capped
outputs and choice counts match. No comparison to server LongRead.
2436 slots: mean TTFT 2.816 -> 2.412 s, misses 1028382 -> 858700,
decode 94.91 -> 95.95, including prompt 25.15 -> 28.22 tokens/s
(+12.2%), sampled candidate peak 15370 MiB. Largest TTFT reduction
on tools767 (3.477 -> 2.389 s), little change at 512.
5974 slots: mean TTFT 2.526 -> 2.290 s, misses 701598 -> 620698,
decode 143.87 -> 142.21, including prompt 30.13 -> 32.45 (+7.7%),
candidate peak 26648 MiB. Compare to the stronger 512 baseline before
considering promotion. No claims of generalization to natural conversations.

### Isolating per-layer retention on longer generations

Same generated resident binary, exact prefill, wide eviction kernel and
fixed MTP. Only the credit scale changes (zero vs 16/32). ABBA on both
budgets. All 128 requests matched token hashes and expert choice counts,
including the first 96 tokens against the separate one-pass control.
Six of eight prompts hit the 256-token cap, two emitted 206 and 219.
At 2436 slots, misses 968542 -> 947660, decode 100.07 -> 101.81 (+1.7%),
including prompt 71.24 -> 72.14 tokens/s, TTFT 1001 -> 1000 ms, sampled
candidate peak 15321 MiB. At 5974 slots, misses 401736 -> 366148, decode
158.62 -> 166.55 (+5.0%), incl prompt 100.67 -> 103.89, TTFT 896 -> 894
ms, peak 26794 MiB. Mean decode time fell on 8/8 prompts at each budget.
This isolates the retention effect on this panel only, not a comparison
against the default HTTP engine or a semantic evaluation.

### Balanced chunks against --batch-max 512

ABBA, same binary, 128 requests. Generated IDs (96-token cap) and
choice counts matched 384 control. At 2436 slots mean TTFT 2392 -> 2179
ms, decode 96.59 -> 95.99, incl prompt 28.44 -> 30.30 tokens/s (+6.5%),
candidate peak 15455 MiB. At 5974 slots TTFT 2115 -> 2118 ms, decode
144.61 -> 137.11, incl prompt 34.63 -> 34.15 (-1.4%), peak 26926 MiB.
Reject unconditional balancing. At 513 tokens, splitting 512+1 into
257+256 increases expert reloads and full-budget TTFT by about 0.37 s.
At 511 tokens the single pass saves about 0.40 s. Test preserving
complete 512 chunks and consolidating only the final partial chunk.

### Natural project excerpts, normal adaptive MTP

16 distinct code and documentation inputs pinned to f7bc9d6, 357..1258
tokens. Eight Swedish requests and eight English. Same binary ABBA,
balanced vs ordinary 512. All 128 responses reached the 96-token cap,
with matching greedy hashes. This is prefix parity only. At 2436 slots
mean TTFT 2907 -> 2618 ms, decode 101.30 -> 100.06, including prompt
24.97 -> 26.91 tokens/s (+7.8%), sampled candidate peak 15451 MiB.
5974 slots: 2625 -> 2499 ms, 138.85 -> 134.03 decode, 29.01 -> 29.93
including prompt (+3.2%), candidate peak 26918 MiB. Do not extrapolate
to long answers. Test exact tail and decode retention separately.

### Whole-prompt retention on natural inputs

Read counts observed after all chunks, then normalize by prompt length.
Checks on all 128 requests: 28 x 10 choices per input token, split miss
totals and greedy hashes matched. All answers capped at 96. ABBA, same
binary and balanced prefill, adaptive MTP. At 2436 slots decode misses
269819 -> 263385, decode 98.01 -> 101.52, incl prompt 26.34 -> 26.98
tokens/s. The last control was slower, so report both pairs: +1.31%
and +5.85% decode. Do not assign the TTFT change to retention.
At 5974 slots decode misses 145431 -> 129183 (-11.2%), decode 134.32
-> 140.63 (+4.79% and +4.60% per pair), incl prompt 29.97 -> 30.30.
Mean decode improved on 16/16 prompts for each budget. Sampled candidate
peaks 15450 and 26725 MiB. This isolates retention versus zero bonus,
not versus the original scheduler. See report_m5_cuda_docpairs.py.

### Exact final partial chunk, natural requests

Preserve 512-token chunks and read a final 64..511 tokens at exact width.
Against regular 512, same binary, adaptive MTP, all 128 capped 96-token
prefixes matched. At 2436 slots TTFT 2906 -> 2603 ms, decode 101.70 ->
99.92, including prompt 25.00 -> 27.02 tokens/s (+8.05%), 12/16 tasks
faster overall but 0/16 faster decode, sampled peak 15658 MiB. At 5974
TTFT 2654 -> 2435 ms, decode 138.02 -> 136.36, incl prompt 28.73 ->
30.66 (+6.72%), 16/16 faster overall, 8/16 faster decode, candidate
peak 26742 MiB. Validate longer generations with retention before adoption.

### Combined exact tail and whole-prompt retention, adaptive MTP

Original schedule and placement vs exact tail, wide eviction and prompt
retention. Same 16 English/Swedish tasks. Every output reached 256 tokens
and matched the control hash. 2436 slots: mean TTFT 2961 -> 2576 ms,
decode 98.82 -> 100.20, incl prompt 46.19 -> 50.00 (+8.23%), 16/16
faster overall, +10.06/+6.40% in the two pairs. Peak 15469 MiB.
5974 slots: TTFT 2583 -> 2497 ms, decode 150.27 -> 148.23, incl prompt
59.82 -> 60.71 (+1.49%), only 8/16 faster overall, median task -0.46%.
Peak 27022 MiB. No default promotion. Investigate full-budget decode
with fixed windows, since adaptive draft counts differ between arms.

### Adaptive functional check through EOS

All 11 tasks (code, tool, Swedish and eight transfer tasks) completed
and passed on original and combined builds at both budgets. All 44
output hashes matched the fixed-window reference, 794 tokens in each
11-task group. This panel checks completion and task scoring separately
from the capped long document benchmark. No server or sealed split.

### Standalone opt-in --exact-tail

Direct m5 CLI, --spec --batch-max 512, default off. On CUDA, 991550
ordered expert choices across 511/513/767/1280-token inputs matched the
ordinary CLI after regrouping prompt chunks by layer. Decode traces
including boundaries identical. All greedy hashes matched the fixed
control through 96 tokens. Fetch counts 33184 -> 17529, 16779 -> 16779,
34847 -> 25358, 31425 -> 31425. No change to HTTP behavior.

### Combined document panel with MTP fixed at one draft

Same 16 English/Swedish document requests. All 128 runs matched adaptive
256-token hashes. Controlled choice counts and 4828 two-position windows
per arm per budget. At 2436 slots mean TTFT 2966 -> 2578 ms, decode
99.19 -> 101.00 tokens/s, incl prompt 46.23 -> 50.17 (+8.52%), 16/16
faster overall, candidate peak 15471 MiB. Pair decode gains +3.51% and
+0.14%. At 5974 slots TTFT 2580 -> 2435 ms, decode 154.66 -> 154.80
(+0.09%), incl prompt 60.53 -> 62.71 (+3.61%), 14/16 faster overall,
peak 26747 MiB. No meaningful full-budget decode gain despite 9.08%
fewer total fetches. Compare speculation strategies in one binary next.

### Same-binary speculation crossover, 5974 slots

Mirrored auto / no-copy / single-draft order. Identical 256-token hashes
on all 96 runs. Decode 150.42 / 149.47 / 154.76 tokens/s, including
prompt 61.92 / 61.03 / 62.67. Fixed won 11/16 tasks vs auto with
154.75 and 154.77 in the two runs. Disabling copy alone varied 146.82
to 152.21 and won only 3/16. The fixed arm had 250190 decode misses
vs 249591 adaptive despite faster decode. Do not select by misses alone.

### Same-binary speculation crossover, 2436 slots

Mirrored fixed / auto / no-copy. All 96 runs matched 256-token hashes.
Fixed 101.06, auto 98.44, no-copy 100.44 tokens/s decode; including
prompt 50.21 / 49.06 / 50.04. Fixed beat auto on 13/16 tasks. Auto
varied 96.50 to 100.46, fixed 101.07 to 101.04. No-copy had fewer
decode misses than fixed (678726 vs 724016). Peak observed 15726 MiB.
These are document workloads, insufficient to set a universal policy.

### Fork profiling, fixed-window document requests

Per-request GPU timestamps, matching uninstrumented outputs, windows
and misses on all 64 calls. Each group covers 4080 decoded tokens
and 67592 trunk visits. At 5974 slots, side misses 121952 -> 118187,
estimated exposed fetch 0.678 -> 0.699 ms/token. At 2436 slots,
351968 -> 347514, 3.121 -> 3.148 ms/token. Shared-expert intersection
is about 20-21% of fetch time. Exposure is an upper estimate with
other durations held fixed. Instrumentation affects scheduling.
Fewer misses did not translate to less exposed fetch. Sweep the
side-stream grid while keeping placement and draft decisions fixed.

### Moving the placement barrier after all victims

One block barrier per list instead of one per victim in the generated
wide placement loop. All 128 runs matched hashes, choices, windows and
split traffic. Full budget decode 154.72 -> 152.00, incl prompt 62.68
-> 61.41 tokens/s. At 2436 slots 99.61 -> 101.07, incl prompt 49.37 ->
50.21, but the first pair was essentially tied and the final control
slowed to 98.17. Reject this change. No production kernel edits.

### Fixed-window side-stream grid, 192 matched calls

Mirrored controls in one diagnostic binary. At 2436 slots 128/64/32
blocks delivered 101.06/100.64/102.11 tokens/s decode and
50.18/49.68/50.42 including prompt. 32 won 16/16 vs 128. At 5974
slots 128/64/32 delivered 152.69/156.72/154.86 decode and
61.64/63.00/61.78 including prompt. 64 won 16/16 vs 128. The
full-budget 32 runs ranged from 151.87 to 157.97 and 128 from
150.62 to 154.81, so do not claim a unique optimum. All non-time
request counters and token hashes matched fixed combo controls.

### Layer and miss-count breakdown of side-stream latency

All 49 counters per request reconcile with aggregate kernel timings.
Per group, 2414 fixed rounds and 67592 trunk visits. At 2436 slots,
prefill/trunk/drafter fetch counts were 366904/351968/13571 originally,
285787/347514/14494 combined. At 5974 slots 283356/121952/6663 vs
249479/118187/6908. Layer indices 1, 2 and 4 (zero-based) account for
about 28% of the combined exposed transfer estimate at 2436 and 33.5%
at 5974, despite representing 3 of 28 layers. At 5974 the combined
policy actually increases misses there. A miss in layer 1 averages
about 41 us exposed vs 2 us in layer 15. Use baseline costs to test
causal credit weighting on independent short traces. Timing proxies
exclude draft cost and do not establish end-to-end speedup.

### Four vector reads per transfer thread (load4)
Mirrored 32 / 16 / 16x4 grid crossover with fixed combo, 16 documents
and a 256-token limit. All 192 requests matched the reference token
hashes, draft counts, choices and misses. Sampled peaks 15749 / 26949 MiB.
16 GiB decode 100.46 / 100.76 / 101.59 tok/s, including prompt
49.66 / 49.91 / 50.30. Full 157.33 / 157.54 / 154.12, including prompt
62.89 / 63.13 / 61.81. Vector unroll wins 10/16 small but 0/16 full
against 32 blocks, and full repeats vary from 151.59 to 156.73.
Reject a general switch. Only reconsider for constrained cache with a
fresh panel. Benchmark variants only, no engine default change.

### Replacing equal miss prices with measured layer costs
CUDA cache trace replay over eight languages. Uniform, square-root and
linear weighting of per-layer prompt reuse by exposure per miss.
Uniform matched prior trunk + draft controls. Total misses rose
43987 / 44026 / 44442 (16) and 14623 / 14663 / 15004 (full).
Trunk-only estimated exposed ms using baseline costs fell
1544.58 / 1519.73 / 1505.11 and 298.89 / 272.62 / 253.55.
With combo costs: 1563.78 / 1537.59 / 1521.61 and
319.47 / 291.26 / 270.67. Both sets of costs derive from the same
source panel. This model ignores overlap changes, draft costs and
incremental eviction work. No throughput inference. Test linear vs
uniform in an independent document ABBA before considering adoption.

### Measured cost weighting on unseen documents, full cache
Fresh pinned 16-source English/Swedish panel. Same binary, uniform /
linear / linear / uniform, four sequential runs. 64 matching output
hashes, draft counts and choice totals (not a semantic quality score).
Full decode 152.30 / 152.55 / 152.54 / 150.55 tok/s. Pooled uniform
151.42 vs linear 152.55 (+0.74%), including prefill 68.45 vs 69.01.
Decode misses rose from 267128 to 267562. Within uniform repeat spread.
Do not promote based on proxy savings. 16 GiB start deferred by guard
(exit 75, background VRAM observed above 1750 MiB). Preserve full runs.

### Full cache profile of priced retention on new inputs
32 additional instrumented requests matched their uninstrumented
controls including output hashes, prompt/decode misses and draft counts.
Per arm: 66808 trunk visits and 4080 decoded tokens. Trunk fetches
126443 -> 126677, draft 7121 -> 7104. Layers 1/2/4 together shed 828
misses. Exposed transfer upper estimate fell 0.7871 -> 0.7612 ms/token
(-3.29%), much less than the short-trace cost model implied. Total
fetch time slightly increased. Keep default unchanged.

### Lossless activation-dependent W2 traffic screen
CUDA real routed MXFP8 hidden activations on two calibration sets,
16850 visits per layer. Exact equality on one masked W2 projection
per visited expert (414 + 407). Pairing adjacent input channels into
768-byte slabs, keeping both scale matrices, could avoid 40.1-40.2%
of combined cold expert bytes at 65, 43.8% (plus) at 67. Does not
shrink weights. 16 GiB costdoc paused after A/B at 15653/16282 MiB
(exit 75), no incomplete comparison used.

### Measured pinned host transfer with a GPU activation mask
CUDA events on 64 evenly sampled visits per layer. All transferred
bytes matched, skipped bytes retained a sentinel. Six measurements
per arm per batch, mirrored order. Median microseconds per expert
for full vs prefix + conditional W2 copies at batch 1/4/8 respectively:
65: 66.40/45.62, 65.38/40.31, 65.03/39.03.
67: 71.02/43.43, 74.64/38.46, 63.75/36.92.
Activation was already available. No projection, cache refill,
current engine layout conversion, or end-to-end speedup implied.
A partially fetched expert cannot be marked resident as complete.

### Transposed W2 projection and complete cold expert path
The same transposed payload in all three modes. Full staging, selective
staging or direct pinned W2 reads. 64 visits per layer, six observations
per mode and group size. All modes produce identical GPU output inside
this pilot, with maximum absolute error vs CUDA matmul 1.53e-5 at 65
and 3.82e-6 at 67. Transposed W2 uses a different accumulation order
from the engine. With precomputed hidden, median batch-four us/expert
70.45 / 45.63 / 95.08 and 68.35 / 41.19 / 67.24.

Including W1 from engine k_exp1 (independent pointer and stride, bf=0,
aq=1) and activation-dependent fetch, batch 1/4/8 median us/expert:
65 full 86.64/74.24/70.89, selective 65.19/48.73/47.34,
direct 156.77/108.40/98.78. 67 full 84.48/71.95/68.41,
selective 61.96/44.04/40.76, direct 100.61/71.66/66.85.
Reject direct. Compare selective against original layout with exact
engine W2 accumulation before any CLI trial. No cache hit or refill
costs, MTP overlap, routing, weighted sum or serving included.

### Engine-order cold expert test
Extract k_exp1 and k_exp2 arithmetic from engine/m5.cu with one
independent expert per visit, before weighted summation. Matched raw
MXFP4 layout vs transposed host W2 slabs, retaining the same stale
bytes for skipped pairs during a visit. Naive restore barely wins at
batch one (80.63 -> 80.24 and 80.64 -> 78.48 us). Shared-memory 32x32
transpose reduces this to 65.60 and 64.06 us. Both paths give equal
float outputs by torch.equal. Eight separate wide calibration strata
per layer, 64 visits each, varying stale-byte sentinels. Same tiled
binary. Pooled median us per expert over 48 times per arm, batch 1/4/8:
65: 81.38/71.12/68.05 -> 65.73/49.20/46.12.
67: 81.28/71.14/68.06 -> 63.49/46.36/43.78.
Wins in 8/8 strata at each width for each layer. 1024 visits total.
Exact agreement between arms, max abs vs torch matmul 1.53e-5.
These are independent cold visits, excluding cache persistence and
concurrent work. No inference throughput claim. Missing pairs cannot
be reused without a validity mask or bypass.

### Repeated expert visits, separate validity per adjacent channel pair
Replay 842 calibration positions per layer, ten routed experts each.
Per-layer LRU with 84 or 206 slots, same schedule for both arms. Counts
exclude the LRU calculation, include all W1/W2 projections, conditional
refills, validity reset on eviction and restore. Timed outputs matched
uncached full transfers. All prompts concatenated. Each visit uses
one position. Slot counts are analogues, not a whole-engine VRAM test.
Median us per position, dense -> partial:
65: 84 slots 178.23 -> 157.94, 206 slots 96.21 -> 101.15.
67: 84 slots 152.95 -> 133.13, 206 slots 80.90 -> 88.55.
Despite lower transfer volumes in all cases, full-cache replay regresses.
Investigate avoiding the complete layout restore on every hit.

### Refill in the engine's native cache layout
Each variant checked every routed projection against forced misses.
Merging changed pairs via temporary storage regresses 10.5-12.6% at
206 slots. Direct scatter of 8 channels at a time breaks even to 2.7%
faster there. Four-channel transfers (w2half, 16-bit words) cut median
time 12.73% / 17.79% at 84 slots and 0.75% / 4.11% at 206 for layers
65 / 67 respectively. Bytes fell 25.37 / 32.42 and 20.68 / 29.82%.
The 0.75% difference is too small to rely on. Same schedule across
arms. All variants use a validity bitmap, never a partial slot as full.

### Paired consecutive positions sharing slots
w2duo: two positions, 20 routes, repeated experts share a slot.
One prime per absent expert and atomic first-writer per missing word.
Both readers wait for kernel completion. 840 positions per panel and
layer, never pair across a prompt boundary. Repeated routes within
pairs range from 1638 to 1862 per 8400 visits. Dense and partial
results matched all independent uncached projections (33600 visits).
Median reductions in time over matched dense, layer 65 / 67:
84 slots: plus 17.23 / 22.07%, wide 15.30 / 21.83%.
206 slots: plus 7.98 / 9.32%, wide 0.20 / 8.12%.
Both panels are calibration data. Paired replay is not speculative
decoding, excludes GPU placement, shared computation and cache contention
between layers. Prioritize constrained cache, where results repeat.

### Repeated paired positions with unmodified engine projections
w2sum extracts k_exp1 and k_exp2 directly from engine/m5.cu, including
the ten weighted contributions in engine order and real traced weights.
Replayed the same 3360 layer positions (two panels x two layers x 840).
Bitwise equality to uncached dense on every weighted 768-vector at
both capacities, including slot reuse within a pair. Median us per
position dense -> four-channel scatter, 84 / 206 slots:
plus 65 170.40 -> 142.87 / 86.69 -> 81.39
plus 67 146.76 -> 114.72 / 75.74 -> 67.87
wide 65 158.00 -> 132.13 / 80.15 -> 77.27
wide 67 148.59 -> 117.40 / 75.81 -> 69.43
Range 16.16-21.83% less time at 84 slots, 3.60-10.39% at 206.
This is isolated per-layer replay. The global LRU, real generated
tokens, other layers and side-stream overlap remain untested.

### W2 generated CLI, validation protocol
Standalone fixed-window document pilot. Select by original tensor
prefix layers.64 and layers.66, verify MoE indices 26 and 27. Extra
mapped host memory 1.5 GiB for transposed W2 codes across these two
layers only, populated by CUDA. The same binary allocates both arms.
The first attempt installed the selector after graph capture. The
counter guard rejected all-zero activity, no timings retained. Capture
before warmup with dense fallback during calibration and prompt, then
enable only during two-position decode. Count one kernel per layer
per draft. Any other consumer of those layers during partial residency
traps before reading. Each partial miss resets its own validity bitmap.
Eviction makes its expert entry unreachable. Reloading a previously
evicted expert resets its bitmap before refill. Restore every still
resident partial from original host weights after generation, including
the last request. Charge this separately measured time to request rate.
Require matching hashes, choices, draft widths and prompt/decode misses
against fixed combo before accepting results. No serving changes.

First active full-cache pass: all 16 output hashes matched through
4096 generated tokens. Both layers invoked for every one of 2414
drafts. 7449 partial misses, 4384 resident repairs in 131.44 ms.
Peak 27517 MiB, decode 155.09 tok/s. No speed conclusion from one arm.

### Fixed two-layer W2 pilot in real CLI generation, full cache
BAAB, with a GPU guard interruption between pairs. 64 requests across
16 sources. All 16384 tokens, draft schedules, aggregate choices and
prompt/decode miss counts matched fixed combo. Physical partial and
repair counts reproduced exactly. Peak whole-card sample 28528 MiB.
Dense 152.37 vs partial 154.58 decode tok/s, pairs +2.24% / +0.66%.
Including prefill and 8.28 ms average repair, 61.41 vs 62.19 tok/s,
pairs +2.55% / -0.02%. TTFT moved 36 ms despite dense prefill on both
arms. Treat the effect as inconclusive. The 16 GiB start was deferred
by guard. Next, measure actual group demand in all layers on unchanged
weights before choosing where to apply the optimization.

### Demand during real generation in all 28 trunk layers
Full-cache dense probe matches all 16 output hashes plus visits and
misses from prior CUDA fork profiles for every layer. For 26/27, also
reproduces physical partial load and repair counts per request. The
bitmap records newly requested 1536-byte W2 groups, including overlap
of the two positions and revisits. Restoring whole W2 payloads would
increase net bytes at 27 of 28 layers, including +11.8% and +6.3%
for 26/27. The earlier exposed estimates for those two layers sum
to only 138.6 ms per panel, comparable to the 131 ms repair bill.
Do not infer a 1.45% decode gain from these two layers alone.
Prior exposure times measured byte reduction during decode ranks
layers 2 and 4 highest. With missing-group-only repairs, estimated
net payload drops 6.63% / 7.17% there. This is a byte model and
selection heuristic. The timing trial is exploratory on the same
panel. No timing data taken from instrumented mask kernels.

### Profile-targeted repair trial
First full arm on experts at layers.9 and layers.14 (MoE indices 2,4).
Matched 4096 generated tokens and cache schedule. All per-request
partial loads, repairs and remaining group counts matched dense profile.
15505 partial loads. 9361 resident repairs took 77.36 ms together.
BAAB comparisons pending. This tests a combined change of layers
and repair algorithm, not an isolated comparison of repair kernels.

### Full target quartet
Four runs complete, matched all 64 requests across two modes and
both repetitions. Peak 27967 MiB. Dense 151.72 vs selective 152.26
tok/s decode (-0.04% / +0.75%). Including prompt and 4.80 ms mean
repair: 61.27 vs 61.16 (-0.76% / +0.42%). Reject a default change.
A byte saving on a layer does not establish a generation speedup.
The 16 GiB run requires its own measured W2 demand profile first.

### CUDA critical path by miss count, layers 2 and 4
Dense vs partial profiling, 16 requests each, matched token hashes,
draft schedules, decisions and exact per-request/layer miss totals.
Timestamps inserted in both arms. Joint interval is shared branch
duration plus time routed branch finished later. It excludes time
before the shared branch starts, and cannot predict total runtime.
Layer 2 / 4 delta per visit with no misses: +1.25 / +0.57 us.
One or two misses: +14.80 / +16.87 us. At least three misses:
-37.80 / -35.60 us. 4828 total visits. Initial fetch savings
465 ms partly spent in a 411 ms longer patch stage. Joint savings
57 ms across both layers are smaller than the 77 ms repair cost
in the first uninstrumented trial. Try dense fills below three
misses. Keep refilling prior partial hits even in dense rounds.

### Three-miss threshold on layers 2 and 4
Full BAAB complete. Each sparse count exactly matched the CUDA profile
for rounds with three or more misses. Group repairs stayed within the
prior dense demand envelope. All 64 requests matched original token
hashes, draft decisions and aggregate counts. Dense -> gated decode
151.58 -> 152.68 (+0.29 / +1.16%). Including prompt and 3.44 ms
mean repair 60.99 -> 61.30 (-0.11 / +1.10%). Peak 27331 MiB.
No reliable end-to-end gain. Stop tuning this threshold. Prefill
averaged 2.5 seconds compared with ~1.68 seconds generating the other
255 tokens. Investigate overlapping wider prefill on the original
dense path next. 16 GiB comparison awaits its own demand profile.

### Wide text prefill overlap, instrumented pair
Standalone CLI only. Reuse the existing wide visual fork for text
when not capturing a graph, width >=64, within attention bucket and
not verifying drafts. Fixed combo schedule. Both runs matched 16
reference hashes, draft counts, choice and miss counters. 868 matched
MoE blocks per run over 12463 wide prompt tokens, 244389 fetches.
GPU stamps on both streams. Total block intervals 32672.61 ms serial
vs 29130.47 ms overlapped (-10.84%). Fetch stage itself 15601.91 ->
15917.64 ms. This only describes the instrumented MoE blocks. Wait
for the separate uninstrumented ABBA before judging request time.

### Uninstrumented wide text prefill ABBA, full cache
64 measured requests across 16 pinned English/Swedish documents. All
outputs, choice counts, MTP decisions, prefill and decode misses matched.
Mean TTFT 2496.41 -> 2255.19 ms (-9.66%). Paired reductions 9.60%
and 9.72%, faster on all 32 comparisons. Aggregate prompt tokens
per TTFT 314.45 -> 348.09. Decode 152.44 -> 152.64 tok/s, request
61.40 -> 65.21 tok/s. Peak 27300 MiB. TTFT gains by length:
357..512 8.81%, 513..1024 9.81%, 1025..1258 9.69%.
Generated CLI, fixed one-draft MTP, 256-token limit. No claim for
HTTP, complete answer quality, real 16 GiB hardware, or long contexts.
Guard deferred the 16 GiB series. Validate independently before opt-in.

### Scored prefill validation
11/11 complete EOS answers passed in each mode, matching the prior
fixed unmodified functional output hashes. Seven tasks exercised the
wide path (tool, Swedish, English, Swedish transfer, German, Spanish,
Japanese). Four shorter prompts stayed on the standard path including
code, French, Chinese and Arabic. The scoring gate alone does not
validate longer code. The independent 16-source code panel follows.

### Wide text overlap, second panel (full budget)

BAAB on 16 source tasks, 256 output tokens each. All output hashes
and cache schedules match across the four runs. Peak 27156 MiB.
TTFT 2077.05 -> 1957.56 ms (-5.75%, -9.79/-1.76 by pair, 27/32 wins).
Prompt tokens per second including TTFT 323.03 -> 342.74. Decode
152.03 -> 145.27, overall output tokens per second including prompt
68.19 -> 68.95. The final six tasks in run 5 had elevated decode times.
No samples excluded. No telemetry to attribute the slowdown. Repeat
in reverse order with clocks, utilization and power before interpreting
throughput. No default change.

### Standalone experimental --prefill-side

Opt-in only on top of --exact-tail and --side-pick. Confirmed wide
fork counts and identical ordered expert choices (991550 per arm),
miss counts and generated token hashes on ferry511, sv513, tools767
and sv1280. Both arms also match the prior exact-tail routing and
outputs. Sampled peak 27339 MiB. This checks standalone CLI parity.
Timing panels used the separate instrumented cache variant. No HTTP
speed claim. New compact and reverse-order runners record telemetry
via the existing memory monitor.

### Fixed16 compact cache, wide prefill BAAB

On the 5090 with 1885 expert slots (6.4 GB setting), peak whole-board
usage was 14265 MiB. All 11 scored answers correct to EOS in both
modes. All 64 capped source tasks match in output and cache schedule
across modes. TTFT 2221.29 -> 2016.97 ms (-9.20%, pairs -8.50/-9.89,
32/32 faster), effective prompt rate 302.05 -> 332.65 tokens/s.
Decode 90.80 -> 90.69 tokens/s. Including prompt, 50.90 -> 53.02
(+4.17%). The final six tasks had 89.33-90.11 decode tokens/s across
all four passes. No corresponding late drop on this budget. Median
SM and memory clocks changed on pass 5 (2947/13801 vs 2595/14001 MHz
on pass 4). Both pairs improved despite different clock conditions.
Clock windows approximate, inferred from last resident sample. This
is a constrained 5090 test, not a 5080 measurement or HTTP result.

### Reversed order on second full-budget panel

ABBA repeat, same executable. TTFT 2071.15 -> 1867.30 ms (-9.84%,
pairs -9.52/-10.16, 32/32 faster), effective prompt rate 323.94 ->
359.31 tokens/s. Decode 152.39 -> 151.92 tokens/s. Including prompt,
68.37 -> 72.20 (+5.60%). Peak 27134 MiB. All 11 scored answers match
through EOS in both modes. The last six requests run at 148.69-149.57
decode tokens/s across all four passes. Median SM and memory clocks
2595/14001 MHz across both approximate windows in every pass. The
slowdown to 120.56 on the previous final six did not repeat. Its
cause remains unknown.

Pool BAAB and ABBA including the slowdown, 64 matched comparisons on
the same 16 tasks, with matching token hashes and cache misses.
Mean TTFT 2074.10 -> 1912.43 ms (-7.79%, 59/64 faster), decode 152.21
-> 148.52 tokens/s (-2.43%), total throughput 68.28 -> 70.54 (+3.31%).
No samples discarded. Keep the optimization optional pending direct
standalone measurement. These are process-resident CLI timings.

### Standalone fresh-process CLI, full budget

Audited executable, exact tail versus exact tail plus --prefill-side.
New process each request, no route recording or additional retention.
Two mirrored pairs per prompt, 96 output cap. Cold here means process
startup, not an empty Windows file cache. All 16 outputs and expert
counts match the prior route audit. GPU placement and 29 of 29 sampled
expert reads confirmed per launch. Peak 27136 MiB.

Prefill alone 2.3922 -> 2.0894 s, 8/8 faster, median paired -10.16%.
Mean -12.66% includes one -21.18% pair. Including load, first token
27.811 -> 25.373 s, 5/8 faster, median paired -0.47%. Both 1280-token
controls had long startup delays (37.502 and 36.567 s total), and
account for over 20 s of the total difference across all pairs. Decode
134.37 -> 137.46 tokens/s (5/8). Retain every sample. These data do
not establish faster process startup or decode. Expert fill (49.6 GB
to pinned RAM, excluding allocation) alone took 16.4 s median and
64.87% of pooled time until first token. Capture-ahead 645.5 ms median.
See report_m5_cuda_coldphase.py for log validation and phase extraction.

### Standalone fresh-process CLI, constrained budget

Same 16 starts, 1885 slots, sampled whole-board peak 14177 MiB.
All token hashes and expert choices match the route audit, misses
matched between arms, GPU placement and 29 sampled reads verified.
Prefill 2.2954 -> 2.0639 s, faster 8/8, median paired -10.26%.
Decode 86.25 -> 86.20 tokens/s. First token including startup 25.496
-> 24.011 s. Median paired -0.98%, 7/8 faster. Keep the 16.159 s
startup with 8.2 s expert fill. The pooled mean difference is sensitive
to this single observation. Expert fill median 16.1 s, 63.80% of
pooled TTFT. This confirms startup cost on both memory budgets.

### W1 execution during W2 refill, diagnostic GPU CLI

Only on two-position MTP batches, transfer the first half of each
missing expert (codes and scales), then release a third stream for
the remaining bytes while the unchanged first projection runs.
Join before k_exp2. Keep the same cache and wide prefill in both
arms. Same binary through EOS, all 11 answers correct in each arm,
matching reference token hashes, miss and speculation counters.
The launch-site counter rose from 0 to 84 in the enabled arm.
This counts host submissions including graph capture, not graph
replays. No timing conclusion until the mirrored panel completes.

### W1/W2 overlap on the full expert cache

Matched ABBA (5974 slots) over 16 source tasks at 256 tokens each.
Decode 154.204 -> 161.151 tokens/s (+4.51%). Both pairs positive
(+4.56%, +4.45%), faster on all 32 comparisons. Overall output rate
including prompt 73.328 -> 74.880 (+2.12%). TTFT 1.838 -> 1.836 s.
Peak 27184 MiB. All outputs, placement counters and MTP windows
matched the reference. Under >90% GPU utilization at >95% peak
allocation, median SM/memory MHz by pass were 2572/14001, 2572/14001,
2632/13801 and 2572/14001. No timing samples excluded. Test constrained
memory, independent prompts and ordered routing before adoption.

### W1/W2 overlap with fixed16 compact cache

With 1885 slots under a 16 GiB limit, capped output decode 92.251
-> 95.834 tokens/s (+3.88%, +3.87/+3.90 by pair). All 32 matched
comparisons faster. Including prompt 53.989 -> 55.182 (+2.21%).
TTFT 1.978 s both arms. Peak whole board 14263 MiB. All 11 scored
answers correct to EOS in both modes. All token hashes, miss and
speculation counts match prior compact references. Median SM/memory
2572/14001 MHz across all four runs (>90% utilization and >95% peak
allocation), median GPU temperature 60 C. No timing exclusions. This
is a 5090 with constrained cache, not a 5080 or a service benchmark.

### File-order diagnostic, GPU verification

The 14,848 routed expert records here are each four adjacent tensors
on one shard. The release sorts IDs lexically, so visiting numeric IDs
in order jumps through the file. Compare the original four copies per
expert, one copy per contiguous expert, and the same coalesced copy in
(shard, offset) order. Preserve the numeric destination. Reject layouts
with unexpected offsets or sizes in the experimental paths.

Before timing, in separate launches, reconstruct a one-expert device
reference from the four individual mapped spans and compare every
uint4 with the mapped pinned destination on CUDA. Both new loaders
matched all 49,627,004,928 bytes each plus reference GPU output, choice
counts and cache misses for ferry511. Peak 27161 MiB. This checks the
existing MXFP4 representation without any weight repacking. No startup
claim from these validation runs.

### Physical read order on the original release, full cache

18 fresh GPU processes in one binary. Three prompts (511/767/1280),
rotating stock / single / sorted order, mirrored for six matched
triples. No verification rereads during the timed trials. Peak 27225
MiB. All generated token hashes, expert choices and misses match.

Median expert fill 15.076 s stock, 15.598 s single, 8.002 s sorted.
One copy per expert alone won 3/6 and was 4.04% slower by median
paired change. Sorting the coalesced reads by shard and offset won
6/6 vs stock (-43.50% median paired), including a 15.637 s sorted
run. First token from process start 24.095 -> 17.364 s median
(-27.02% median paired, 6/6 wins). Prefill and decode times changed
by -0.13% and +0.15% median paired. This is a startup improvement on
this Windows system with its current file cache, not a decode gain
or a test with an explicitly purged OS cache. Repeat with process
page fault and read counters before selecting the loader.

### Standalone split transfer routing validation

On the isolated CLI build with --prefill-side --spec-fixed 1
--copy-min 0, compare --split-refill disabled/enabled. Ordered GPU
routing traces match for all 991550 choices per arm, plus prompt
chunks, token hashes and misses for 511/513/767/1280 tokens. Both
arms match the earlier standalone wide prefill audit. Peak 27273 MiB.
The engine source is still staged in the lab pending replication.

### Reversed split refill replication on separate documents

BAAB on 16 English/Swedish repository prompts (357 to 1258 tokens).
No shared source paths or prompt hashes with the preceding source
panel. All 64 capped outputs and cache counters match their reference.
Peak 27245 MiB. Full cache decode 155.365 -> 162.195 tokens/s
(+4.40%, paired +4.46/+4.33, 32/32 faster). Overall 66.710 -> 67.974
(+1.89%), TTFT 2.196 -> 2.194 s. Across both full-budget panels, the
two-position split refill won all 64 decode comparisons. This is a
resident CLI benchmark with fixed MTP and the diagnostic retention policy.

### Reversed split refill replication under 16 GiB

Independent BAAB decode 91.111 -> 94.705 (+3.94%, +4.00/+3.89
by pair), all 32 faster. Including prompt 49.762 -> 50.793 (+2.07%),
TTFT 2.346 -> 2.347 s. Peak 14211 MiB. All 64 capped outputs and
cache counts matched. Pooling both disjoint panels by summed tokens
and time per budget, full decode 154.78 -> 161.67 (+4.45%), compact
91.68 -> 95.27 (+3.91%). Overall 69.86 -> 71.26 and 51.79 -> 52.90.
The 128 matched comparisons cover 32 distinct prompts repeated twice
at each of two cache budgets on one RTX 5090. All 128 improved decode.
No claim for unbounded generation, adaptive drafting or live services.

### Buffered file reads into pinned memory, correctness gate

The second loader trial adds explicit offset reads from the original
validated file using ReOpenFile and one OVERLAPPED operation per load
worker at a time. Both sorted mapped and explicit reads passed CUDA
comparison for 49,627,004,928 bytes each, with matched inference on
ferry511. Peak 27159 MiB. The process read counters cover explicit
ReadFile operations. They do not measure physical disk bytes or the
disk activity from memory mapping. Page fault counts include soft faults.

### Repeated Windows I/O crossover with explicit offset reads

18 timed processes after the two byte audits. All outputs, choices and
miss counts match. Peak 27225 MiB. Stock / sorted mapping / sorted
ReadFile median expert fill 14.240 / 11.681 / 8.705 s. Process-start
TTFT medians 23.601 / 20.767 / 16.641 s. Relative to stock, sorted
mapping won 4/6 (-13.65% median paired TTFT), explicit reads 6/6
(-24.59%). The direct comparison between new loaders splits 3/6.
The mapped variant clustered near 8 or 15.5 s depending on order.
Explicit reads ranged from 4.288 to 9.380 s. This crossover does
not isolate filesystem cache state. No forced eviction. Report both
series and do not assume the initial 27% mapped gain generalizes.

Median process faults 12198872 / 12140619 / 76. Only the explicit
path charged 14848 read operations and 49627004928 read bytes to the
process. These counters do not measure physical disk bytes. Explicit
reads were slightly slower on decode in all six pairs (+0.29% median
paired duration, times rounded to ms). Test each candidate under the
smaller cache before settling on a loader. The staged combined
executable uses the simpler sorted mapping.

### Combined standalone CUDA candidate, ordered routing

Build with py -3.13 -B bench/build_m5_stream_combined.py and
bench/build_m5_stream_combined.cmd from a CUDA developer shell.
Regeneration from the checkout reproduced the compiled source exactly.
Control --exact-tail with fixed one-draft MTP and --side-pick.
Experimental arm adds --file-order --prefill-side --split-refill.
Ordered routing, chunks, output hashes and cache misses matched for
511, 513, 767 and 1280 input tokens. Both arms had 991550 choices
matching the earlier exact-tail audit. Peak 27273 MiB. No HTTP traffic.
Source SHA256 79e70dd8c9b8616ed27cbfebd0f96f1ef3b83049955a6645d2af9c7970b7551a.

### Combined CLI fresh process, full cache

16 launches, rotating ABBA and BAAB for 511/513/767/1280 tokens.
The same executable in both arms. CLI flags as in the combined audit.
No route recording during timings. Peak 27225 MiB. Matched outputs,
choices and misses. All eight paired prefill and decode comparisons
improved. Mean prompt time 2.280 -> 2.045 s (-10.31%). Aggregate
decode after first token 139.55 -> 144.29 tokens/s (+3.40%). Mean
expert fill 14.950 -> 9.888 s. Mean process start to first token
23.809 -> 18.528 s (-22.18%, 6/8). Mean elapsed to last generated
token 24.490 -> 19.186 s (-21.66%, 6/8). Retain the two slower
startups. OS file cache not flushed, generation capped at 96, no
additional resident retention policy. These numbers include initial
GPU cache misses, unlike the repeated resident panel.

### Combined CLI fresh process, 16 GiB budget on RTX 5090

Same 16 launches, same controls, 1885 slots. Peak 14235 MiB across
the card. Matched outputs and miss counts. The ordered route audit
above is separate from these timings. Prompt 2.284 -> 2.051 s
(-10.19%, 8/8), decode 86.65 -> 89.78 tokens/s (+3.61%, 8/8).
Expert fill 15.238 -> 9.938 s. Process start to first token
24.280 -> 18.685 s (-23.05%, 6/8), to last token 25.377 -> 19.743 s
(-22.20%, 6/8). Two slower startups included. No claim for RTX 5080.

### Reversed loader order, compact GPU budget

Two isolated CUDA audits each matched 49,627,004,928 bytes. Eighteen
fresh launches, peak 14234 MiB, matched outputs and misses. Reverse
the relative placement of read and sorted versus the full run.
Median paired TTFT versus stock: buffered ReadFile -34.43% (6/6),
sorted mapping +5.15% (2/6). Respective median fill times 6.661 and
15.300 s versus stock 14.218 s. Median process faults 77 versus
12.14 million sorted (includes soft faults). Read beat sorted in 4/6.
The apparent effect depends on launch order and OS cache. Read was
faster than stock in all 12 comparisons across both budgets, while
sorted mapping was inconsistent. Test explicit reads with both CUDA
overlap flags before making a loader choice. No default changes.

### CLI promotion: opt-in split refill and file ordering

The standalone combined CLI matched both GPU references to EOS on
11/11 scored tasks per budget, 794 generated tokens each, including
code, tool use, Swedish and eight transfer languages. Peak whole-card
27189 / 14156 MiB. No changes to weights, defaults or server.
Promoted the audited source byte-for-byte to engine/m5.cu. Stage with
py -3.13 -B bench/build_m5_stream_combined.py before the CMD build.

For standard mapped MXFP4 with --mtp --spec --side-pick --spec-fixed 1
--copy-min 0 --batch-max 512 --exact-tail --prefill-side, add
--split-refill to overlap second projection transfers with the first
projection on two-position batches. Optional --file-order checks
contiguous spans before sorting mapped expert reads. It has variable
startup performance and does not enable explicit ReadFile I/O.

### Loader crossover with CUDA split refill, full cache

All arms use --exact-tail --prefill-side --split-refill. Build via
bench/build_m5_stream_ioread.py then bench/build_m5_stream_splitread.cmd.
Two CUDA byte checks each verified 49,627,004,928 bytes. All 18 timed
launches matched outputs, expert choice counts and misses. Peak 27268 MiB.
Median paired TTFT versus stock: sorted mapping -14.22% (4/6), buffered
reads -25.53% (6/6). Read versus sorted -12.18% but only 3/6 wins.
Read fill median 8.811 s (-39.58% paired vs stock). No OS cache flush.

### Loader crossover with CUDA split refill, compact cache

Reverse the two experimental methods in the mirrored schedule at 1885
slots. Both CUDA byte audits verified 49,627,004,928 bytes each. All
18 timing launches matched outputs, choice counts and misses. Peak
14234 MiB. Median paired TTFT versus stock: read -35.51% (6/6),
sorted mapping +1.23% (2/6). Read versus sorted -36.11% (4/6).
Read median fill 6.540 s (-57.75% paired vs stock). Read beat stock
in 12/12 across the two budgets with both overlap paths enabled.
Only 7/12 versus sorted, so keep both optional. Test the separate
--file-read build against the reference before considering promotion.

### Standalone buffered reader audit

Generate with bench/build_m5_stream_fileread.py and compile with
bench/build_m5_stream_fileread.cmd. The --file-read candidate implies
--file-order, reopens each mapped object for overlapped reads and
owns one event per worker. Fail on missing handles or short reads.
The CUDA audit matched all 991550 ordered choices per arm and all
output hashes, chunks and miss counts in the previous combined audit.
Peak 27367 MiB. No changes to the pilot engine yet.
Source SHA256 29ede9878084ed0024d6fa70616d05655422e73dd04907fe196b6908d8ffd513.

### Standalone buffered reader and both overlap paths, full cache

16 fresh processes, four widths, mirrored pairs, identical executable.
Baseline --exact-tail, candidate adds --file-read --prefill-side
--split-refill. Output hashes, choice counts and misses matched.
All eight pairs improved on every metric. Mean fill 14.813 -> 5.513 s,
prompt 2.281 -> 2.050 s (-10.15%), start to first token 23.669 ->
14.125 s (-40.32%), aggregate decode 139.35 -> 144.16 tokens/s
(+3.45%), start to last token 24.350 -> 14.784 s (-39.29%).
Peak 27268 MiB. Most of the gain comes from loading. OS file cache
not flushed. No inference about persistent HTTP latency or disk speed.

### Standalone buffered reader and both overlap paths, 16 GiB cap

Same mirrored 16 launches, RTX 5090 at 1885 slots, peak 14234 MiB.
All eight pairs improved on every metric, with matched output hashes,
choice counts and misses. Mean fill 14.813 -> 5.425 s, prompt
2.280 -> 2.051 s (-10.04%), start to first token 23.784 -> 14.170 s
(-40.42%), aggregate decode 86.61 -> 89.59 tokens/s (+3.44%),
start to last token 24.881 -> 15.230 s (-38.79%). The same OS cache
and 96-token cap caveats apply. This is not a native 5080 test.

### Standalone reader answers to EOS

Both budgets matched the two earlier references for all eleven tasks
each, with 794 generated tokens per budget including end markers.
All scored answers passed, covering code, tool use, Swedish and the
eight-language transfer panel. Peak 27190 / 14156 MiB. Verify with
bench/report_m5_cuda_combined.py full --file-read --eos and compact.

### Reader byte gate

The readbytes build injects only the CUDA byte comparison into the
staged reader (43 inserted lines). It compares every pinned record
against the four original mapped tensor spans. Exactly 49,627,004,928
bytes matched for each budget, peak 27202 and 14168 MiB. The output
hash and miss counts also matched the uninstrumented reader. Exclude
these diagnostic launches from timing. Extracting the shared audit
helper reproduced the previous I/O diagnostic source byte for byte.

### Reader promotion

The exact audited source is now in the pilot engine. Add --file-read
to activate buffered overlapped reads of the validated contiguous
MXFP4 records on Windows. The option implies --file-order. Omit both
for the original loader. The switches are CLI-only and disabled by
default. No change to weights, the HTTP service or cache policy.
The I/O diagnostic now reuses the same reader and scoped handles.

### Cache budget, 16 resident document requests

Fixed halfdocs binary, 65/78/78/65 slots per layer, retention enabled,
no KV reuse, 16 documents x 256 output tokens per process. All 32
paired generations matched and improved. Decode 94.59 -> 102.20 tok/s
(+8.05%), decode misses -12.10%, prompt misses -0.73%, mean TTFT
2.349 -> 2.342 s, overall 50.75 -> 52.93 tok/s (+4.30%). Peak whole
card 14254 -> 15456 MiB under 16384 MiB. This is a capped RTX 5090
resident diagnostic. The first reporting attempt imported Torch from
system Python after all four GPU runs had finished. Moved GPU imports
inside the runner and verified the unchanged records with the reporter.

### Independent cache crossover

The second 16-document panel reversed the budget order to 78/65/65/78.
The 78-slot arm first matched all 11 scored EOS responses (794 tokens).
Decode 94.52 -> 101.96 tok/s (+7.87%), 32/32 faster. Across both disjoint
panels, 64/64 faster, pooled decode 94.55 -> 102.08 (+7.96%), overall
52.51 -> 54.81 (+4.38%), TTFT -0.25%, decode misses -11.88%. Peak
15456 MiB. These resident diagnostics include retention. Follow up with
the actual standalone reader without retention.

### Standalone 78-slot cache, no diagnostic retention

Same promoted CLI and flags for both arms, only changing
--expert-places 65 --expert-cache-gb 6.4 to 78 and 7.6. All 11
answers matched to EOS (794 tokens). In 16 fresh launches, output
hashes and choice counts matched, misses fell 4.79% and decode rose
88.58 -> 95.19 tok/s (+7.46%, 8/8). Mean TTFT 18.691 -> 18.688 s
(3/8 faster), prefill -0.27%. Peak 14457 -> 15595 MiB on the capped
5090. This leaves 789 MiB at the measured peak, with only 1280 input
tokens and one request. No general 16 GiB default recommendation.

### Prompt-frequency retention, standalone diagnostic audit

Extracted the original halfdocs prompt normalization into a shared
generator. The diagnostic uses wide eviction keys in both arms. The
control gives zero credit, matching prior stock miss counts. The
candidate weights by prompt usage after all chunks with a scale of
16 below 4096 slots and 32 otherwise. All 991550 ordered choices per
arm, chunks and output hashes matched the buffered reader. Peak
27258 MiB. Full-cache misses decreased on all four prompts. Compiler
reported unused shared wbest from the replaced eviction implementation.
No engine change. Compare timings to both zero-credit and stock.

### Isolated retention, 78 slots per layer

Same wide-key placement binary both arms. With prompt credit enabled,
mean total misses 23289 -> 22958 (-1.42%), decode 95.14 -> 96.91 tok/s
(+1.86%, 8/8), prefill -0.10% (3/8). Peak 15515 MiB. Matched outputs
and choice counts, same miss schedule per arm in both repetitions.
No claim against the original eviction kernel from this comparison.

### Isolated retention, 206 slots per layer

All eight paired decodes improved with retention on the same wide-key
kernel. Median paired gain 6.58%, range 4.55% to 66.24%. One sv513
control took 1.172 s versus 0.666 s for the other control, inflating
the pooled gain to 14.50%. Retained both. Dropping each pair once
gives gains of 6.18% to 15.99%. Mean misses fell 4.03%. Peak 27204
MiB. Use the paired median and the separate stock comparison.

### Against the promoted buffered reader, full cache

Reversed arm order relative to the wide-key crossover. The diagnostic
with prompt retention won 7/8 decodes against the original eviction
kernel. Median paired +6.31%, pooled 141.87 -> 147.17 tok/s (+3.74%),
leave-one-pair-out +2.82 to +6.99%. Retain the single slower pair.
Misses -4.03%. Prefill +0.95%, prompt plus decode 2.773 -> 2.769 s
(-0.15%). Peak 27250 MiB. No meaningful net gain established at this
short 96-token cap. Test longer responses before rollout.

### Against the promoted buffered reader, 78 slots per layer

All eight decodes improved with retention. Pooled 95.14 -> 97.01 tok/s
(+1.97%), median paired +1.78%, leave-one-out +1.71 to +2.18%.
Total cache misses -1.42%, prefill +0.05%, prompt plus decode
3.083 -> 3.065 s (-0.59%, 6/8). Peak 15406 MiB. Short generations
only. Keep the candidate isolated while evaluating longer responses.

### Prompt retention answer gate

All 11 scored answers per budget matched the original reference and
equal-capacity buffered CLI through EOS (794 tokens per budget). Total
misses 77967 -> 77347 at full capacity and 131590 -> 128184 at 78
slots per layer. Peak 27160 / 15332 MiB. Keep isolated pending longer
response measurements.

### Retention versus stock at 256 generated tokens, full cache

16 fresh launches, four pinned English and Swedish documents, 256 tokens
each. All outputs and choice counts matched the frozen trajectories.
Misses -2.67% (8/8), decode 157.57 -> 158.93 tok/s (+0.86%, 6/8).
Prompt plus decode 3.984 -> 3.992 s (+0.20%, median paired -1.58%).
Peak 27227 MiB. Keep retention experimental, since average request
time did not improve at full capacity.

### Retention versus stock at 256 generated tokens, compact cache

16 launches, same four pinned document prompts, 78 slots/layer. Matched
outputs and choices. Decode 100.42 -> 101.26 tok/s (+0.83%, 7/8),
prompt plus decode 4.880 -> 4.853 s (-0.54%, 6/8), total misses
-1.05%. Peak 15377 MiB. Retention stays isolated. Prioritize the
single-step prefill path after the sparse attention threshold.

### Sparse attention prefill pilot, full cache

After position 2048 batch_width_at falls through to individual steps.
In a separate binary compare that schedule to four positions at once
using the existing GPU sparse mask and window capacity. No changes to
the initial four 512-token chunks. No prefill-side or split-refill.
English code (2112 tokens) and Swedish documentation request (2305
tokens, one scalar tail) use pinned revision f7bc9d6. The 64-token
outputs matched. CUDA stable grouping by layer preserved all ordered
expert IDs within each layer, including draft visits: 611880 and
665920 choices per arm. Peak 27349 MiB. No speed inference from
route-recording runs. Keep confirm sealed.

### Four-row sparse prefill, no route recording

ABBA and BAAB per input, same binary, 16 launches. All outputs,
choice counts and per-arm misses matched traced runs. At 2112 tokens
mean prompt time 7.103 -> 6.845 s (median paired -3.61%, 4/4).
At 2305 tokens 8.954 -> 7.703 s (median paired -12.43%, 4/4).
Corresponding aggregate rates 297.34 -> 308.56 and 257.44 -> 299.23
tokens/s. Full process startup was noisy (first token only 2/4 faster
for each length). Misses rose 0.07% and 0.10%. Peak 27308 MiB.

### Sparse attention scratch separated from verifier capacity

The isolated sparsewide build provisions 32 attention rows only,
leaving verifier and state snapshots unchanged. At 2112 input tokens
all five widths (scalar, 4, 8, 16, 32) matched the scalar baseline's
611880 ordered choices and 64-token output. The 2305 control launch
was interrupted by nvidia-smi exit 0xC000012D. The guarded launcher
stopped the child and saved no timing or audit for the failed arm.
Do not infer a complete full-budget result. Added Windows commit
checks before and during sparse CLI launches, in addition to the
physical RAM and GPU guards. Require 90 GiB commit headroom for full
or 72 GiB for compact and stop below 6 GiB while running. Evaluate
the smaller budget separately at 1885 slots with fresh controls.

### Compact sparse width audit

With 1885 slots on RTX 5090, all ten fresh CLI runs (scalar, 4, 8,
16 and 32 at both lengths) matched the frozen reference outputs and
ordered GPU expert choices, 611880 per run at 2112 input tokens and
665920 at 2305. Peak sampled total GPU memory was 14337 MiB under
the 16384 MiB cap. This tests scheduling on unchanged weights. It
does not qualify a new quantization or establish a timing winner.

### Compact width selection at 2305 tokens

Four balanced orders, untraced fresh launches at 1885 slots. Aggregate
prompt tokens/s for widths 4/8/16/32 were 271.26/271.82/247.92/266.27.
Width 8 saved only 0.27% paired median time versus 4 (3/4 wins).
Widths 16 and 32 lost every pair (+9.33% and +1.62% time); misses
were 69688/71695/80291/71910. Peak 14260 MiB. Keep 4 and 8 for
independent longer inputs versus scalar. No clear winner yet.

### Dense overlap plus sparse prefill diagnostic build

The separate sparsefork executable keeps the original attention scratch
and limits sparse batches to four. It allows overlap on the four initial
512-row batches and split refill in decode together, restricted to the
diagnostic text path above 2048 through 2560 tokens. CUDA compilation
passed on sm_120a (SHA256 a7631888b461662949212dfd2a83e5a662414fd4951c3729cb227892fe6b0267).
No runtime claim. Check 112 wide forks and at least 28 split sites with
overlap enabled, neither counter without it, and all ordered choices
versus the frozen compact scalar trace before timing.

### Sparse cache traffic on CUDA

Replay of 13 route traces exactly reproduced total cache misses for all
13 compact CLI launches and all five available 2112 full-budget launches.
The four 512-row blocks account for 112 layer visits. Separate the rest
of prompt processing from decode. On the 2305 README excerpt with 1885
slots the sparse portion required 24293 fetches at width 4 and 34916 at
16 (+43.7%). The same traces replayed at 2262 slots give 21279 and
20355 respectively. The crossover is at 2204 slots (76 per layer).
At 2499 tokens width 8 still needed more fetches than 4 at every tested
capacity from 1885 to 2262. The README result cannot choose a universal
width. Larger simulated capacities are traffic estimates only. No live
16 GiB fit or timing inference. Keep the 1885-slot timing series intact.

### Longer compact controls

Both new fixtures matched the scalar CLI at widths 4 and 8: the
2499-token Python excerpt had 720810 ordered choices per run, the
2560-token Swedish question on MCP source had 737320. Generated token
hashes also matched for each input. Peak 14917 MiB across six audits.
This checks routing and scheduling, not execution of an MCP request.
During desktop memory fluctuations, compact probes may now wait for
up to a minute before launching, keeping the 2200 MiB idle threshold
and all in-run limits. No timed comparison inferred from these traces.

### Reconstructing alternative sparse widths on CUDA

Regrouped only prompt rows beyond 2048 from each scalar trace. Kept all
decode visits and the first four batches unchanged. Coalesced request IDs,
visit sizes and total misses matched all 16 available CLI controls. At
1885 slots, width 10 reduced sparse fetches versus width 4 on all four
excerpts (6091 to 6084, 24293 to 23640, 38650 to 36590, 45047 to 43784).
Width 12 reduced fetches to 40321 on MCP source but increased them to
39012 on Python. These are replay estimates conditioned on unchanged
routes. Width 10 needs actual GPU parity and timing tests because the
generic projection path and partial groups can outweigh fewer fetches.

### Balanced longer prompt timings under the compact ceiling

All 36 fresh launches passed, six permutations per prompt, RTX 5090
with 1885 slots. Aggregate prefill tokens/s (scalar / 4 / 8):
2499 English code 217.58 / 257.29 / 254.42, 2560 Swedish MCP source
207.22 / 249.21 / 247.60. Both widths won all 12 prefill pairs each
against scalar. Paired median time at width 4 fell 15.41% and 17.20%.
Process start to first token fell 6.43% and 8.25% (5/6 wins on each).
No consistent decode gain. Peak sampled total was 14866 MiB.
Width 8 beat 4 in five English pairs but lost one by 14.98%, retained
in full. Swedish paired median difference was 0.02%. Use width 4 as
the simpler stock-scratch candidate for overlap testing. No HTTP claim.

The first standalone report imported torch via the CLI runner and failed
under system Python after the GPU runs. Rechecked in the training venv
and deferred runner imports so the same report passes under Python 3.13.

### Combining wide overlap, split refill and four-row sparse prefill

All eight compact traces matched frozen scalar outputs and ordered GPU
choices on 2112 and 2305 tokens. Overlap arms required 112 wide forks
plus split refill counters. In 16 balanced untraced launches on the
2305-token Swedish README prompt, aggregate prefill throughput was
245.02 scalar, 275.82 width 4, 263.32 overlap with scalar, and 298.73
width 4 with overlap. Combined versus scalar: paired median prefill
time -17.92%, process-start to first token -7.49%, decode time -2.94%.
Versus width 4 alone: -7.66%, -3.02%, -3.14%, respectively. All four
pairs improved for each comparison. Peak 14624 MiB. The guard stopped
before the last measurement was saved; resumed with controls rechecked.
One timed prompt on a 5090 under a compact ceiling. No server claim,
no change in defaults, and no separate attribution of decode gains
to the two overlap flags.

### Intermediate widths on real compact CUDA runs

All six traced CLI launches reproduced the predicted fetch counts exactly,
with matching output and ordered routes. In 36 untraced balanced launches
at widths 4/10/12, aggregate prefill rates on 2499 tokens were
259.02/256.95/253.24 tokens/s and on 2560 tokens 257.49/252.56/258.49.
Although 10 required fewer fetches than 4 on both prompts, it lost all
12 pairs. Width 12 lost 6/6 on Python (+2.29% paired median time) and
won 6/6 on MCP source (-0.33%). Peak 14557 MiB in timed launches.
Keep width 4. Replay predicts traffic, not overall execution time.

### CLI opt-in for fresh M5 text prompts

The actual engine now accepts --sparse-prefill for 2052 through 2560
tokens. For the compact experiment, append the following options to the
packed-model CLI with --release and --ids already supplied:

    --greedy 64 --stop-end --mtp --spec --side-pick --spec-fixed 1 --copy-min 0
    --expert-places 65 --expert-cache-gb 6.4 --batch-max 512 --file-read
    --exact-tail --prefill-side --split-refill --sparse-prefill

The control omits the final line. This tests the combination of wide
overlap, split refill and four-row sparse prefill. The first 2048 tokens
use four 512-row batches. Zero to three trailing tokens step individually.
No flag is enabled by default. Server reads, restored prefixes, images,
model files and verifier scratch remain unchanged.

Seven invalid CLI combinations were rejected before model loading. Twelve
traced CLI launches paired at 2052, 2054, 2112, 2305, 2499 and 2560 tokens
matched 64 generated tokens per prompt and all 3927790 ordered expert
choices per arm, including MTP. Four pairs also matched prior frozen trace
digests and misses. Sampled whole-card peak 14534 MiB on RTX 5090.
These are parity checks on six excerpts, not a general quality guarantee.

### Timed engine CLI with sparse prefill and overlap enabled together

Sixteen untraced compact launches using the audited binary and mirrored
ABBA/BAAB orders. On 2499 and 2560 tokens, aggregate prompt tokens/s
rose 219.03 to 277.72 and 213.11 to 275.45. Paired median prefill times
fell 21.02% and 22.66%. Mean process-start to first token fell 26.960
to 24.573 s and 27.734 to 24.923 s (includes loading). Time for the
remaining 63 tokens fell 3.11% and 3.18% by paired median. All eight
pairs improved on all three measures. Peak 14551 MiB. Short decode
samples warrant a longer test before extrapolating. No live server test.

### 256-token decode replication

Four GPU audits matched the earlier first 64 tokens and each pair
matched all 256 emitted tokens plus 786930 and 807430 ordered choices.
Neither prompt reached EOS. The first parser rejected a complete final
verification window when emission stopped after its first token. Record
both counts, allowing at most one extra verified word with fixed draft 1.
Only 255 emitted tokens after the first count toward decode throughput.

Sixteen fresh compact CLI runs. At 2499 tokens, decode rose 85.96 to
88.67 tokens/s and mean process-start to last token fell 29.985 to
27.610 s. At 2560, 85.04 to 87.78 and 30.613 to 27.888 s. Paired
median decode time fell 3.05% and 3.19%, 8/8 wins. Timed peak 14561
MiB. The verification batch accounted for 87.02% and 86.74% of optimized
round time. Profile the two projection refills and exposed waits separately.

### Verifier timing with split refill, 256-token runs

Separate instrumented CUDA build. Two repetitions each matched the
unmodified CLI outputs, rounds, choices and fetch counts. The GPU clock
samples covered 4284 and 4452 two-row expert visits per run, with 26070
and 25477 misses. Per round, first projection refill took 5.21 to 5.53 ms,
and after its product the remaining wait for W2 took 3.68 to 3.98 ms.
Routed work finished 5.21 to 5.66 ms after the main branch summed over
joins per round. Intervals overlap and include instrumentation and stream
synchronization. They cannot be added as independent speedups.
Next test whether extra cache actually reduces exposed transfer time
with the longer sparse prompts, at unchanged tokens and routes.

### Sparse 256-token decode with more cache inside the compact budget

The 78-place traced runs matched the 65-place route bytes and emitted
tokens. For 2499 and 2560 tokens, 16 mirrored fresh CLI launches with
the same optimized path at both capacities yielded decode 88.59 to
95.53 and 87.70 to 93.59 tokens/s. Prefill rose 278.43 to 290.63 and
275.62 to 288.24 tokens/s. Paired median start to last token fell 2.82%
and 2.36%. All eight pairs improved on all measured time metrics.
Peak sampled usage 15717 MiB timed, 15811 MiB traced. Only 573 MiB
remaining at the highest sample on this capped RTX 5090. Do not select
78 unconditionally or extrapolate to concurrent requests or other GPUs.

### Verifier replication with increased cache

Two profiles per input at 78 places versus prior matched controls at
65 places. Verifier misses fell 26070 to 22260 and 25477 to 22267.
Mean exposed W2 waits per round fell 3.979 to 3.230 ms and 3.682 to
3.083 ms. The summed late portion of routed work fell 5.656 to 4.507
and 5.215 to 4.295 ms. Instrumentation overhead included, separate
from the 16 uninstrumented launches.

### Prompt coverage versus frequency, CUDA replay only

On the frozen 256-token sparse CLI traces, all four stock replays
matched actual total misses and the separately instrumented verifier
misses. Ranking experts by distinct 32-token prompt blocks, breaking
ties by frequency, gave 26653 vs 27053 and 26086 vs 26441 decode fetches
at 1885 slots with credit 112. At 2262, 22983 vs 23144 and 22860 vs
23134. These reductions are only 0.70 to 1.48 percent before setup.
Credit 224 and suffix-only ranking did not consistently improve the
result. Do not promote this policy or infer a speedup from fetch counts.

### Repeated choices within a verifier pair

CUDA replay gave temporary retention credit when both rows in the most
recent verifier visit chose the same expert. The 2499 and 2560 traces
had 12857 and 14088 such choices. Stock and whole-prompt controls matched
for total and draft misses at both capacities. At 2262 slots all four
positive pair-only credits increased misses on Python, while the best
saved 107 of 23134 on MCP source. Combined with prompt credit 112 the
best incremental savings were 20 and 70 fetches. Reject promotion.

### Split refill launch grid at 78 places per layer

Both 64-block audits matched the 128-block route bytes and token hashes.
Sixteen mirrored launches, 256 tokens each. Decode rose 92.86 to 97.23
and 89.80 to 92.27 tokens/s on 2499 and 2560 inputs. Paired median
decode time fell 4.12% and 2.61% with 8/8 wins. Same miss counts.
Start to last token fell 1.51% and 0.69% with 7/8 wins. Peak 15871 MiB.
Desktop memory intermittently interrupted this series between launches,
and baseline performance varied. Keep all samples. Replicate with
reversed order and independent inputs before any default change.

### Fixed three-draft verification after sparse prefill

Isolated CLI at 65 places with split refill extended to four-row
verification. Fixed one reproduced the original traces. Both depths
produced identical 256-token outputs and prompt routes on 2499 and
2560 tokens. Three drafts reduced rounds from 153 to 115 and 159 to
123, but increased total cache misses by 9755 and 8854. In 16 mirrored
fresh launches decode fell from 87.58 to 71.62 and 87.65 to 71.56
tokens/s. Paired median verification batch time rose 56.67% and 50.28%.
Three drafts lost all eight decode and start-to-last pairs. Reject
for these workloads. The production flag remains fixed at one draft.

### Full-budget wider mask audit, 26 Dec 2026

The 5974-slot CUDA audit passed for both prompts at widths 0, 4, 8,
16 and 32. Each width reproduced the scalar output (64 tokens) and
the ordered expert selections (611880 for 2112 input tokens, 665920
for 2305). The 2305 runs peaked at 27753 MiB on the RTX 5090.
These are traced correctness runs. Do not rank speed from them.

### Full-budget actual sparse CLI, 26 Dec 2026

RTX 5090, 5974 slots, fixed one draft, 256 generated tokens. Four
traced controls matched frozen compact token hashes and route digests.
CUDA also verified 786930 and 807430 ordered selections across arms.
16 untraced launches (ABBA BAAB per input), baseline vs opt-in path:

| Input | Prefill tok/s | Decode tok/s | Cold first token s | Start to last s |
| --- | --- | --- | --- | --- |
| 2499 | 257.18 to 349.29 | 136.36 to 140.44 | 20.466 to 16.805 | 22.336 to 18.621 |
| 2560 | 254.90 to 353.85 | 127.95 to 131.65 | 21.007 to 17.239 | 23.000 to 19.176 |

Both stages won 8/8 pairs. Cold times include launch variability. Misses
rose 0.15-0.17%, so do not attribute gains to fewer cache misses.
Peak sampled usage 27883 MiB untraced, 28004 MiB traced. CLI only,
no server or 16 GiB performance claim. Defaults unchanged.

### Full-budget split refill grid, 26 Dec 2026

Same two inputs and 5974 slots, sparse enabled throughout. CUDA traces
matched the 128-block controls including routes, misses and output hashes.
Across 16 fresh runs (ABBA BAAB per input), 128 to 64 blocks raised decode
137.65 to 144.23 and 131.53 to 136.05 tok/s. All eight decode pairs won,
median time reductions 3.79% and 3.42%. Start through last token improved
in six pairs with median reductions of 1.41% and 0.81%. Peak sampled 27934
MiB. Keep the default pending an independent reversed-order replication.

### Reversed full-budget grid replication, 26 Dec 2026

BAAB ABBA on two additional inputs, 256 tokens each. Both grid sizes
matched the compact controls including route digests. Decode rose from
141.02 to 145.40 and 133.72 to 136.31 tok/s at 64 blocks. All eight
decode pairs improved, bringing full-budget decode to 16/16 across four
inputs. Start-to-last improved only 4/8 here. For 2054 the median total
time increased 1.14% with cold first token up 1.51%. Prefer 64 for further
decode experiments, leave the general default unchanged.

### Verifier grid profile, full cache, 26 Dec 2026

Eight instrumented ABBA runs (64/128/128/64 per input). Identical output,
rounds and misses. Per round, main fell 7.278 to 6.470 ms and 7.356 to
6.360 ms, while tail rose 0.624 to 1.181 and 0.755 to 1.365 ms. Exposed
W2 wait also rose 0.551 to 0.817 and 0.636 to 0.913 ms. W1 transfer
changed by at most 0.010 ms in the rounded means. This suggests less
contention for concurrent work, with more visible waiting. Do not sum
overlapping intervals or infer PCIe throughput from the stage counters.

### Split-only 32 vs 64, full cache, 26 Dec 2026

The diagnostic build fixed whole-expert launches at 64. Switching both
halves from 64 to 32 blocks improved decode in 7/8 pairs (144.31 to
146.34 and 135.53 to 136.53 tok/s). Cold first token won only 2/8 and
total duration won 3/8, median total +0.03% and +0.37%. No promotion.
Four matching traced controls, 16 untraced launches. Production unchanged.

### CUDA expert payload, full cache, 26 Dec 2026

Counters at the whole, W1 and W2 fetch kernels measured 85.01 and
96.94 MiB per subsequent token for 2499 and 2560 at 64 blocks. Both
runs generated 256 identical tokens versus their frozen references.
Initial accounting exceeded the engine miss count by 4863 experts.
Sampling immediately after graph warm-up confirmed 16253779968 bytes
before prompt processing in both runs. Subtracting these bytes exactly
reconciles all later payload with recorded misses. This counts requested
expert data, excluding other transfers and PCIe protocol overhead.
No timings from instrumented launches are used.

### W2 correction with stronger regularization, 26 Dec 2026

At the same 380 x 4096 additional int8 bytes, increasing the ridge
factor from 0.25 to 1.0 reduced routed squared error relative to
the uncorrected mix on both calibration (3222.76 to 3202.07) and
calchat (19.5924 to 18.6160). This qualifies the pilot for the 39-case
development panel only. The independent confirm set remains sealed.

### Reject regularized W2 correction, 26 Dec 2026

All 39 development cases were audited against the same inputs, reference
NLLs, route counts and active expert sets as momentpanel. The regularized
pilot passed 30/39 vs 32/39 for momentpanel. Mean KL increased from
0.001324 to 0.001343 and worst perplexity change rose from +1.295% to
+1.397%. All first tokens matched. The routed-error calibration improvement
did not transfer to language-model quality. Do not promote this correction.
No confirm use and no full repack.

### Fixed-depth cost calibration, full memory, 26 Dec 2026

Diagnostic build, 64 blocks, fixed depth 1 with copying disabled. Omitting
adaptive window pricing kept 15 graphs, identical 256-token outputs and
ordered expert selections. Four traced controls and 16 untraced launches.
Warm-up means fell from 667.5 to 189.75 ms and 674.5 to 204.5 ms. Mean
cold first token fell from 17.8245 to 17.2965 s and 17.85375 to 17.41775 s.
Seven of eight pairs improved for cold first token and total time.
Decode changed from 144.48 to 144.25 and 134.46 to 134.26 tok/s.

Separate CUDA payload counters on both inputs measured 16253779968 vs
1430519808 bytes of expert data during warm-up, a reduction of 14823260160
bytes. Subsequent prompt and decode payload totals were unchanged. No
server, adaptive-depth, or 16 GiB inference is implied by these measurements.

### CLI --fixed-warmup, 26 Dec 2026

Initial CLI build at 64 blocks, four traced controls and 16 timings.
Identical 256-token histories and expert routes. Median paired cold first
token time improved 3.11% and 3.28% (7/8 wins), start to last token
2.82% and 2.95% (7/8). Decode 144.39 to 144.44 and 134.72 to 134.19
tok/s. Use this flag for cold start only. No server or default change.
A subsequent build also rejects --no-graphs explicitly.

The final guard rejects six invalid combinations including disabled
graphs. At the default fetch grid, 12 traced launches at 2052, 2054,
2112, 2305, 2499 and 2560 tokens matched frozen outputs and ordered
expert traces, including all four remainders. Each pair kept 15 graphs
and identical miss counts. This validation is CLI only.

### Smooth prompt retention replay, 26 Dec 2026

Frozen 256-token CUDA traces at four lengths, with stock miss counts
matching both CLI capacities. At 2262 slots the log112 rule reduced
aggregate decode misses 92548 to 91195, and at 5974 slots 30423 to 29405.
The scale comes from the current prompt only. Screening results selected
on these traces require a real timing check including eviction overhead.

### Smooth credit in real CLI, 26 Dec 2026

At 5974 slots, four controls matched token hashes, ordered routes,
rounds and predicted miss counts. 16 launches comparing zero vs log112
on the same diagnostic binary reduced misses by 62 and 115. Decode
rose 143.58 to 143.97 and 133.74 to 133.82 tok/s (5/8 wins). Total time
improved in 3/8 pairs. Neither arm established an advantage over historical
stock 64-block runs (144.23 and 136.05 tok/s), which were not interleaved.
No promotion. The next comparison charges all extra work against stock
on the two prompts with the largest predicted savings.

### Reject smooth retention versus stock, 26 Dec 2026

Including all placement overhead, decode for 2052 rose 145.69 to 146.55
tok/s and for 2054 stayed 137.65. Matched route hashes and outputs. The
500 and 341 fewer misses were insufficient. Prefill slowed in 8/8 pairs,
total time improved only 2/8, median total +0.18% and +0.51%. No promotion.

### Specialized two-row I8 output, 26 Dec 2026

All 163577856 logits across 312 verifier rounds matched bit for bit
against the stock CUDA projection. In 16 separate untraced launches,
median reported head time was 0.69 vs 0.69 ms and 0.705 vs 0.695 ms.
Paired median decode time changed by -0.20% and -0.13%, with total
time -0.06% and +0.02%. The size of the gain does not justify adding
a separate production kernel. No default or precision change.

### Measured compact GPU weight payload, 26 Dec 2026

At 65 places per layer (1885 slots, default 128 blocks) with 14620 MiB
peak on RTX 5090, CUDA fetch sites counted 338.16 and 330.51 MiB of
expert data per subsequent generated token. These totals agree exactly
with independent CUDA cache replay. Same inputs, tokens, choices and
round counts as the full-cache 64-block controls (85.01 and 96.94 MiB).
Payload ratios 3.98 and 3.41. These are expert payload bytes, not measured
wire traffic or DDR bandwidth. This is the smaller 16 GiB configuration,
distinct from 78 places per layer. At 100 tok/s the measured schedules
would demand approximately 33 and 32 GiB/s for expert data alone.

### Exact row2 transport pilot, 26 Dec 2026

Layer 66, 512 experts. CUDA packing and on-fetch reconstruction matched
1711276032 raw bytes, including 178 escape rows in W2. The main transfer
shrunk 1671168 to 1601536 bytes per half, excluding the separate exception
table. All 12 paired median transfer measurements were slower at 64 or
128 blocks and batches of 1, 4 and 8. W2 at 64 blocks and 4 experts
rose from 126.62 to 165.65 microseconds. Reject this implementation for
the hot path. Microbenchmark only, no inference timing claim.

### Early metadata and four-word scale restoration, 26 Dec 2026

Keeping the same compact layout, issue base and delta reads before
the main copy. Restore four 32-bit words together. Native bytes matched
across both planes of all 512 experts in layer 66 at 64 and 128 blocks.
At 64 blocks and four experts, W2 fell 126.41 to 120.70 us, then 126.49
to 120.74 us with reversed arms and permuted groups. W1 improved in
groups of four or eight but regressed for a single expert in both runs.
These are isolated pinned-memory transfers without model execution.

### Replayed verifier transfers at 2262 slots, 26 Dec 2026

Replayed the real per-visit CUDA miss counts, including zero misses,
with rotating contiguous expert groups from layer 66. Both 4284 and
4452 visits matched the verifier counters (22260 and 22267 misses).
All 1711276032 output bytes verified. Median isolated milliseconds per
round fell 4.7253 to 4.6133 and 4.5542 to 4.4413 for W1, 4.7315 to
4.5269 and 4.5516 to 4.3514 for W2. These timings omit graph joins,
model compute, and real slot scatter. Test noncontiguous addresses and
overlap before considering any engine change.

### Scattered row2 loads with concurrent W1, 26 Dec 2026

CUDA pointer lists permuted the 512 source and destination slots together.
The same 2262-slot miss counts gave lower isolated transfer times in 16/16
pairs. W2 then ran on a side stream alongside the engine k_exp1 kernel
using 128 pairs of layer-66 calibration activations and their routed W1
weights. The joined interval improved in 8/8 pairs. Medians in ms per
round fell 4.8530 to 4.6437 and 4.6804 to 4.4572. The native W2 plane
and the concurrent W1 output buffer matched byte for byte. This reuses
one layer and rotates synthetic addresses. It excludes other model work,
packing cost and cache management. No end-to-end speed claim.

### Four-layer W2 transport controls, 26 Dec 2026

Diagnostic CLI with native slots and temporary CUDA-generated scales on
expert layers 24 through 27. The two candidate runs verified 201326592
scale bytes each before generation. Both matched baseline outputs, round
counts and ordered route digests (786930 and 807430 choices). The cache
replay predicts 838 and 935 W2 fetches for these layers during generation.
Both cumulative counters include 40 additional calls and 25 additional
fetches beyond that replay. Nominal payload savings during generation are
61.1 and 68.2 MB, a small fraction of all expert data. Timing pending.

## 2026-12-26 13:24 CET - four-layer lossless W2 E2E decision
Sessions 31163 (guard 75) and 21079 (resumed, exit 0) complete.
check_m5_cuda_sidefourfull and report_m5_cuda_sidefour --timed passed
four trace controls and 16 timings. At 5974 slots, 2499/2560 input,
256 generated, median decode tok/s native vs packed 144.31 vs 144.44
and 136.56 vs 136.35. Paired total time +0.03% and +0.71% (3/8 wins).
Median setup 29.90/29.14 ms. Nominal 61.14/68.22 MB saved during
verification excluding warm-up, not PCIe telemetry. No convincing gain
despite isolated overlap result. Keep off. Do not extrapolate to 16 GiB.
Next prioritize payload16 and fetchrepeat16 below 2100 MiB, sparsefetchsmall
below 2200. Otherwise inspect compact verifier W1/W2 wait attribution
for a targeted GPU replay. Preserve all guards and sealed confirm.

## 2026-12-26 13:30 CET - combined transfer replay
Guarded rowjoined exited 0 (72604). Serial W1 refill into the actual
exp1 buffer then concurrent exp1 and W2 on compact verifier counts.
Layer 66 rotating source addresses, independent 128 calibration pairs.
Both planes matched all 1711276032 bytes and exp1 matched bitwise.
Native vs packed median ms/round 9.3073 vs 8.9793 and 8.9836 vs 8.6659
(8/8 faster, ~3.5%). Isolated transport only. This magnitude alone
is unlikely to close the compact decode gap. No promotion or repack.
No lock held. Desktop 2554 MiB. Prioritize payload16 <2100 MiB then
fetchrepeat16, or sparsefetchsmall <2200. Otherwise inspect actual
compact route reuse across rounds for a larger miss reduction than
packing alone. Compare with prior smoothcredit results before coding.

## 2026-12-26 13:49 CET - compact causal reuse validated in replay
compactreuse passed four CUDA traces at 2262 slots. Stock CLI counters
and verifier checks matched. Saturating credit min(255,116*hits) per
resident slot after prefill (reset on eviction) reduced decode misses
23144/23134/21669/24601 to 22706/22164/21074/23239. Aggregate 92548
to 89183 (-3.64%). Increment selected on these traces. Offline knowledge
of the next 29 visits reached 88088, diagnostic only. No timing claim.
Next test a diagnostic CLI against stock with route and miss parity.
engine/m5.cu M5_REUSE_EXPERIMENT already coalesces via miss[e]=-1,
but caps hits at 4 and multiplies by 116 without saturating at 255.
Match simulation exactly, activate only after spec_read. Use isolated
generated fork like m5_stream_smooth.py. Include overhead against stock.
Desktop ~2698 MiB. Prioritize payload16 <2100, sparsefetchsmall <2200.

## 2026-12-26 14:01 CET - hitpilot full controls passed
jointreuse CUDA replay matched previous compact stock, hit and smooth
counters. At 2262 slots log56 plus hit116 gave 88742 misses vs 89183
hit only, a further 441 saves unlikely to justify prompt ranking.
On two additional 1885-slot 64-token traces hit116 reduced misses
6095 to 5817 and 6667 to 6538. At 5974 slots only 73 fewer in 30423
and one prompt regressed. Skip full timing. Guarded hitpilotfull
session 17239 exited 0. Real CLI matched predicted misses exactly on
all four 256-token traces, ordered choices and output hashes identical.
Peak 28119 MiB. No claim of faster generation. No production change.
Next payload16 then hitpilot16 <2100 MiB, sparsefetchsmall <2200.
No running jobs. Desktop 2631 MiB. If still blocked, investigate
causal history surviving eviction on these compact traces. Check
earlier history experiments before coding. No guard changes.

## 2026-12-26 14:09 CET - CUDA history across eviction
New optional M5_HISTORY replay retains one timestamp and count per expert
after prefill, updated on distinct visits including misses. All ten
traces reproduced stock and resident-only controls including MTP counts.
At 2262 slots the 464-visit decay and 116 credit per prior visit
gave 87961 decode misses vs 92548 stock (-4.96%) and 89183 hitpilot
(-1.37%). Selected on these traces. At 1885 the two shorter prompts
show mixed results versus hitpilot (5761 vs 5817 and 6561 vs 6538).
At full capacity 2560 regressed against stock. No timing inference.
Do not promote. Next prioritize actual payload16 then hitpilot16 <2100
or sparsefetchsmall <2200. Desktop 2631 MiB. No active run. If blocked,
focus on a separate lever: profile speculative draft acceptance by
round and rejected work on existing 256-token traces before new sweeps.

## 2026-12-26 14:22 CET - MTP acceptance and rejected work
Four stock CUDA --spec-log controls matched both budgets for ordered
routes and generated outputs. GPU position and miss checks passed.
Of 615 depth-one drafts, 406 stood (66.0%). Among 141 with logged
confidence below .50, 37 stood. Below .30, 5 of 31 stood. Confidence
is rounded to two decimals. Offline replay omitting only second rows
of rejected drafts reduces compact misses by 11367 of 92548 (12.28%).
This uses hindsight. It freezes all later routes and all MTP calls.
Dropping all rows below .50 would also lose 37 useful drafts and
require new rounds. No speed claim. Do not time traced launches.
Next inspect historical depth-zero and brake paths. Build a controlled
one-row vs two-row cost comparison with matched output and per-round
confidence before tuning a causal gate. Preserve graph state and greedy
verification. Prioritize payload16 then hitpilot16 <2100 MiB and
sparsefetchsmall <2200. No GPU job outstanding.

## 2026-12-26 14:42 CET - 0.50 MTP gate decision and combined pilot
Gate50 full 16 untraced trials and metadata audit passed. Verification
window time improved 8/8 but decode only 4/8. 2499 fell 144.78 to
143.10 tok/s and 2560 rose 136.44 to 138.17. No global promotion.
CUDA gatecost checked positions, actual verification widths and CLI
miss totals. At 2262 slots predicted decode misses 92548 stock, 87296
gate, 84091 gate+hit116, 83217 gate+history464. More rounds remain
a cost. Selected simpler gate+hit116 for CLI. Session 93327 exited 0.
All four full-capacity gatehit controls matched stock output, gate
routes and predicted total misses exactly. No compact timing claim.
No jobs pending. Below 2100 MiB prioritize payload16 then gatehit16
(4 traces and 32 timings, all prompts) and hitpilot16. Below 2200
run sparsefetchsmall. Otherwise inspect 65-slot small trace availability
for combined controls and screen real 16 GiB payload on those traces.
Never raise idle guards. No engine default changes.

## 2026-12-26 14:50 CET - combined transport stress
GPU gatepayload matched stock CUDA payload counters exactly at 1885
and 5974 slots on 2499/2560. At 1885 predicted gatehit decode traffic
84.87/78.11 GB vs measured stock 90.42/88.37 GB. At 2262 predicted
74.01/68.84 GB vs predicted stock 77.36/77.32 GB. Expert payload only.
Guarded gatejoin 4232 exited 0. Native transfers with two-row W1
compute on every visit including narrow visits, using 2262-slot miss
counts and rotating one layer. Median total 1421.14 to 1359.69 ms and
1424.47 to 1270.50 ms, faster 8/8. Extra verifier visits included but
MTP, placement, W2 math and other work excluded. No E2E gain inferred.
Desktop 2626 MiB, no lock. Prioritize payload16 then gatehit16 below
2100, sparsefetchsmall below 2200. Otherwise return to STREAM quality:
review momentpanel and gain failures for an activation-aware outlier
protection test on development only. No confirm or whole packing.

## 2026-12-26 15:03 CET - robust calibration on layer 67
GPU robustkeep performed 17 swaps at constant 132 exact experts and
1392271466 bytes. Objective mean plus max per-prompt relative squared
error across eight calwide cases, using within-token cross terms.
Each accepted step matched direct residual recomputation. Both mean
and worst calibration residual fell. All 39 development controls
matched reference NLL, input and route counts. Mean KL .001324 to
.001250, worst PPL +1.295% to +1.049%, but pass count 32 to 31 of 39.
First tokens matched 39/39. Reject for promotion. No confirm use.
Sessions 25503 and 32749 exited 0. No running tests. Desktop 2630 MiB.
Next prioritize payload16 then gatehit16 <2100 or sparsefetchsmall
<2200. Otherwise inspect actual W1 quantization error under moment
fit, test low-cost per-channel correction before nonlinearity against
independent calibration activations. Review existing gain work first.

## 2026-12-26 15:11 CET - W1 preactivation corrections rejected
Guarded CUDA pregain 47326 and preblock 97675 exited 0. Fit W1 gains
on calwide using derivative of the softened squared ReLU. Second arm
also required each 32-channel MXFP8 activation block to improve before
applying it, with exact recomputation after selection. Both consumed
1556480 bytes in addition to the moment candidate. Same routed-error
controls as layergain. Calibration squared error 3222.757 to 3240.291
and 3240.612, calchat 19.592 to 18.571 and 18.570. Both fail the
two-control gate. No development run, confirm or full repack.
No active jobs, desktop 2625 MiB. Prioritize payload16 then gatehit16
below 2100, sparsefetchsmall below 2200. Otherwise inspect profiling
of actual attention/output projection and non-expert work for decode
opportunities beyond transfer optimization. Avoid more scalar gains.

## 2026-12-26 15:22 CET - main stream verifier attribution
Session 5712 exited 0. Four full-budget graph profiles ABBA at 64
blocks matched output, rounds, choices, miss and layer counts. All
globaltimer intervals monotone. Per round 8 attention blocks consumed
2.912-2.923 ms, 32 GDP blocks 2.727-2.741 ms, shared dense 1.532-1.549
ms, exposed join 1.082-1.268 ms. Main work overlaps routed work.
Timer overhead included. Do not sum with side-stream timings or
infer E2E gain. No production changes.
Next split attention_b into QKV, index/mask, score, softmax, mix and
out projection on both sparse branches. Reuse main timer harness and
check --attn-list, amix_from, soft_bits defaults before changes.
Prefer payload16 then gatehit16 if idle <2100, sparsefetchsmall <2200.
No running jobs.

## 2026-12-26 15:34 CET - attention breakdown and active mix test
attick ABBA profiles passed CLI controls and timer audit. Eight listed
attention layers per round. Value mix 1.456-1.470 ms, index projection
through logits 0.727-0.734 ms, mask 0.152-0.157 ms, list 0.065-0.066,
score 0.107-0.113, softmax 0.172-0.182. Instrumentation overhead included.
At bucket 4096 default --amix-from 8192 uses masked k_amix even though
the score path uses a list. All four 4096 vs 8192 controls matched
ordered routes, miss counts, rounds and output. No speed claim.

## 2026-12-26 15:43 CET - earlier attention list mixing
Session 78812 and standalone amixfull report passed. Same stock
executable, --amix-from 8192 vs 4096, 64 refill blocks, 5974 slots.
Matched outputs and routes. Decode improved 144.72 to 146.85 and
136.60 to 139.33 tok/s. All eight decode and prefill pairs won.
Cold TTFT and total only 5/8 wins. Keep opt-in pending more prompts.

## 2026-12-26 15:50 CET - grouped CUDA attention first timing
Session 35624 exited 0, independent mixgroup report passed. Same
5974 slots, 64 refill blocks, 256 output tokens, grouped mix at 4096
versus masked stock 8192. Decode 144.72 to 157.38 and 136.62 to 148.56
tok/s (+8.75% and +8.74%), 8/8 wins. Prefill 351.32 to 356.05 and
360.72 to 365.96, 8/8 wins. Cold TTFT 6/8 and total 7/8 wins. Same
output hashes, routes, misses, rounds. Diagnostic only, still need
direct comparison against early list, compact results and broader
numerical checks before rollout. No default changes.

## 2026-12-26 16:05 CET - opt-in grouped attention and parity
Use --mix-group --amix-from 4096 on the M5 CLI for the tested bucket.
Defaults unchanged. Requires HD 256, TOPK 2048 and batched attention
lists. The threshold still controls when grouping is eligible.
Session 44783 exited 0. On additional prompts 2052 and 2054, direct
4096 list vs grouped ABBA reversal improved decode 147.53 to 157.72
and 139.80 to 149.25 tok/s. All eight decode and 7/8 total wins.
Prefill and cold 4/8 each. Full budget, diagnostic binaries only.
First audit reset counters after prefill and was rejected. Moved reset
before prefill. Session 65753 passed full GPU comparison of 31719424
prompt values and 40304640 verifier values, zero bit mismatches. Output
and ordered routes matched on all four prompts. No server changes.

## 2026-12-26 16:13 CET - uninstrumented grouped CLI controls passed
Fresh engine/m5.cu compiled into .stream-lab/m5_groupcli.exe with
bench/build_m5_stream_groupcli.cmd. Six invalid combinations rejected
in both argument orders. Eight CUDA traces matched prior outputs,
ordered routes and counters for masked 8192 vs grouped 4096 on four
prompts. Added amix and grouped checks to paired timing validation.
Prior amixfull, mixgroup and mixdirect metadata reports passed again.

## 2026-12-26 16:29 CET - grouped CLI 32/32 complete
Session 14672 exited 0. Both CLI and saved-evidence audits passed.
At 5974 slots on RTX 5090, same uninstrumented binary 8192 masked
vs 4096 grouped, four prompts and 16 adjacent pairs. Pooled generation
140.90 to 153.10 tok/s (+8.66%), 16/16 faster. Prefill 363.33 to
366.16 tok/s (11/16). Paired median cold TTFT delta -60 ms (11/16),
but marginal medians 16.1765 vs 16.262 s. Total -205.5 ms paired
median (15/16). Peak board 28114 vs 28113 MiB. No 16 GiB inference.

## 2026-12-26 16:31 CET - grouped attention detail
Session 29645 exited 0. ABBA profiles passed controls, eight of each
segment per round. Grouped mix 0.435-0.440 ms vs prior masked
1.456-1.470 ms. Index costs per round: key 0.223-0.236, normalized
query 0.287-0.291, weights and quantization 0.161-0.165, logits
0.099-0.104 ms. Instrumentation overhead included, not E2E timing.
No active jobs. Prioritize payload16 then groupcli16 if desktop <2100,
sparsefetchsmall <2200. Otherwise inspect B.ik and B.iq projection
kernels for low occupancy at P=2. Check exact accumulation and BF16
rounding, beware four-row B.iw overrun noted in attention_bb. Plan
a small parity-checked generated CLI fork. No changes to defaults.

## 2026-12-26 16:42 CET - join index key into QKV
Diagnostic fork uses the existing batched linear kernel and one more
matrix in its descriptor at P=2 verifier only. Each index-key product
has only 128 rows (16 blocks) alone. Same x input, no change to IQ,
IW, softmax or rounding. Four controls matched every one of 1259520
pre-normalization key values bitwise against a separate CUDA launch,
plus ordered expert routes and output hashes. Shadow disabled in timings.

## 2026-12-26 16:52 CET - IK timing and IQ controls
Session 85747 passed 16 launches. Key projection co-launch at full
budget improved grouped decode 157.63 to 158.19 and 148.39 to 149.12,
7/8 wins. Total only 3/8. No promotion. IQ extension also includes
normalized query projection with separate scratch for quantization,
leaving four-row IW untouched. Four controls matched 6297600 actual
key and query output values bitwise plus ordered routes and answers.

## 2026-12-26 17:02 CET - IQ decision and GDP attribution
IQ and IK co-launch passed 16 timings. Decode improved 157.72 to
158.43 and 148.06 to 149.14 tok/s over grouped baseline. 8/8 decode
wins but total only 5/8. Keep diagnostic pending broader evidence.
Four grouped GPU profiles (gdptick) matched stock outputs, choices
and misses. Exactly 20 routed and 12 other GDP blocks per round.
Combined six input projections cost 1.506-1.517 ms per round vs
0.411-0.415 recurrent update, 0.375-0.379 output projection. Timing
overhead included. All four prior/current stage reports passed.
Sessions 7224 and 91333 complete, no locks. Desktop 2626 MiB.
Next inspect actual weight types in GDP projection bundle and prior
unroll experiments. Test specialized P=2 paths only on supported
shapes, with bitwise comparison and same grouped baseline. Prefer
payload16 then groupcli16 below 2100 MiB, sparsefetchsmall below 2200.

## 2026-12-26 17:21 CET - Reject paired GDP specialization
Session 85618 passed four GPU controls (729262080 bitwise identical
values, matched output and ordered routing) and 16 full-budget timings.
P2 fixed-width INT8 unroll lost all eight matched decode pairs against
grouped CLI. 157.24 to 155.84 and 148.54 to 146.64 tok/s. Window time
rose 1.29% and 1.32%. No production changes.

## 2026-12-26 17:22 CET - Grouped CUDA fetch accounting
Session 73108 complete. At 5974 slots, grouped CLI matched outputs and
miss counts for 2499/2560/2052/2054. Actual expert fetch payload after
first token 85.01/96.94/100.04/98.30 MiB per token. First two identical
to masked controls at all four boundaries. Prompt alone after warmup
151.15/144.83/127.72/123.76 GB, cold TTFT 17.025/16.977/15.539/15.420 s.
Instrumented runs only, peak 28072 MiB. No PCIe wire-byte claim.

## 2026-12-26 17:33 CET - Two 1024-row passes through first 2048 tokens
Isolated generated CLI only. Scratch follows bmax, wide forks 112 to
56. No change to graph keys or sparse tail. Same outputs on four full
5974-slot controls. Session 5517 finished captures, then second GPU
comparison preflight stopped at 75 with prior CUDA context still live.
Session 95684 reran comparisons in separate processes using same lock,
all 2916750 per-layer ordered choices matched exactly. Prompt fetch
GB 151.154 to 99.525, 144.833 to 96.731, 127.717 to 73.809, 123.760 to
72.362. Decode MiB/token 85.03/96.96/101.24/98.92, slightly higher.
Peak 28548 MiB. No speed claim from traces. Keep compact guards.

## 2026-12-26 17:50 CET - Wide prefix timing decision
Session 17629 complete, report revalidated all 32 grouped full-budget
CLI runs on four prompts. 2x1024 vs 4x512 won 16/16 prefill, cold TTFT
and total. Pooled prefill 365.72 to 422.44 tok/s (+15.5%), mean cold
TTFT 16.204 to 15.327 s, median paired reduction 838 ms. Decode flat
152.735 vs 152.740 tok/s. Peak 28088 vs 28510 MiB. No compact claim.

## 2026-12-26 17:54 CET - Bounded scratch verified
Session 34749 verified four 1024-row scratch controls, all 2916750
ordered choices, output and fetch bytes unchanged vs 1024-row pilot.
Peak fell by 369-401 MiB to 28137-28147 MiB. No timed speed claim.

## 2026-12-26 18:00 CET - Single 2048-row prefix traffic
Session 59451 complete. Four 5974-slot grouped GPU captures matched
all four output digests and 2916750 ordered per-layer expert choices.
Prompt fetch GB 68.050/68.448/41.071/41.258 vs two-pass bounded
99.525/96.731/73.809/72.362. Peak 28583 vs 28147 MiB. Decode MiB
per subsequent token 85.01/96.94/102.29/99.65, including a small
increase on edge prompts. Fetch payload only. No timing inference.

## 2026-12-26 18:18 CET - Bounded 2048 vs 1024 timing
Session 20154 complete. Report validated 32 same-binary timings. Pooled
prefill 421.73 to 436.38 tok/s (+3.47%), faster 16/16. Mean cold TTFT
15.356 to 15.231 s, median paired reduction 163.5 ms. Cold and total
won 14/16. Decode 152.42 vs 152.48 tok/s. Peak 28136 vs 28572 MiB.
Use 2048 when a further 436 MiB is affordable, keep 1024 for tighter
budgets pending actual compact measurements. No default changes.

## 2026-12-26 18:25 CET - Opt-in grouped sparse CLI prefix
Session 97615 passed 12 full-budget CUDA controls (4 prompts at each
of 512, 1024 and 2048) plus nine invalid CLI cases. Outputs, ordered
route hashes, misses and execution counts matched each independent
reference. Source promoted byte-for-byte to engine/m5.cu. No changes
to default width, server, or weights. Original pilot generators pinned
to 5bcabfe and verified to regenerate five identical CUDA sources.
For grouped --sparse-prefill --mix-group --amix-from 4096 with existing
--batch-max 512 dependencies, optionally add --prefix-rows 1024 or
--prefix-rows 2048. Only the first 2048 tokens use the new width.
No 16 GiB claim. Full-budget controls peaked at 28584 MiB.

## 2026-12-26 18:39 CET - Final grouped CLI result
Session 3109 and report passed. Same binary, 5974 slots, 64-block
split refill and grouped attention throughout. 512 to 2048 prefix:
pooled prefill 365.84 to 436.19 tok/s (+19.23%), mean cold TTFT
16.124 to 15.166 s, median paired 989 ms saved. Prefill, cold and
total improved 16/16 matched pairs. Decode 153.04 to 152.50 tok/s
(-0.35%), 3/16 decode wins. Overall peak 28034 vs 28498 MiB.
This width change helps reading. The 16 GiB target remains open.

## 2026-12-26 19:02 CET - Combined production CLI and expert fetch counters
Sessions 56996 and 31933 complete. Both reports passed. Same binary
and 5974 slots, sparse prefill, one fixed draft and split 64. Masked
512 vs grouped 2048 plus fixed warmup. Across 16 mirrored pairs on
four prompts, every pair improved prefill, cold TTFT, decode and total
with unchanged answers. Pooled prefill 362.97 to 436.49 tok/s, decode
140.84 to 152.30 tok/s. Mean cold TTFT 16.196 to 14.707 s and total
18.007 to 16.382 s. Peak 28032 to 28498 MiB. Full budget only.
Eight separate instrumented launches matched all controls. Expert
payload during graph warmup 16.254 to 1.431 GB. Prompt 123.76-151.15
to 41.07-68.45 GB. Decode unchanged on two, up 0.36-0.60 GB on two.
No PCIe wire measurement. No changes to defaults or services.

## 2026-12-26 19:10 CET - Reject first rank correction, test ridge
Session 31987 passed integrity audit on all 39 cases. Rankone passed
32/39, same as moment, mean KL .001334 vs .001324 and worst PPL
+1.510% vs +1.295%. All first tokens matched. Reject for promotion.
Session 98677 fit rankridge to combined W1/W2 errors on calwide only.
Same 3332 bytes per expert. Fold in FP32 before W2 in both calibration
and development. Routed calibration errors 3222.757 to 3181.029 and
19.592 to 17.372. Both controls passed. No confirm or full repack.

## 2026-12-26 19:19 CET - Reject regularized rank correction
Session 82605 completed all 39 development controls. Routed references,
inputs and active expert sets matched. First tokens 39/39, but only
31/39 passed. Mean KL .0013332 and worst PPL +1.441%, both worse than
moment. Stop rank-one tuning. No confirm use, no repack.

## 2026-12-26 19:20 CET - Cross-validation of expert allocation
GPU routecv 31774 reproduced joint scores and keep lists on 1685
positions (1505 unique activations per layer). Fit 15 prompts, audit
only activations absent from training in the 16th. Equal weight per
distinct activation reduced mean relative routed squared error on
layer 65 from .000874 to .000796 (16/16 folds); on 67 only 9/16.
At 65 repeated-token inclusive training loss rose from .000417 to
.000437. Test only layer 65 allocation at unchanged aligned bytes,
keeping 67 fixed to prior joint policy. No promotion or confirm use.

## 2026-12-26 19:29 CET - Reject deduplicated layer 65 ranking
Session 13031 complete. All 39 matched cases audited against joint.
Both-layer passes fell 27 to 22, mean KL .002929 to .002999, worst
PPL +2.482 to +2.536%, changed routing positions 583 to 635 of 4894.
Layer 67 alone stayed identical. Calibration error on unseen rows did
not transfer to development quality. Retain the joint reference.

## 2026-12-26 19:40 CET - Stop lossy experiments and profile cache pressure
Session 41304 passed integrity. Projected ranking 26/39 vs joint
27/39, worst PPL +3.274% vs +2.482%. Rejected. Lossy work paused.
CUDA prefixpressure validated all 12 full-budget route schedules
against measured prompt and decode bytes and all four 512-row controls
against 2262-slot miss counts. At 2262 slots, changing prefix width
alone changed decode misses by at most two per prompt. 1024-row
resident-hit credit 116 predicts 23144 to 22712, 23132 to 22164,
21670 to 21072 and 24602 to 23232 decode misses. These are replay
counts, not measured 16 GiB speed. Full capacity effect negligible.
## 2026-12-26 19:55 CET - Mistral server offline ABBA
All eight stackhit controls match replay. Added opt-in --amix-from 4096
to serve_m5 under --spec --mix-group, default remains 8192. Both stage
and plain builds reject eight malformed or unsupported configurations.
Run bench/build_m5_stream_offline.cmd from the CUDA/MSVC shell and
bench/run_m5_cuda_unpack.ps1 -Mode offline with existing fixtures.
Text server --ids, no network, fixed 1, 20 GB expert cache, no long reader,
batch 256, four sequential prompts 2052/2054/2499/2560 per launch,
256 generated each. Pooled decode 133.69 -> 144.73 tok/s (+8.26%),
8/8 wins. Mean first token 9380 -> 9345 ms, effectively unchanged.
All token hashes, expert choices counts, misses and bytes match.
Peak device use 27904 MiB in both arms. No HTTP, vision or 16 GiB claim.
Next stack16 when idle below 2100 MiB (2580 after release). Otherwise
target first token via server prefill integration. No service changes.

## 2026-12-26 20:03 CET - server fresh text schedule
Isolated --sparse-ids bundles 2048 prefix, 512 batch, exact tails, side
prefill, file reads, split refill, fixed warmup and four-row sparse tail.
Offline only, standard MXFP4. No default, HTTP or cache path changes.
Build bench/build_m5_stream_srvprefix.cmd, then guarded mode srvprefix.
Matched ABBA against 4096 grouped, batch 256, --no-long-read on both.
Four sequential 2052..2560 token prompts per process, 256 tokens each.
8/8 lower TTFT and higher decode with identical generated token hashes.
Mean first token 9.333 -> 5.359 s (-42.6%), prompt tokens divided by
TTFT 245.5 -> 427.6/s (proxy), pooled decode 144.96 -> 148.60/s.
Mean request duration from rounded logs 11.09 -> 7.07 s. Peak device
27904 -> 28744 MiB. Fetch counters cover decode only, +1.5% bytes
per panel (101.09 -> 102.63 GB). No claim against default long reader.
Next compare against default long reader with matched capacity and
guarded VRAM, check token agreement before promoting. stack16 remains
first priority when idle below 2100 MiB (2580 after this run).

## 2026-12-26 20:15 CET - prefer the existing wide reader
srvlong stopped on all four mismatched token hashes against sparse-ids.
Do not promote sparse-ids. Default wide reader was already much faster.
Profile confirms actual wide dispatch for all four prompts. Waiting for
experts consumed 368..632 ms of 584..863 ms piece time. Compared only
within the default wide path from here, offline --ids 5974 slots, fixed 1.
wideamix ABBA 8192 vs 4096 grouped, pooled decode 134.29 -> 145.96/s
(+8.7%), 8/8 wins. Mean TTFT 698.0 -> 697.8 ms. wideselect ABBA at
4096 adding M5_SELECT_FETCH=1 and M5_ROUTE_EARLY=1 lowered mean TTFT
697.4 -> 629.5 ms (-9.7%), 8/8 wins, decode 145.86 -> 146.00/s.
Exact prefill logit hashes, generated tokens and decode fetch counters
match throughout both comparisons. Peak 27898 MiB. Selective wide
transfers 39.63/23.93/25.10/23.13 GB per request, excluding warmup.
Parser initially counted 1024 warmup too, corrected and reran.
Next measure selective alone vs early routing and instrument eager
transfer volume. Prioritize stack16 when below 2100 MiB (2564 now).
No change to live services or defaults. No cross-reader quality claim.

## 2026-12-27 10:36 CET - wide reader decode under cache pressure
Completed widepressure 10/9/8.2 GB after prior 12. All reference prefill
logit hashes, generated tokens and choice counts match. 8.2 GB cache
(2436 slots) full-device tests only. Widegrid ABBA 128 -> 64 blocks
97.30 -> 98.81 tok/s, 8/8 wins. Added offline-only --split-ids
to overlap two-position W2 transfer with W1 compute, standard MXFP4.
Widesplit ABBA at 64 blocks 98.93 -> 102.93 tok/s, 8/8 wins but
two runs at 99.9. Mean TTFT 762.4 -> 762.9 ms. Equal wide traffic,
decode 298.49 GB per four requests, exact logits hashes, token streams,
misses and choice counts. Candidate peak 16586 MiB exceeds 16 GiB by
202 MiB. No 16 GiB claim. No HTTP, default or service changes.
Next guarded balanced16 wide reader at 7.6 GB 2262 slots when desktop
below 2100 MiB (2316 after run). Prefer this over stack16 CLI as
default wide prefill is faster. If blocked test full-device pressure
with 7.6 GB cache and 64-block split, no 16 GiB claim. Keep guards.

## 2026-12-27 10:41 CET - 2262 slots and parallel development
Robin asked to continue autonomously until stop. Three 6.2-sol workers
reviewed scratch, generated grid pilot, audited checks. Followups assigned
scratch27 and quality27 (bench/m5_stream_scratch27.py, report_m5_wide27.py).
wide76 ABBA full-device only, 7.6 GB expert cache, 64 blocks. Pooled
decode 93.79 -> 98.57/s, 8/8 wins but one control dipped to 85.5.
Candidate 95.7..99.9, mean TTFT 783 vs 775 ms, peak 15695 MiB vs
15892. Wide transfers 141.98 GB, decode 318.99 GB per four prompts
both arms. Matched token and prefill hashes. EN/DE/EN/SV code, 256
tokens ignore EOS. No strict 16 GiB claim. Added idle logging for
future runs and wideguard16 with balanced16 gate. Prefer when <2100.
GPU session 72596 PID 6312 lock stream-splitgrid27-6312 active,
idle 2196 at start. Pilot build succeeded. Collect and verify
py -3.13 -B bench/check_m5_cuda_splitgrid27.py when done, commit JSON.
Inspect agent deliverables. Keep one GPU queue. No live service changes.

## 2026-12-27 10:49 CET - verified split grid and cache retention
Full-device pressure, 2262 slots. Grid sweep 64/48/96/32 pooled
98.89/99.82/98.52/100.00. 32 won 8/8 vs 64, min 97.1. Independent
widehit27 ABBA at 64 blocks resetting resident credit before each
request and enabling 116 after prefill cut decode misses 95439 to
91351 (318.99 -> 305.33 GB/panel). Wide 141.98 -> 141.91 GB.
Decode 99.00 -> 100.70/s, 8/8 wins, min 98.7, TTFT 771 -> 771 ms.
Matched generated hashes, logits hashes and choice counts. Candidate
peak 15693 MiB sampled. Not a guarded 16 GiB test. No production changes.
Fixed generated scratch fallback (two sites), report cross-binary check.
Scratch pilot compiled. Session 7923 PID 45284 stream-scratch27-45284
started at idle 2196. Collect and check scratch27, commit JSON. Then
combine grid32 and credit116 at 2262 slots vs matched baseline,
prioritize balanced16 guard when idle <2100. Consider 80 slots/layer
with scratch savings. No broad quality claim or held-out use.

## 2026-12-27 10:58 CET - combined credit + grid
Scratch27 matched all outputs and transfers, 93.56 MiB less allocated
but sampled peak noisy, no demonstrated speedup. Keep isolated.
Widecombo27 ABBA BAAB full device, 2262 slots, 64/0 vs 32/116.
16/16 faster, 99.30 -> 101.76 pooled, 12/16 >100, 99.4 minimum on
first request. Mean TTFT 770 -> 770 ms. Matched outputs and prefill
hashes, transfer bytes match previous controls per arm. Candidate
peak 15697 MiB. No guarded 16 GiB claim. No service changes.
Capacity sweep session 52260 PID 5700 stream-widecapacity27-5700
started idle 2199. Collect and verify check_m5_cuda_widecapacity27.py,
commit JSON. Prefer -Mode widecombo16 when idle below 2100.
Robin asked about HKV, reviewed separately. Long context research
remains secondary to Mistral 16 GiB. Keep confirm sealed.

## 2026-12-27 11:09 CET - capacity results and rotating first request
Full-device cache sweep 7.6/7.8/8.0/8.2 GB pooled 101.74/103.76/105.82/
106.84, minima 99.7/100.6/103.1/104.5 sampled peaks 15832/16016/16200/
16386 MiB. All four outputs and logits match across capacities. Chose
7.8 for added margin, 8.2 exceeded 16 GiB. Not guarded 16 GiB results.
Widerotate27 session 13873 PID 38704 stream-widerotate27-38704 running.
Six code/docs prompts, rotate first request, matched 64/0 and 32/116,
8/12 launches saved. 2305 first at 99.5, so no stable 100 claim.
Collect session, verify py -3.13 -B bench/check_m5_cuda_widerotate27.py
and commit remaining JSON. New stricter widerotate16 mode requires idle
<1900 and sampled <16384, widecombo16 unchanged at <2100. If blocked
repeat rotations at 8.0 GB using full guard for stability vs margin.
Plain Python only for metadata, torch comes from existing PS wrapper.

## 2026-12-27 11:21 CET - 36/36 above 100 in full-device pressure test
7.8 GB rotations complete, 35/36 above 100, pooled 103.25, min 99.5.
8.0 GB 2378 slots, six prompts EN/DE/SV rotated, 256 output tokens
each, 6 matched pairs of processes. Grid32 + credit116 vs 64 + 0:
36/36 wins, pooled 101.60 -> 103.65, min 98.7 -> 100.6. Mean first
token 751 ms. Wide payload 211.86 -> 211.76 GB, decode 460.53 ->
443.38 GB per six. Output and prefill hashes matched at both capacities.
Both arms sampled 16145 MiB peak. Offline full-device guard 29000,
NOT a strict 16 GiB run, no 5080 or production claim.
Session 67202 PID 51060 stream-widearena27-51060 active, test scratch
overlay on combined 8 GB pilot. Collect and check widearena27, commit
JSON. Next use existing compact guard below threshold, otherwise validate
longer output lengths or real short prompts with matched GPU controls.

## 2026-12-27 11:30 CET - natural EOS and combined scratch
Combined 8 GB scratch overlay matched tokens, logits and traffic,
saved 93.5625 MiB allocated, candidate peak 15934 vs 16167 MiB
with variable desktop baseline. All 12 candidate rates >100.
Offline wideeos27 uses actual tokenizer EOS, includes stop ID in count,
six prompts in two orders, fixed-1 MTP, --ids only. At 1024 cap six
out of twelve ended naturally (394/581/1017), six reached cap. Exact
256-prefix, prefill and generated ID matches. 12/12 wins, 101.53 ->
103.96 pooled, 101.2 minimum, 751.8 ms mean first, 8.86s mean total,
candidate peak 15939 MiB. Full-device guard only. No HTTP or 5080 claim.
Session 40001 PID 13064 stream-wideend27-13064 active, cap 1536 with
prefix1024 validation. Collect then check_m5_cuda_wideend27.py, commit
JSON. Prefer guarded mode when eligible. Next broaden to short chat
prompts with natural EOS, distinguish prefill below wide threshold.

## 2026-12-27 11:40 CET - short natural multilingual panel exposes tail
1536 cap wideend27 passed all output and 1024-prefix checks. 8/12 EOS,
12/12 wins, 104.31 pooled, 100.2 min, 16065 MiB peak. Shortchat27
8 development prompts 114..158 tokens, EN SV DE FR ES ZH JA AR in two
orders, EOS in all 16. Matched outputs and prefill hashes. 15/16 wins,
107.63 -> 109.40 pooled but 10/16 above 100. SV/ZH/AR 35/22/27 tokens
at ~92/82/86. Mean first token 815 ms, more than long reader. Decode
381.44 -> 369.48 GB per panel, short prefill 228 GB. Full guard only.
shortwide27 lowered reader threshold to 96. REJECT 8/8 prefill hash
mismatch and 6/8 different outputs. Do not change reader threshold.
Shortpass27 compiled, session 8240 PID 22596 stream-shortpass27-22596
active. Verify one-pass, side fork, reject any drift before promoting.
Collect and commit JSON. Keep strict guards and reserve confirm.

## 2026-12-27 11:50 CET - exact one-pass + prompt-aware retention
shortpass27 all 48 outputs and prefill hashes matched archived controls.
Default vs one-pass vs one-pass side TTFT 814.51/653.24/618.71 ms,
mean total 2.309/2.154/2.131 s (16/16 faster both variants), read
payload 228.32 to 169.28 GB per eight, decode increased 369.48 to
376.47 GB. Isolated shortseed27 ABCCBA keeps prompt-frequent experts
during prefill then resumes decode credit. Scale 0/16/32 pooled
108.13/109.80/109.40, min 77.0/86.7/84.4, 10/16 >100 each, all
hashes and counts matched. Scale 16 decode payload 366.05 GB vs
376.47 GB, candidate peak 15915 MiB full-device guard. Do not claim
stable >100 or promotion. Keep one-pass + side + 16 as candidate.
Session 4426 PID 26872 stream-shortcross27-26872 active. Other eight
development prompts (budgetpair hashes, not confirm) ABCCBA three
arms, same executable for seed 0 vs 16. Verify and commit returned
records. Then prioritize 16 GiB guard if eligible and improve short
decode under 100 via profiling. Do not start services.

## 2026-12-27 12:00 CET - cross-language replication and negative tail weighting
Shortcross27 passed all eight complementary tasks twice. Control vs
one-pass side plus seed16: 787.65 -> 592.78 ms TTFT, 2.441 -> 2.214 s
mean request, pooled decode 115.09 -> 117.33, min 90.2 -> 93.7, 12/16
>100. Output and logits hashes match, 14/16 naturally ended. Controls
and candidate from different pilots, seed-only contrast same binary.
Logs on first panel show ZH 1.50 tokens/round, 167.6 misses/round,
14.85 ms verification batch of 17.30 total vs JA 1.72,124.8,12.35/14.44.
Shorttail27 both panels 16/8/4 vs 16 with final 16 positions
weighted 5x at same overall scale. All 11/16 >100, minima
88.1/87.3/85.7/85.7. Keep scale 16, no tail bonus. Full guard only.
Shortfull27 compiled. Session 8465 PID 51424 stream-shortfull27-51424
active. Matched 8 vs 20 GB to bound cache effect. Collect, verify
and commit JSON. Prefer compact guards if eligible. Next examine first
round misses and MTP acceptance. No confirm or live service touched.

## 2026-12-27 12:11 CET - guarded 16 GiB and measured capacity effect
widecombo16 completed 8 launches ABBA BAAB under balanced16, idle
<=1957 MiB, total sampled peak 15454 MiB. 2262 slots 7.6 GB. 64/0
vs 32/116 pooled 97.27 -> 99.74, 16/16 wins, 11/16 strictly >100,
min 97.4. Mean TTFT 777 -> 776 ms. Matching token and prefill hashes.
Do not equate to 8.0 GB cache full-guard 36/36. Still short of goal.
shortfull27 paired natural EOS short dev panels, 16 prompts. 8 vs
20 GB cache pooled 112.48 -> 181.07, min 87.2 -> 137.8, 10 vs 16
above 100, mean TTFT 614 -> 495 ms. Decode payload 752.92 -> 204.50 GB.
shortrounds27 diagnostic D2D counters validated all choices, misses,
output hashes against uninstrumented. ZH dispatch first four rounds
186 vs 59 misses, later 160 vs 53, later only 1.4 tokens/round.
Next widerotate16 when idle below 1900. Otherwise prioritize reducing
verification misses across entire decode, not just first rounds.
No active session. Keep gates, no live services or confirm.

## 2026-12-27 12:21 CET - short response confidence gating
shortgate27 natural EOS, fixed depth 1, same executable. Narrow the
verifier to the anchor after a low confidence draft. At 8 GB cache
full-device guard, thresholds 0/.30/.50 pooled 110.53/111.80/112.56,
decode 752.92/739.47/722.41 GB over 16 questions. Logits and answers
matched. Minimum 85.0/86.1/87.4. No default change. Verify repeatability.
Session 18968 PID 2200 stream-shortgate16-2200, ABBA then BAAB
at balanced16 7.6 GB. First panel complete, second underway. Collect
and verify py -3.13 -B bench/check_m5_cuda_shortgate16.py. Compare
per-task total time, gate is not beneficial on all prompts.
If idle <1900 prefer widerotate16. Otherwise target 16 GiB wide reader
with same selective verification and scratch overlay at 2262 slots
under existing gate, or profile further if unavailable. No confirm.

## 2026-12-27 12:25 CET - shortgate16 complete, keep threshold off
Strict 16 GiB 7.6 GB cache, ABBA/BAAB 16 tasks twice per arm, 8 languages.
Exact outputs vs corresponding unrestricted reference. Gate 0 -> 0.50
cut decode transfers 786.25 -> 754.92 GB per panel pair. Pooled decode
109.92 -> 110.22 tok/s, minimum 83 -> 85.2, over 100 fell 18 -> 16 of 32.
TTFT 614 -> 624 ms. Approximate mean time through final token 2.225 ->
2.230 s (offline, rounded rates). Faster on 9/16 task means but regressed
up to 92 ms. No consistent end-to-end benefit. Peak 15487 MiB.

## 2026-12-27 12:30 CET - widegate16 ABBA
Strict balanced16 2262 slots on 5090, offline long prompts, EOS or 1024.
Gate 0 -> 50 improved 12/12 paired decodes, pooled 99.35 -> 101.41,
min 96.6 -> 98.5, 4 -> 7 of 12 above 100. Peak 15354 MiB. TTFT 764 ->
760 ms, approximate mean reply time 9.249 -> 9.073 s. Per six prompts
1495.23 -> 1406.05 GB decode expert fetch. All 24 digests, logits, EOS
and counts matched wideeos27. Same six fixtures twice. No HTTP claim.

## 2026-12-27 12:35 CET - selective verification replication
BAAB strict 16 GiB 102.11 -> 103.61 tok/s, 10/12 wins. Combined ABBA
and BAAB 22/24 paired wins, pooled 100.71 -> 102.50, 12 -> 17/24 >100,
min 96.6 -> 98.5. Mean offline reply 9.130 -> 8.984 s. Peak 15490 MiB.
Same 6 prompts x4 per arm, 48 exact outputs. Decode fetch -5.96%,
prefill 213.64 -> 213.78 GB per six. Time drift across blocks exceeds
the gain, so compare paired runs only. No sustained >100 claim.

## 2026-12-27 12:48 CET - MTP policy depends on expert cache
At 2262 slots under strict 16 GiB, threshold 50 beat 30 in 12/12 pairs,
104.03 -> 105.65 pooled, minima 99.2 -> 103, 15490 MiB peak. New block
alone passed 100, but earlier repeats dipped to 98.5. Keep testing.
Full 20 GB cache (5974 slots, 27183 MiB peak), threshold 0 -> 50 won
only 1/12 with one tie. 152.97 -> 151.44 pooled, minimum 142.2 -> 139.5,
TTFT 587.5 -> 588.8 ms, mean total 6.099 -> 6.155 s, 422 -> 402 GB
decode per six. No gate at full budget. All 48 outputs exact vs baseline.
Long offline replies only, 6 unique fixtures repeated in two orders.
The server parser rejects --spec-log. Separate bins pilot enables the
existing engine flag inside offline --ids. Diagnostic timing only.

## 2026-12-27 12:58 CET - strict extended crossover
1536 cap, six existing fixtures twice per arm. 24/24 exact vs wideend27,
8/12 EOS per arm. Threshold 0 -> 50, pooled 101.82 -> 102.30, min 96.8
-> 98.6, above 100 6 -> 10/12. 8/12 paired wins, peak 15491 MiB.
TTFT 759 -> 761 ms, mean total 11.400 -> 11.352 s. Decode transfer
1915.03 -> 1799.85 GB per six. Gain small vs between-run drift.

## 2026-12-27 13:09 CET - eight multilingual code questions
SV ZH DE FR AR ES JA EN, 513..2355 prompt tokens. Two orders per arm,
all 64 generated sequences matched across budgets and threshold choices.
Only 2/16 replies per arm reached EOS, 14 hit 1024. Offline, no HTTP.
Strict 16 GiB 0 -> 50 won 16/16, pooled 101.03 -> 107.76 tok/s, minimum
95 -> 103.1. Mean TTFT 694 -> 686 ms, mean total 10.418 -> 9.802 s.
Peak 15487 MiB, decode 2323 -> 2185 GB per eight, wide read 267.89 ->
268.15 GB. Prompt tokens per TTFT second 1789 -> 1810. Clock drift
between launches, requiring interleaved check before interpreting gain.
Full cache won 9/16, 158.06 -> 158.39, min 150.3 -> 150.6. TTFT 512 ->
513 ms, total 6.727 -> 6.715 s. Peak 27186 MiB. Decode 684 -> 652 GB,
wide read 189.26 -> 189.58 GB. Prompt tokens per TTFT second 2427 ->
2422. Keep gate off at full. Exactness here is against MTP control,
not semantic validation. No changes to defaults.

## 2026-12-27 13:16 CET - interleaved multilingual control
Strict 16 GiB 2262 slots. Within-process ABBA repeated twice, reversed
in paired processes, two rotations. Threshold 50 wins 15/16, pooled
101.95 -> 104.72 (+2.72%), min 95.9 -> 100.0. Strictly >100 in 15/16.
TTFT 691 -> 692 ms, mean total 10.327 -> 10.073 s. Peak 15503 MiB.
2323.04 -> 2184.70 GB decode per eight. All 32 outputs and logits
matched the per-policy controls. Smaller than launch-level gain. Use
this estimate for this panel. Does not isolate clocks from all drift.

## 2026-12-27 13:24 CET - reject shortghost16
Two panels x 8 questions x 2 arms x 2 orders. All 64 exact vs control.
Recredit after eviction within 464 layer visits cut transfers 786.25 ->
782.56 GB per 16 prompts (-0.47%). Decode 111.42 -> 110.77 pooled,
minimum 82.9 -> 85.1. Mean TTFT 606 -> 611 ms. Mean total time 2.195 ->
2.209 s. Peak 15488 MiB. No useful end-to-end gain. Keep off.

## 2026-12-27 13:27 CET - split refill timing breakdown
shortstamp27 instrumented CUDA globaltimer, 16 short prompts, 1648
two-row rounds per budget, 28 sites per round, all hashes, fetches,
choices and lengths match archived uninstrumented responses. Full guard.
8 vs 20 GB expert cache, per round over all 28 layers in milliseconds:
W1 transfer 4.372 vs 1.247. Concurrent W2 transfer 4.405 vs 1.453,
W1 product 0.897 vs 0.908, subsequent join wait 3.550 vs 0.667, W2
product 0.865 vs 0.892. W2 and W1 product overlap, do not add them.
Mean split misses 131.19 vs 34.49. W1 transfer + exposed wait account
for 7.922 vs 1.914 ms. Diagnostic includes graph nodes and event costs,
not an E2E rate. Prioritize payload reduction over small arithmetic gains.

## 2026-12-27 13:31 CET - equal split geometry
The 408 blocks per MXFP4 projection divide evenly by 24 and 34.
ABCCBA, two multilingual short panels, full guard 8 GB cache. All
48 output hashes and transfer counts exact. 32/24/34 pooled
109.87/110.47/109.87, minima 83.6/85.9/83.6, total mean seconds
2.237/2.230/2.241. Small advantage within normal drift. No promotion.
No active session. If idle <2100 replicate 24 vs 32 under balanced16,
otherwise use full guard to profile split transfer payload, e.g. test
unrolled aligned vector copies with unchanged bytes. Confirm sealed.

## 2026-12-27 13:42 CET - split-copy rejection and W2 group demand
Shortload27 matched all 48 outputs, choices and bytes. Fixed 24 blocks,
baseline vs tile 4/17: pooled 109.15/109.10/106.96. Reject unrolling.
Shortmap27 measured W2 demand using actual two-row hidden activations on
28 layers, 16 short dev prompts, two budgets. Matched split stamp miss
totals and all 32 answers exactly. Dense execution. Modeled potential
payload reduction after missing group repair, excluding indexing and
layout costs: 8 GB cache 15.58/16.45% for groups of four channels vs
23.70/24.45% for two. 20 GB 6.51/6.29% vs 10.09/9.44%. Not measured
traffic savings or speed. Next adapt w2sum weighted projection replay
to two-channel uint8 scatter with validity bitmap vs four-channel and
dense using existing GPU calibration and exact output checks. No active
session, confirm sealed. No full model conversion.

## 2026-12-27 13:47 CET - two-channel real activation replay
w2pair27 and wide. 65 and 67, 840 positions x 2 calibration panels
each. Identical weighted projection bits on GPU vs uncached dense, also
after slot reuse and forced stale data. Identical LRU schedule, 3 arms.
Median per-position time vs dense improved 24.12..27.73% at 78 slots
and 10.89..15.13% at 206 slots. Vs four channels 6.57..8.43% at 78.
One warp per 768-byte slab with one uint8 write per row. Excludes packing,
final repair, global eviction and other inference work. No E2E claim.

## 2026-12-27 13:51 CET - shortbyte27 real offline integration
8 GB expert cache, full guard, peak 15956 MiB. Fixed depth 1 only.
MoE indices 2,4 selected from shortmap27. 1.5 GiB temporary mapped
host sidecars populated by CUDA in both arms. Per-request validity and
missing-group repair. 16 instrumented and 32 timed responses exact vs
dense, all split counts and both layers' fills and repairs matched
expected demand. Net W2 payload avoided 24.776 GB per 16 requests
vs 752.92 GB baseline decode (logical bytes, no PCIe bus measurement).
ABBA pooled 108.95 -> 110.34, TTFT 638.7 -> 634.3 ms, mean total
2.2633 -> 2.2385 s. 15/16 decode and total wins. Server rate already
includes 4.176 ms mean repair (logged before finalization). Rechecked
using corrected offline report, which no longer adds repair twice.
Session 11457 PID 26936 shortbyterepeat BAAB active. Verify indices
6..9, commit, compare reversed. If promising, scale 2 to 4 layers
(0,1,2,4) under same safeguards. No full pack or confirm.

## 2026-12-27 13:56 CET - reverse order for two layers
BAAB 110.34 -> 110.97 pooled, total 2.2325 -> 2.2302 s, 13/16 decode
wins and 11/16 total. 32/32 exact. Combined with first run, 28/32
decode and 26/32 total wins. Pooled gain modest, one panel slower on
total time in this order. Peak 16070 MiB, full device guard.

## 2026-12-27 14:01 CET - four-layer partial W2
MoE indices 0,1,2,4. 3 GiB additional temporary pinned host sidecars
in both arms. Full guard 8 GB cache, sampled peak 15949 MiB. All 16
instrumented requests matched per-layer fills/repairs in shortmap27.
32/32 timed responses exact. Net logical transfer reduction 47.234 GB
per 16 (6.27%). ABBA pooled 107.86 -> 110.03 (+2.01%), min 83.5 ->
84.8, 15/16 decode and total wins. Mean TTFT 659 -> 649 ms and total
2.300 -> 2.258 s including mean repair 8.55 ms. No default changes.
Session 59855 PID 56356 shortfourrepeat BAAB active. Verify indices
6..9 and commit. Next measure 4 layers on longer real decode, fixed
one draft only (P=1 is guarded during partial residency). Use wideeos27
as base, byte-mode setup before graph capture. Profile exact fills via
wide equivalent of shortmap27 if needed. Keep confirm sealed.

## 2026-12-27 14:11 CET - four-layer reversal and long verification
Shortfourrepeat 32/32 exact. BAAB pooled 108.50 -> 111.91, mean
2.286 -> 2.223 s. Combined ABBA/BAAB pooled 108.18 -> 110.96,
31/32 decode wins and 29/32 total wins. Only 21/32 above 100. Peak
16089 MiB, full guard. Generated shortmap/shortfour CUDA unchanged
by shared source refactor (compared file hashes).
Long run widefour27 session 14740 safely stopped after first demand
profile by commit guard 75. After memory recovered, resumed via session
9511 PID 63168, both dense probes and first active audit verified.
Collect and verify with py -3.13 -B bench/check_m5_cuda_widefour27.py.
Resume guarded -Mode widefour27 if 75 and memory allows. No duplicates.
Pending uncommitted w2word27 grouped bitmap CUDA replay (modes registered
in wrapper). After GPU idle, py -3.13 -B bench/build_m5_stream_w2word27.py
then & .stream-lab/build-w2word27.cmd, guarded modes w2word27 then
w2word27wide if eligible. Compare us_per_position indices 2 vs 3 on
78/84/206, verify identical bits and per-step group counts. No confirm.

## 2026-12-27 14:21 CET - long four-layer result and bitmap replay
widefour27 resumed after a second guard 75 when free memory recovered.
Both 6-prompt orders, 12 dense demand profiles, 12 fill audits and 24
timed responses exact. Net payload avoided 91.98 / 91.95 GB vs 1436.84 /
1436.71 GB logical decode requests (~6.4%). ABBA pooled 98.60 -> 100.47
tok/s, min 93.5 -> 94.2, 11/12 faster decode and total. Mean TTFT 782 ->
779 ms, total 9.332 -> 9.170 s including 8.80 ms repair. Peak 16071 MiB
full guard with 8 GB cache. Not a strict 16 result. Setup time excluded.
w2word27 and wide replay exact output bits and per-step group counts.
Grouped bitmap scheduling vs one warp per pair increased median time
in 10 of 12 comparisons, including all 4 at 78 slots. Reject change.
Session 95298 PID 66292 widefourrepeat BAAB active. Verify indices
6..9, commit, compare combined. If exit 75 resume only after memory
recovers. Next consider 8 layers (0,1,2,3,4,5,8,27) if ample commit
or strict compact demand profile when idle below 2100. Keep all guards,
no P=1 while partial weights are live. No full pack or confirm.

## 2026-12-27 14:32 CET - four-layer reversal and eight-layer pilot
widefourrepeat stopped safely at guard 75 after index 6, resumed after
memory recovery. Combined ABBA/BAAB pooled 99.31 -> 100.33. 22/24
paired decode wins, 8 -> 15 strictly above 100. Mean total 9.268 ->
9.181 s. Index 6 final response at 81.2 tok/s retained, GPU utilization
dipped to 75% near tail. Cause uncertain. Full guard only, no stable
floor. w2vec27 and wide exact, replacing uint32 loads with uint2 took
longer in 7/12 calibration comparisons including 3/4 at 78 slots. Reject.
wideeight27 session 82564 PID 58112 running. 8 layers (0,1,2,3,4,5,8,27)
selected by net payload across both dense GPU demand profiles. Additional
6 GiB mapped host memory allocated on both arms. First 6-prompt audit
passed with 163.285 GB avoided after repair vs 1436.84 logical GB.
Collect and verify py -3.13 -B bench/check_m5_cuda_wideeight27.py.
If 75, check Windows commit and GPU idle before resuming guarded mode
wideeight27. Then wideeightrepeat for BAAB. No full pack or confirm.

## 2026-12-27 14:39 CET - eight-layer first crossover
wideeight27 audited both rotations. Net W2 reduction 163.285/163.242 GB
per six vs 1436.84/1436.71 GB dense logical traffic (~11.36%). ABBA
101.50 -> 106.47 pooled, min 98.7 -> 103.1. All 12 paired decode and
total wins. Mean TTFT 763 -> 761 ms, total 9.068 -> 8.679 s including
15.65 ms mean repair. 12 audited and 24 timed outputs exact. Peak
16082 MiB on full guard with 8 GB cache. 6 GiB host sidecars, setup
excluded. Not strict 16 or real HTTP. BAAB session 76869 PID 56444
wideeightrepeat underway. Collect, verify, commit indices 6..9.
Pending uncommitted mixed-width pilot: generated m5_stream_gateeight27.py
and drivers gateeight16 / gateeight27. Adds scalar W2 support alongside
two-row path, selects threshold 50 and checks scalar + pair counts.
After measurement finishes, compile both via vc-grid27.cmd replacing
splitgrid27 with gatemap27 and gateeight27 separately, then guarded
gateeight16 if idle <2100, otherwise gateeight27. Verify all 28 layers
on diagnostic plus actual selected fills before accepting. Keep confirm.

## 2026-12-27 14:44 CET - eight-layer reverse control
BAAB 104.69 -> 107.67, minimum 101.8 -> 102.8, mean 8.808 -> 8.587 s.
Combined 24/24 decode and total wins across six repeated fixtures,
103.07 -> 107.07 pooled, min 98.7 -> 102.8, above 100 in 19 -> 24.
Mean total 8.938 -> 8.633 s, prompt tokens per TTFT second 2982 ->
2981. Fixed depth 1 only. Peak 16082 MiB with full guard and 8 GB
expert cache. All output hashes exact, no strict 16 claim.
## 2026-12-27 15:08 CET - selective MTP reverse and strict audits
BAAB 28228 exit 0. With similar peaks (15988..15998 MiB), pooled decode
106.45 -> 110.81, mean total 8.674 -> 8.366 s. Combined ABBA/BAAB 103.93
-> 108.72, 23/24 decode and total wins, 24/24 optimized >100, 103.6 min.
Includes anomalous ABBA dense peak 19246. Six offline fixtures repeated,
not 24 distinct prompts. Full guard 8 GB cache. No HTTP claim.
Strict 16384 MiB guard 2262 slots: two demand profiles and both audits
verified. Avoided 159.662 and 159.574 GB including repairs, first vs
1406.264 GB logical decode requests. Payload accounting, not PCIe counters.
Peaks <=15479 MiB. No timing inference from instrumented runs.
