# Active on 2026-12-26 CET

Robin resumed Slipstream. Read the newest checkpoint at the end first.
GPU-only model tests, one guarded run at a time. Never restart CPU queues.
No full model repack before passing quality gates. No publication.
All previous pauses below are historical.

## Historical log

# Autonomous STREAM work

Workspace C:/Users/robin/Documents/slip-stream-pilot on codex/m5-stream-pilot.
Keep original release and all production engines untouched. No GPU without
checking service activity, locking and guarded VRAM constraints. CPU tests
use PowerShell, PYTHONDONTWRITEBYTECODE, CUDA_VISIBLE_DEVICES=-1,
OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1, and
$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe -B.
Commit selected source and metrics only. No weights or local caches in Git.

f7bc9d6 tested seven encodings and 32 experts on 94 calls. Adaptive
saved 15.86% vs RC3 row2 before alignment, with 16.92% mean expert-output
error. No evidence yet that model-level quality holds. Pilot results
are in bench/m5_stream_pilot.md. Do not equate errors to quality loss.

Current task: CPU suffix replay from archived f1..f4 using 32 most
frequent sub67 experts from meng. Measured probability changes are
conditional on frozen prefix activations. Confirm A/A exact, quantify
archived drift independently. Historical f1 current gdp68 output differs
in 135 elements even with archived original sub67 and 1,2,4,8 threads.
Do not score the lossy path against a different runtime. CPU results
are not end-to-end CUDA measurements. Require independent prompt data
before a promotion decision.

2026-12-24 08:54 00f2b15 archived suffix PASS. See bench/m5_stream_suffix.md
and JSON. Original/lossless logits identical. Adaptive +0.9565% prompt
PPL on 81 labels, 1/229 argmax changes, KL .000374. No promotion.
Automation 1bc59060-c128-4585-9acd-93179844f8fe active every ten minutes.
CPU-only normal 2 threads below normal priority. Session 97647 PID 8648
(launcher 55268) runs fresh 380-token Swedish reference under .stream-lab/sv,
log .stream-lab/sv-run.log. Session 95300 PID 52868 is already waiting
for that job to exit then automatically runs suffix --dump .stream-lab/sv
to bench/m5_stream_suffix_sv.json with .stream-lab/sv-replay.log.
Do not start a duplicate. Poll sessions if exited. No GPU. Check available
RAM and other workloads before more full reference passes. Fresh reference
must reproduce full original hidden states exactly, fail closed. Verify
nll ratio via exp(nll_b-nll_a)-1. Record outcomes even if negative.
After Swedish test prioritize independent code/tool fixture and improving
adaptive codec (activation sensitivity without tuning on test text).
No full conversion. Keep experiments isolated. Never commit .stream-lab.

08:59 2cfb1b1. Both Swedish sessions exited 0. Fresh Swedish A/A
exact, adaptive +0.820% PPL, 9/380 changed, KL .002152. No lossy
candidate qualifies. New code and tools test fixtures validated offline
and frozen. Session 63235 PID 51916 runs code (274 tokens) reference
then suffix then tools (221 tokens) reference and suffix sequentially.
Below normal CPU only. See .stream-lab/{code,tools}-{run,replay}.log.
Output bench/m5_stream_suffix_{code,tools}.json. No duplicates.
If paused put .stream-lab/pause.flag and stop only owned jobs. If
exit 75 check free physical RAM before resuming missing fixture only.
Review results and commit. Next experiment use a separate calibration
source for per-input channel importance in W1 and W2, then compare
same byte budget and exact controls. Reuse stored activations under
.stream-lab. Test data must not supply calibration weights. Consider
protecting the most sensitive experts completely while accounting
for aggregate bytes. Do not select winners based on test prompts.

09:10 f7fab7d results code PPL -0.072%, tool messages -0.323% for
adaptive, 1/274 and 6/221 top changes. No promotion. CPU calibration
session 92010 PID6276 below normal independent 289-token fixture.
Session 9254 PID7396 waits for this exit and success then sequential
sv,code,tools,archive suffix with --calibration .stream-lab/calibration,
outputs bench/m5_stream_activation_{key}.json and .stream-lab/{key}-activation.log.
Do not start duplicates. Poll exited sessions. Preflight five unit tests
pass. Compare all original formats to previous JSON, verify cross-fixture
records/hashes, equal bytes, threshold per fixture and commit. No GPU.
If still running, prepare a small offline comparison tool for that
validation. If fail check diagnostics. No test tuning or full repack.

09:20 calibration and activation sessions exited 0. 79bc45a validates
all controls and hashes; activation same bytes PPL Swedish +0.5168%,
archive +0.8338%, still fail. New frequency and sensitivity plans keep
8 of 32 original, 24 adaptive-all, payload savings about 15.99%. Plan
is committed. tools/m5_stream_suffix.py protection integration pending
commit after GPU-free CPU validation. Session 49921 PID51928 runs sv,
code,tools,archive in sequence using --protection bench/m5_stream_protection.json,
logs .stream-lab/{key}-protected.log. Poll when exited, do not duplicate.
Verify lossless, adaptive-all results vs original JSON for all existing
masks, check touched counts and separate gates, document then commit
tools/m5_stream_suffix.py and bench/m5_stream_protected_*.json. Need
held-out replication before larger interventions even if gates pass.

09:29 session49921 exited 0. Four protection results and check_m5_protection.py
verified, both policies pass fresh sv/code/tools but archive still fails
PPL (+0.7298%, +1.2186%). New held-out ferry and routes fixtures frozen
after plan 1661270, session52248 PID52920 runs low priority 2 CPU thread
reference and protected suffix sequential for both, logs .stream-lab/{key}-run.log
and {key}-protected.log. Poll when exited, do not duplicate. Validate
py -3.13 -B bench/check_m5_protection.py sv code tools archive ferry routes.
Commit results, no promotion yet. Next priority quantify archive sensitivity
by splitting NLL per prompt and repeated prefix vs unique labels from
the same frozen inputs (no retuning on scored texts). Consider independent
fresh technical prompt using chat tokens and replicate any archive failure.

09:40 session52248 and 59525 exit 0. Both held-out ferry and routes
pass both policies, archive still fail. All previous archive values
exactly reproduced, 39/81 repeated chat header labels, frequency 1.7365%
on repeated and -0.1961% on unique; deduplicated diagnostic +0.2574%
does not waive original gate. Session20448 PID55972 below normal CPU
running reference then protected replay --diagnostics for queue_chat
and queue_plain sequentially, same 74 Swedish body tokens. Files
.stream-lab/{key}-run.log and {key}-protected.log. Poll when exited.
Check py -3.13 -B bench/check_m5_protection.py queue_chat queue_plain
and compare labels.body and labels.wrapper vs labels.all per policy.
Fresh script adds body/wrapper after archive diagnostic, before queue
suffix starts. Validate token equality, record results, commit. Next
experiment: quantify whether protecting experts chosen on independent
chat-format calibration reduces header drift without test leakage. Keep
original thresholds and also test genuinely new prompts. No GPU.

09:50 session20448 exit 0. ab4c0a8 matched 74 body tokens, both
full prompts pass but wrapper-only drift +1.3253/1.0906%. No promotion.
Session75944 PID54328 creates independent calchat (62 tokens using same
fixed settings prefix with different English question) then freezes
bench/m5_stream_calchat_plan.json. Session88692 PID50300 waits for that
exit, runs tools/m5_stream_blend.py to create bench/m5_stream_blend_plan.json
with equal normalized weights from previous and chat calibration, aborts
if protected set already tested. Then sequential replay queue_chat
queue_plain archive sv ferry code tools routes guarded and audited with
py -3.13 -B bench/check_m5_protection.py --blend KEY. No duplicates.
Logs .stream-lab/{key}-blend.log. If finished check per-mask comparisons,
collect both sessions, commit selected sources/reports and document
negative results. Pending tools/m5_stream_blend.py, tools/m5_stream_suffix.py
calibration exclusion, bench/check_m5_protection.py --blend. Synthetic
negative checks duplicate calibration, wrong byte count, NaN and matching
control passed. Current exposures share known template, need new prompts
for independent checks and no whole repack. No GPU.

10:02 local. ea697d4 equal blend audited all 8, reject archive +1.2186%.
3e687e5 frozen header plan protects four routes' experts plus top four
remaining blend (15.9901% payload savings on sample). CPU only job PID
19072 session 19781 started sequential archive queue_chat sv queue_plain
ferry code tools routes. Inspect .stream-lab/*-header.log, poll before
any more work, audit py -3.13 -B bench/check_m5_protection.py --header
archive queue_chat sv queue_plain ferry code tools routes then document
and commit bench/m5_stream_header_*.json. Check actual header loss in
diagnostics and tradeoff on plain body. Known template, require fresh
validation even on success. No GPU or full repack.

10:11 local. b6656ff header reject 7/8. Repeated PPL +1.5886%,
upstream trace route difference at position 9 (67 vs 419, #11 on
calchat). e414303 reserve top11 plan frozen on calibration. CPU job
PID 17120 session 66831, logs .stream-lab/*-reserve.log. Poll, audit
py -3.13 -B bench/check_m5_protection.py --reserve archive queue_chat sv queue_plain ferry code tools routes
then verify repeated diagnostic, commit reports and docs. If all pass
freeze fresh unseen validation cases incl structured tool and Swedish,
compare with matched reference and check top-1 at answer positions.
No GPU, no repack. No overlapping M5 jobs.

10:21 local. e414303 reserve PASSED 8/8 dev screen, c760a58 docs and
holdout prompts frozen. Repeated archive delta zero. 22 top-1 changes
across replays. No functional claims. CPU only PID 56000 session 95287
running sequential fresh --greedy 12 references hold_sv, hold_tool,
hold_code (.stream-lab/$key-run.log), 70M KB start guard. Poll before
any new measurement, may take multiple ticks. Functions helper load("refs").
Uncommitted tools/m5_stream_suffix.py and bench/check_m5_protection.py
add forced_top1 tracking to first EOS=2 or 12 steps and check reference
embeddings, saved top1, prompt counts. Smoke test old reports passed.
When refs done run bench/test_m5_stream_suffix.py then use load('batch')
replacing foreach list with 'hold_sv','hold_tool','hold_code' ONLY.
Audit --reserve all three. Retokenize bench/m5_stream_holdout.json via
venv-mistral-common Tekkenizer + plan header tokens + body (bos=False,
eos=False) + [4], compare ids.txt, decode original before EOS. Expected
235, {"name":"lookup","id":714}, items[-1]. No actual tool calls.
Document, commit after verification. No GPU or repacking.

10:29 local. Reference PID 56000 session 95287 still running, hold_sv
done, hold_tool in progress, hold_code pending. New bench/check_m5_holdout.py
verified all input ids via tokenizer and control ids. PID 53696 session
38893 WAITING on 56000, automatically runs unit tests and load('holdbatch')
only if all 3 references finished, then check_m5_holdout.py. Poll BOTH,
avoid duplicate jobs. First trace starts THINK and lacks EOS within 12:
distinguish prefix from actual answer. No complete-answer claims. After
these replays plan longer natural EOS traces on CPU one at a time with
per-token pause/free RAM guard, stop at EOS. Consider bounded caching
for speed. No changes to originals, no GPU.

Both sessions 95287 and 38893 collected exit 0. Unit tests passed,
36/36 prefix predictions identical. No complete answers yet. User asks
about language coverage. Next use paired translations for identical
tasks across languages including English prose, separate from functional
EOS validation. Avoid conflating task and language. No jobs running.

10:41 local. 38c9bf7 frozen matched fare screen EN SV DE FR ES ZH JA AR.
CPU sequential prefill refs session 80587 PID 33664 for seven new
translations, reusing hold_sv prefill. Session 57782 PID 13640 WAITS
then runs unit and eight --prompt-only reserve replays plus audit. Poll
both before new work. Helpers load("fareRef"), load("fareBatch"). Logs
.stream-lab/fare_*-run.log and *-reserve.log. Uncommitted suffix and
audit changes passed legacy archive/hold_sv smoke, verify all eight via
py -3.13 -B bench/check_m5_protection.py --reserve fare_sv fare_en fare_zh fare_ar fare_de fare_fr fare_es fare_ja
then document and commit reports and code. Check paired SV prompt
against prior SV, generation excluded. No functional claims. Next
natural EOS traces separate task, no GPU or repack.

10:50 local. 80587 and 57782 still live, EN ZH AR DE prefill
complete, FR ongoing. No additional inference scheduled beyond fare.
Drafted tools/m5_stream_answer.py for bounded natural EOS reference
with keep_weights (dense only), frozen prompt and per-field first 12
step verification, pause flag, free physical 70 GiB initial / 20 GiB
during and 10 GiB disk guard. Syntax, guards, hashes, field presence
and negative drift tests passed using lightweight stubs. Real run TBD.
After paired results review, run code first if worthwhile (CPU guard,
no concurrent work, & $python -B -u tools/m5_stream_answer.py code).
Require complete.json and verify EOS/truncation separately. Never
publish internal reasoning. No GPU or repacking.

11:01 local. 80587 and 57782 collected success. f4d72a0 rejects reserve
on paired FR +2.9516% ES +0.5377%, 6/8 pass. SV prompt exact. User
notified. CPU PID 33796 session 71355 running predictor locality on
eight existing traces (helper locBatch). 4 unit tests pass. Poll then
inspect bench/m5_stream_fare_locality.json, verify baseline reproduction
and summarize exposed vs unexposed net and absolute NLL, commit
tools/m5_stream_suffix.py bench/test_m5_stream_suffix.py
bench/check_m5_locality.py + report and docs. Exposure is association,
not isolated causal effect. Draft answer script remains separate.
Prioritize reducing codec error independent of test labels. No promotion,
GPU or repack. Consider signed error correction with spare ~1% byte
budget, verify on calibration first then fresh prompts.

11:12 local. 71355 and 9237 done exit 0. d074727 exposure audited,
then fixed-budget restoration calibration and 3 unit tests passed.
Read bench/m5_stream_suffix.md tail. No jobs running. Next integrate
restore-weighted in suffix using tools/m5_stream_restore.py as reference.
Keep reserve baseline controls unchanged, add new format and its own
mask from sensitivity_touch; calibration .stream-lab/calibration only
for hidden importance. Hash check against bench/m5_stream_restore_calibration.json
and assert exact baseline match. Replay all 8 fare first, no tuning.
No GPU or repack. tools/m5_stream_answer.py draft separate.

11:21 local. CPU PID 29984 session 13221 sequential restore-weighted
8 paired prompt tests (load("restoreBatch")), check_m5_restore.py
requires every prior control and locality unchanged. SV pass -1.5055%,
KL .0013756. Poll before starting anything else, then py -3.13 -B
bench/check_m5_restore.py; rerun & $python -B bench/test_m5_stream_suffix.py
(new test_restore_dispatch added after initial four passed). Document
and commit tools/m5_stream_suffix.py bench/check_m5_restore.py
bench/test_m5_stream_suffix.py bench/m5_stream_restore_fare_*.json and
bench/m5_stream_suffix.md. Answer script separate. If quality fails
don't optimize to translation labels, use calibration to investigate
per-expert error and compare less aggressive precision choices.
No GPU, no repack.

11:32 local. 13221 and 83349 collected successfully. bc6cf10 fixed
restore rejects DE +0.7098 FR +2.7000 (6/8), controls exact, 5 tests.
Per-expert dynamic allocation at identical bytes rejected on transfer
calchat 12.307 -> 12.765 vs fit 881.79 -> 665.19. 4 codec tests pass.
No jobs. Read docs tail. Next isolate first vs second matrix perturbation
and measure output error per matrix across both calibration sets before
changing precision policy again. Consider activation sensitivity through
squared ReLU for W1. Preserve original gates, avoid tailoring to matched
test labels. tools/m5_stream_answer.py remains draft. No GPU or repack.

11:42 local. Matrix isolation 1124e2c W1-only squared error 3.64x
and 4.62x W2-only on calibration/calchat. 3eae6a0 output_gain smooth
derivative and downstream column energy improves both errors (607.03
and 11.77 at fixed bytes). Autograd verified. Sessions 60938 and 22207
collected. CPU PID 3340 session 48760 now running 8 paired replays
(load("propBatch")), 5 suffix tests passed. Poll then audit py -3.13
-B bench/check_m5_restore.py --tag propagated and old default. Document
commit tools/m5_stream_suffix.py bench/check_m5_restore.py
bench/m5_stream_propagated_fare_*.json bench/m5_stream_suffix.md.
Draft answer script separate. No GPU or repacking. Require new task
and full functional answers before promoting. No fitting on test labels.

11:51 local. Session 48760 done, 6ece50d rejects propagated 5/8
DE FR JA. No more local-error tuning. CPU reference code to EOS (192
limit) running 77593 PID 16936 child 57176, log .stream-lab/answer_code.log,
helper load('answer'). Session 54238 PID 56804 waits for reference
then replays frozen reserve controls and audits through EOS using
venv-mistral-common bench/check_m5_answer.py code (load('answerReplay')).
Poll both. Raw internal tokens stay in ignored .stream-lab only. New
uncommitted tools/m5_stream_answer.py bench/check_m5_answer.py synthetic
checks passed. Once verified commit with compact answer summary and docs.
A mismatch only implies divergence, not incorrect final answer.
If successful continue tool then sv, one at a time with guards. Failed
PPL still blocks promotion. No GPU or repacking.

12:00 local. 77593 and 54238 exited 0. 39bfcac actual full Python
answer correct 20/20 through EOS for reserve, 9 compressed calls across
5 predictor positions. Three tests passed. CPU PID 10396 session 58962
running sequential tool -> sv references + suffix + tokenizer audits
(helper load("answerPair")), guard/pause, logs .stream-lab/answer_tool.log
and answer_sv.log and *-replay.log. Poll before starting more. Commit
compact bench/m5_stream_answer_{tool,sv}.json with docs after verifying.
No raw generated traces in git. If mismatch, correctness unknown.
No GPU or repack. Existing PPL failures still block promotion.

12:10 local. e72ee06 JSON correct through all 53 steps, independent
audit reproduced, 15 compressed expert calls in 10 positions. No tool
execution. Session 58962 PID 10396 now on Swedish CPU natural EOS.
Queued session 98056 PID 53936 waits for 10396 then runs new
tools/m5_stream_entropy.py on same 32 experts (load('entropy')).
Light signed zero and conditional histogram synthetic passed. Poll
BOTH. Verify SV summary and document. Check entropy estimate vs actual
zlib bytes and target, retain signed zero, no general entropy bounds.
Commit verified reports + code separately. No GPU or repack.

12:21 local. Both old sessions done exit 0. 48e856c Swedish reference
correct, reserve diverges at token 40/51, result unknown. Entropy probe
zlib 2.53%, ideal conditioned 5.11% vs 15% goal, only for this model.
CPU PID 2244 session 96326 active tools/m5_stream_free.py (uncommitted)
log .stream-lab/free_sv.log, helper free. Full reserve hybrid free-run
checks through divergence then follows its own predictions. No raw text
or tokens persisted. Compare visible_tokens_equal at EOS with verified
correct reference. If false, do not claim incorrect answer. Commit
verified result and docs. No GPU or repacking. Next consider testing
different data/format not optimizing matched prompt labels.

12:31 local. 96326 exit 0. cfc2152 Swedish reserve free-run 52
steps, original 51. Visible tokens identical, correct 235. Full greedy
divergence still real. 11 active compressed experts. User notified.
New CPU PID 29172 session 47070 (load("pairFare")) running paired
independent reference and hybrid free decoding FR then ES then EN
on same task. Logs .stream-lab/free_fare_{fr,es,en}.log; poll before
other measurement. Allow several ticks. New tools/m5_stream_free_fare.py
negative tokenizer probe passed, prefill exact required, compare visible
results only. Commit after verification. Guard 70 GiB initial per model
20 GiB per step, 192 steps. No raw internal output saved. Same task,
not generalization. Existing PPL failures still block promotion.

12:40 local. IMPORTANT Robin asked about GPU at 12:33 and was told
it stays free for the next few hours and he gets notice BEFORE any
GPU work. Continue CPU only with CUDA disabled. Session 47070 PID
29172 still on French reference (40+ steps), ES/EN queued. No duplicate
jobs. Added bench/check_m5_free_fare.py, positive and six negative
synthetic probes passed. As each report finishes run py -3.13 -B
bench/check_m5_free_fare.py fare_fr (then fare_es fare_en as available).
No raw text saved. Check free RAM before jobs, respect exit 75 guards.

12:50 local. Session 47070 PID 29172 still running, FR reference
52 steps, hybrid 40+ then ES EN in queue. CPU only. Verify each using
py -3.13 -B bench/check_m5_free_fare.py fare_fr etc before committing
compact reports and free_fare tools. 60b9565 independent dispatch
task frozen, tokenizer roundtrips all 16 fare + dispatch cases and
distinct digests. No dispatch inference until current jobs finish.
Next extend check_m5_protection.py paired dict to include dispatch
then adapt fareRef and fareBatch helpers including dispatch_sv.
Respect GPU promise, no GPU use or full repack.

13:00 local. CPU only. 44d043f French free run audited, original and
hybrid both correct 235, all 52 steps matched despite +2.9516% prompt
PPL. Session 47070 PID 29172 now ES then EN. Verify new reports via
py -3.13 -B bench/check_m5_free_fare.py fare_fr fare_es fare_en and
commit compact summaries/docs. 777822e paired audit extended. Session
79568 PID 61592 WAITING on 29172 (load("dispatchQueued")), runs audit
then guarded sequential dispatch reference + replay + audit for each
of 8 languages, logs .stream-lab/dispatch_*-{run,reserve}.log. No
duplicates. Poll both. GPU reserved for user, no use without prior
notice. No repack.

13:10 local. CPU only GPU reserved for user. Session 47070 PID
29172 current ES reference 48 done hybrid 20+ then EN. Session 79568
PID 61592 remains queued for dispatch after free runs. No duplicates.
0350ad9 bench/report_m5_paired.py --fare-only independently checked
594 labels pooled +0.0242%, masks FR ES failures, 14/24 compressed
experts used for body prediction. Once dispatch finishes run without
--fare-only to produce bench/m5_stream_paired_summary.json and commit
with audited reports. Check ES/EN and document as available.

13:20 local. CPU only GPU reserved for user. c0dcdd3 ES both correct
235 all 48 steps agree. 47070 PID 29172 now EN, 79568 PID 61592 queued
dispatch. Check EN with bench/check_m5_free_fare.py fare_en then commit.
Extended report_m5_paired.py verifies both calibration hashes and hits.
All 293 fare compressed body calls seen in calibration, negative drift
check passed. After all dispatch replays run py -3.13 -B
bench/report_m5_paired.py (writes summary once). No overlap, no repack.

13:30 local. English reference finished 38 steps, hybrid 20+ (47070
PID 29172), dispatch still queued (79568 PID 61592). CPU only. New
bench/test_m5_paired.py passes. Audit rejects repeated IDs per position,
noninteger counts and impossible shared EOS difference. Rechecked
archive, holdouts, eight fare and free FR/ES. Next collect EN audit
and document then paired summary when dispatch done. No GPU or repack.

13:40 local. Session 47070 collected exit 0. a9a3d5f EN 38 identical
steps, full arithmetic answers all correct across 4 languages, 3/4
exact paths. Session 79568 PID 61592 running dispatch 8 languages CPU
only EN audited +0.2641% KL .0007008 first token matched, SV active.
Wait for remaining runs then py -3.13 -B bench/report_m5_paired.py
and commit paired summary with 8 reports/docs. GPU reserved for user,
no GPU without notice. No full repack. Existing likelihood failures
remain. Do not equate prompt-only checks with verified answers.

13:51 local. Session 79568 PID 61592 running dispatch 4/8 audited:
EN SV AR pass ZH +0.5297% fails. DE active. When complete run
py -3.13 -B bench/report_m5_paired.py once and document + commit.
New separate earlier-layer route probe tools/m5_stream_next_router.py
syntax and f1..4 geometry verified (85 positions 63 selected calls).
Session 3512 PID 38976 waits on 61592 then runs guarded CPU test
(load("nextRouter")), log .stream-lab/next-router.log. Compare only
65->67, frequency ranks 9..32 selected from independent meng layer65,
not the reserve plan at 67. Verify active coverage, archive drift,
lossless and observed router changes before committing. GPU reserved,
no GPU without notice, no repack. No concurrent measurements.

14:00 local. Session 79568 PID 61592 6/8 dispatch audited. DE
+1.1735% fails, FR +0.0491% passes, ES active then JA. Session
3512 PID 38976 waiting; added normalized routing total variation
and top-10 margin bound to next_router before launch. Two one-thread
synthetic tests pass (bench/test_m5_next_router.py). Collect both
sessions, audit outputs, commit grouped docs/report changes as planned.
GPU reserved for user CPU only, no repack.

14:11 local. 79568 and 3512 done exit 0. 8ce2d59 dispatch fails
DE ZH JA, 11/16 prompt cases pass across tasks, all first tokens match.
a2c33c1 sublayer 65 rank 9..32 perturbation 35 exposed/85, two top-10
membership changes at 67, 13 order or membership changes, no archive
router drift. New CPU PID 55056 session 99322 helper tailRun measures
output KL/PPL with dynamic vs counterfactual original membership using
perturbed scores, fresh matched reference. Inspect .stream-lab/router-tail.log,
poll, verify controls and commit tools/m5_stream_next_router.py,
tools/m5_stream_router_tail.py + report and docs after validation.
GPU reserved for user CPU only, no repack. Report membership changes
separately from rank-only changes and final token changes.

14:21 local. Session 99322 done success. 65addda 65->head dynamic
+0.6519% PPL, fixed original 67 membership +1.2718%, 0 top1 changes.
Archive drift measured separately. No reason to lock membership.
Session 70970 PID 51672 active CPU only, helper twoRun,
.stream-lab/two-layers.log. 2x2 test current reference vs only65
frequency vs only67 reserve vs both. Collect and verify per-prompt
weighted losses, KL and interaction. Only65 must match prior tail
exactly. Commit tools/m5_stream_two_layers.py, tools/m5_stream_router_tail.py
(store-aware routed control), bench/m5_stream_two_layers.json and docs.
GPU reserved for user. No repack. Consider studying lower compression
as a diagnostic, keep original promotion gates.

14:28 local. USER EXPLICITLY RELEASED GPU at 14:26, prior reservation
ended. GPU work now permitted as needed under shared lock, memory and
interactive checks, one at a time. 70970 done, combined PPL +0.6859%
fail, no promotion or full E2E. Session 67980 done, guarded 5090 decoder
exact vs CPU codec 150994944/150994944. Lock freed, no jobs active.
Next: GPU numerical verification of expert computation on real saved
activation slices (original vs CPU-decoded vs CUDA-decoded). Keep CPU
as reference, only diagnostics until quality passes. No full repack.
Shared lock and preflight example bench/run_m5_cuda_unpack.ps1.

14:30 local. Owner reauthorized GPU 14:26. Session 15095 ended 0,
lock released. CUDA real inputs verification 16 prompts 20 distinct
compressed experts 588 calls 451584 output values bit-exact across
decoder paths, CPU-GPU arithmetic differences tiny vs 24.014% local
codec error. No jobs active. Next investigate per-expert tails on
independent calibration, try channel-aware quantization or a quality
first rate sweep as diagnostic, no weakening 15% gate. Shared GPU
lock via bench/run_m5_cuda_unpack.ps1. No E2E or repack until quality.

14:42 local. Session 84991 completed. 2d67327 freezes block moment
dictionary selection using calibration only at same 86,111,759 bytes.
Routed squared error 1088 -> 649 and 19.17 -> 11.64, 22/22 and 10/11
experts improved. Two direct projection tests and 5 suffix tests pass.
Session 66118 PID 56104 now running sequential CPU momentBatch on 16
prompts. Check .stream-lab/*-moments.log and poll before more measurements.
After completion run py -3.13 -B bench/check_m5_restore.py --tag moments
and commit bench/m5_stream_moments_{fare,dispatch}_*.json plus
tools/m5_stream_suffix.py bench/check_m5_restore.py and docs. No E2E,
no full repack. GPU allowed again under shared lock but CPU first.

14:50 local. Session 66118 PID 56104 still active (13/16,
dispatch FR/ES/JA remaining). Audit now verifies reference NLL and
body + template totals. New bench/report_m5_moments.py tested fare
only via import. After polling run py -3.13 -B bench/report_m5_moments.py
once to audit both and write bench/m5_stream_moments_summary.json.
Fare mean KL .002476 -> .001244 (8/8 lower), top choices changed 11
-> 5, fails AR +0.86%. Dispatch SV +0.5143% fails. No promotion.
Commit tools/m5_stream_suffix.py bench/check_m5_restore.py
bench/report_m5_moments.py and 16 + summary JSONs and docs. Next
check natural expert arithmetic with moments on GPU via guarded
bench/run_m5_cuda_unpack.ps1 extension, equal-byte comparison. Avoid
duplicate tests. GPU permitted. No full model repack.

15:01 local. 66118 and 66260 complete. 396db51 moments 13/16,
mean KL -39.38%, lower KL in all 16. Fails fare AR +0.86%, dispatch
SV +0.5143 JA +0.7746. 6d2503d GPU control matched, 588 calls local
error 24.014 -> 16.039%, lock released. CPU session 55221 PID 48256
load("momentDev") running hold_code hold_tool hold_sv archive queue_chat
sv queue_plain ferry code tools routes. Inspect logs, poll. Uncommitted
bench/check_m5_restore.py extended for these, archive generation not
gated, hold checks 12 prefix steps. If audit fails inspect baseline,
resume remaining cases only. Commit after verifying. No full repack,
no E2E until quality holds. GPU allowed under lock and guards.

15:14 CET — 7d63b39 8/11 regression screens passed. 4f5680a complete
moments answer audit passed controls and prefix identity. Code and mock
tool exact to EOS, Swedish first differs at 39 (zero-based). Running
CPU only, session 78529 parent 59116 below normal, tools/m5_stream_free.py
--moments (uncommitted) via venv-train, 2 threads, GPU disabled,
70/20 GiB guards. Do not duplicate. Check bench/m5_stream_moments_free_sv.json
and session exit. If visible equal, validated against correct original 235.
Otherwise verify visible text independently. Document and commit script
and result after audit. Continue with calibration-only block dictionary
optimization before fresh holdouts. No full repack or E2E, gates still fail.

15:23 CET — c26e458 verified free Swedish 235 same visible result after
52 steps (reference 51), sessions 78529 and 28109 exited zero. 450c698
coordinate sweep calibration and exhaustive scalar test passed. Running
CPU only below normal session 33166 parent 57100 via load("sweepSuite"),
16 multilingual paired cases with verified SHA and control per case.
fare_en passed. Check for completion, py -3.13 -B bench/check_m5_restore.py
--tag sweep then compare against moments; commit bench/m5_stream_sweep_{fare,dispatch}_*.json
plus tools/m5_stream_suffix.py and bench/check_m5_restore.py after audit.
No tuning on evaluation labels. Do not duplicate. Full pack and E2E blocked.

15:33 CET — 53600ed locked GPU audit complete (5797 released lock):
sweep relative expert error 13.58%, decode exact. 5b6341e paired sweep
16/16 pass (session 33166 done). KL 0.00095152, max PPL +0.2864%.
Not a fresh test. Session 64438 PID 62076 running CPU regression
load("sweepDev") in order hold_code hold_tool hold_sv queue_chat sv
queue_plain ferry code tools routes archive. Check exit, audit with
py -3.13 -B bench/check_m5_restore.py --tag sweep followed by those keys.
py -3.13 -B bench/report_m5_prefixes.py --tag sweep when 3 short runs
are complete. Commit metrics, no raw holdout traces. Then extend
bench/check_m5_moments_answer.py and tools/m5_stream_free.py for sweep
full answers, then fresh independent holdouts, no full repack yet.

15:43 CET — 5f249f6 sweep regression 9/11 passed. 64438 exited 0.
Swedish narrative +0.6275% PPL, ferry first prediction differs. 7044fb2
froze new transfer panel and answer targets before evaluation.
Session 27795 parent 50556 CPU answer replays load("sweepAnswers"),
bench/check_m5_moments_answer.py --tag sweep; old 3 reports reproduced.
Session 29870 parent 70260 waits for 50556 then checks sv audit file
before load("transferRun") CPU 2 threads below normal, one case at a time,
8 frozen tasks, release prefill then paired reserve and sweep reports.
Do not duplicate. Inspect results and check_m5_restore.py transfer identity
checks. Commit verified metrics and audit changes. If answer divergence,
adapt tools/m5_stream_free.py for sweep and run independently AFTER transfer
batch, no concurrent heavy CPU jobs. No raw predictions in commits.
No repack/E2E. No GPU job active here. Watch pause flags.

15:51 CET — 27795 done. 67901c8 exact code and tool through EOS,
Swedish first divergence at 39. Rechecked 6 answer audits. 29870 exited
on incompatible selection: reserve requires NO calibration flag. Fixed
load("transferRun") so only sweep gets calibration. Session 14892 parent
61844 now running serial CPU transfer panel, reused English prefill,
transfer_en passed audit. Session 90908 parent 68644 waits for 61844
and 8 paired audits then runs load("sweepFree") (tools/m5_stream_free.py
--sweep; 70 GiB initial and 20 GiB per step, 2 CPU threads). Check both
sessions before new work, do not duplicate. Pending bench/check_m5_restore.py
identity checks and tools/m5_stream_free.py change. Commit after validation.
Inspect paired aggregate and prepare fresh functional reference answers
after free run. No full model repack or E2E. No GPU job launched here.

16:01 CET — serial transfer session 14892 running, first 4 screens
pass, Spanish reference underway. 90908 still waiting to run free SV.
No new heavy runs. Added bench/report_m5_transfer.py to run ONCE when
all 8 paired reports ready (exclusive output), verify and commit along
with paired reports. Extended controls verified on 4 new cases, prior
16-case summaries reproduced for moments and sweep, 3 paired tests and
3 old free audits passed. tools/m5_stream_free_fare.py extended to
generate sweep and reference answers on transfer prompts, exact target
checks tested with 8 tokenizer roundtrips and a negative. When BOTH
sessions 14892 and 90908 completed successfully, audit Swedish free
answer and run load("transferFree") via eval(load("run")) only if idle
with ample RAM. Guarded serial CPU only, one prompt at a time, original
then independent sweep, check_m5_free_fare.py, no raw answers. Commit
tools/m5_stream_free.py and tools/m5_stream_free_fare.py after validation.
No fresh GPU needed. No repack. No publication.

16:11 CET — 14892 exit 0. 37dc148 committed 8 new transfer pairs:
7/8 sweep pass vs 6/8 reserve, Chinese +0.9294%, first predictions all
match. 11/24 distinct experts in body. Session 90908 PID 68644 now
running sweep free Swedish (NOT done yet). Session 97290 PID 59528 waits
for 68644 and bench/m5_stream_sweep_free_sv.json then runs load("isolateRun")
for zh/en/ja (all fixtures with only two distinct compressed calls), new
tools/m5_stream_isolate.py, perturb each predictor alone vs joint,
verify frozen original and both policies and check causal prefix.
Collect both sessions. Commit after audit. After 97290 done check memory
and CPU then launch load("transferFree") via eval(load("run")).
No simultaneous heavy runs. No change to GPU, originals or services.
No E2E or repack. No fitting using evaluation outcomes.

16:22 CET — session 90908 and 97290 both exit 0. 0c39014 free Swedish
visible 235 verified; isolated contributions committed. Both Chinese
calls use 420 (+0.52733 joint, +0.22859 unexposed). Opposite sign on
English, no manual expert exceptions. Session 11390 PID 50764 active
CPU load("transferFree") order zh en sv de fr es ja ar. Logs .stream-lab/free_transfer_LANG.log,
2 threads guard 70/20GiB, independent original and sweep then audit.
No duplicates, check progress every tick, commit compact results after
bench/check_m5_free_fare.py transfer_LANG validation, include modified
tools/m5_stream_free_fare.py once tested. While running consider offline
analysis of calibration-only policy selection with new unseen validation,
avoid heavy simultaneous jobs. No E2E/repack or publication.

16:31 CET — 11390 PID 50764 still active, zh reference 53 steps,
hybrid started. Do not duplicate. No concurrent heavy jobs. 548c17c
adds calibration-only swept residual block restoration module and
4 passing CPU tests including miniature MSP1 bitwise round trip.
No real model measurements for this new variant yet. Next: prepare
calibration runner using tools/m5_stream_moments.py run baseline
sweep SHA and exact routed error verification, encode via
tools/m5_stream_sweep_restore.restore(blob,packed,original,grams,gain,e),
grams from moments(x.numpy()), moments(hidden.numpy()), gain from
codec.output_gain(pre,original[1],model.clamp). Check BOTH calibration
and calchat against sweep before any further testing. Run only after
active heavy job finishes or between serial cases without duplication.
Mixed record needs separate CUDA support. Still no repack/E2E.

16:41 CET — fff3e38 Chinese sweep and original free generation correct
and equal 53 steps through EOS. Prompt failure remains. 11390 PID 50764
serial free transfer tasks now English; check logs and completed results
with py -3.13 -B bench/check_m5_free_fare.py transfer_LANG.
New session 48119 PID 53460 WAITING on 50764, requires transfer_ar
report then runs load("mixedCal") guarded CPU tools/m5_stream_moments.py
--mode mixed and bench/check_m5_mixed.py. Do not duplicate. Changes
pending until real run. Passed moment, sweep and restoration small tests,
synthetic decision check and 3 negative controls. Only consider mixed
downstream evaluation if both combined errors lower than sweep. No
GPU, full repack, E2E or publication. Next light work: validate compact
transfer reports as completed, design CPU/CUDA mixed layout diagnostics
without changing active decoder. Watch for pause.

16:50 CET — 11390 active parent 50764, EN reference at least 60 steps
and using two CPU threads, no error. 48119 parent 53460 waiting as
planned. No duplicate. Synthetic CPU rank index in tools/m5_stream_rank.py
validated all 196608 block offsets plus edge cases, 3 tests pass.
Transient prefix index costs 12 KiB/expert. CPU only, active decoder
unchanged. Check free_transfer_en.log, audit completed cases; pending
mixed runner changes require real data as noted above. Avoid concurrent
heavy tests. Keep GPU free, no E2E or repack.

17:00 CET — 11390 active EN reference reached 130 steps (192 cap),
48119 still queued after all transfer cases. No duplicate. Independent
MixedView CPU reader validated 768 synthetic reads bitwise, plus
3 rank and 4 restoration tests passed. Mixed calibration will cross-check
block access automatically. Pending tools/m5_stream_moments.py and
bench/check_m5_mixed.py until guarded real run. Keep foreground safe,
no heavy work in parallel, no GPU use pending quality. Next verify
completed free reports and assess reference truncation separately if any.

17:10 CET — 11390 active EN reference reached EOS at 170 steps and
hybrid at 20+, with only ZH finished so far. 48119 queued, no duplicate.
New py -3.13 -B bench/report_m5_transfer_answers.py verifies compact
paired outcomes, 2 tests passed and confirmed Chinese pass vs prompt
failure. Use --save ONCE after all eight reports exist. No additional
heavy work, GPU, E2E or repack. Commit subsequent free reports after
audit. Mixed calibration pending parent 50764 completion.

17:20 CET — serial session 11390 active EN hybrid 110+ steps. ZH
still only complete report, re-audited. 48119 queued as before. New
m5_stream_records.py local content-addressed cache under .stream-lab/mixed
passes 3 CPU tests including corrupt records and repeat writes. Pending
mixed runner saves 24 records only after both errors improve, so later
suffix runs can read verified encoded bytes without refitting. Use
m5_stream_records.read(row) then codec.decode(blob,67,e) for future
mixed replay only after real calibration and audit. No derived weights
in Git. No other heavy jobs or GPU. Continue validating completed reports.

17:30 CET — 7536540 English free verification: 170/170 through EOS,
12 active experts, both answers correct. ZH also exact. Session 11390
now on transfer_sv reference, parent 50764. 48119 waits for batch.
Mixed gate tests passed for strict improvement on both traces, ties,
duplicate digests, invalid counts and missing records. Audit committed,
runner tools/m5_stream_moments.py pending real calibration. No overlapping
heavy runs. Continue audits of completed free generation using
bench/report_m5_transfer_answers.py, save only when all eight finish.
No full pack, no publication, no E2E.

17:40 CET — 11390 active SV reference at least 90 steps. EN/ZH audited.
48119 queued, no other heavy work. New sweep routing census on actual
dumps: non-archive fixtures 33 unique prompts 2717 calls cover 21/24
experts. Archive alone supplies two calls each for 48/376/439. Cross-
checked 588 calls vs CUDA. Plan additional blind coverage across diverse
inputs after ongoing batch; avoid fitting to the tests. Mixed runner
changes pending calibration. No E2E/repack or publication.

17:50 CET — 11390 active SV hybrid 60+, EN and ZH verified; 48119
queued unchanged. Frozen breadth panel (8 new prompts, 1196 positions)
tokenizer verified twice, distinct from calibration and previous tasks.
Extended paired checks, previous transfer_summary reproduced exactly.
No reference runs for breadth yet. After current jobs, use the same
guarded serial reference and replay logic as load("transferRun") with
transfer_ replaced by breadth_, then summarize coverage separately.
No E2E, full pack, parallel heavy runs or publication.

18:00 CET — f4c8186 SV transfer free verified correct, reference 93 vs
hybrid 84 steps, first divergence index 2, same visible tokens. Session
11390 PID 50764 now DE. 48119 PID 53460 queued mixed calibration.
70912 PID 1484 waits for 53460 then audited mixed file + CPU check before
running load("breadthRun") serial reserve/sweep (independent of mixed
decision) and bench/report_m5_transfer.py --suite breadth. No duplicates.
Verified 40 existing panel results unchanged, transfer census 85 calls.
Pending real mixed calibration runner tools/m5_stream_moments.py.
No GPU, full repack, E2E or publication.

18:10 CET — DE reference 100+ steps, 11390 active; 48119, 70912 queued
unchanged. Three of eight paired answers verified, no new complete case.
Shared mixed gate binds plan and sweep SHA. Cached mixed candidates wired
into suffix replay, 4 gate and 6 suffix tests passed (synthetic only).
Real mixed calibration pending tools/m5_stream_moments.py. Before
downstream mixed work check improved_both AND audit; extend
bench/check_m5_restore.py to accept mixed and paired validation. No
heavy concurrent tests, publication, E2E or repack.

18:20 CET — DE hybrid 50+ steps. 11390 active, 48119 and 70912 queued
as before. Added mixed report and per-case gate. Verified 32 prior
language reports and 14 development reports, recovered known regression
and recovery and checked 3 invalid inputs. No mixed model results yet.
bench/report_m5_mixed.py expects reserve, sweep and (only after both
calibration errors improve) mixed reports for fare, dispatch, transfer,
breadth and 7 development prompts. Verify pending tools/m5_stream_moments.py
during queued calibration. No overlapping heavy tests, E2E or repack.

18:30 CET — 0df718c verified German simulated tool status lookup,
reference 111 vs hybrid 112 steps, first divergence at index 98. Exact
visible JSON correct both, no external action. 4/8 transfer answers
complete with equal visible targets; 2/4 identical through EOS. French
reference 10+ steps now active (11390). Sessions 48119, 70912 waiting
in sequence, no duplicate. Mixed calibration pending. No new GPU work,
E2E, full model repack or publication.

18:40 CET — FR reference 70 steps, 11390 active; 48119 and 70912 queued.
One small idle-priority CPU check on first active expert 316 used real
calibration, frozen sweep digest matched. Every randomized mixed block
read matched dense CPU decode (6291456 values). No quality measurement.
Check bench/m5_stream_mixed_view.json sha256 against mixed_calibration
records["316"]["mixed"] when full pilot calibration completes. No more
copies of that read test needed. Continue answer audits. No E2E,
publication or full pack.

18:51 CET — French 70/70 exact correct, 5/8 verified, 11390 moving
to ES. 48119 and 70912 queued. Built separate mixed decoder in ignored
.stream-lab via build-mixed.cmd; locked synthetic correctness run
bench/run_m5_cuda_unpack.ps1 -Mode mixed passed 18874368 values,
2 negatives, sampled 1519 MiB total, GPU lock released. No mixed
model test before real calibration succeeds. Compare digest of 316
to bench/m5_stream_mixed_view.json. No repack, E2E or publication.

19:01 CET — ES reference 64 steps, 11390 active; 48119 and 70912 queued.
2db06c1 new direct CUDA GEMV correctness preflight with shared unpack8.
Build .stream-lab/build-gemv.cmd; locked -Mode gemv passed synthetic
14592 exact products, float relative L2 max 2.15e-7. GPU lock released.
No model data tested on mixed GPU. When real mixed calibration approved
and audited, check 316 digest, then test direct projection vs dense CPU
on real routed inputs under lock. No E2E, full pack or publication.

19:10 CET — 6/8 visible responses correct and equal; ES exact through
64 steps, JA active. 11390,48119,70912 unchanged. Prepared (uncommitted)
bench/check_m5_cuda_direct.py and -Mode direct in bench/run_m5_cuda_unpack.ps1.
CPU mocked matrix checks exact plus negative W1/W2 passed. Real run only
after mixed_calibration audit passed, GPU idle under lock. Compares 588
paired calls with CPU activation between direct GPU projections, separately
isolates W2 and chained quantization. No end-to-end performance claim.
Do not start concurrent CPU trials, repack or publish.

19:21 CET 2026-12-24 — d61a9bb direct CUDA replay instrumentation committed.
Three CPU unit tests pass including FP8 boundary crossing. Real mixed GPU replay
still gated on audited calibration. Transfer answers 6/8 completed, 6 correct
and visible-identical, 4 exact to EOS. JA reference 56 steps, paired run
pending completion. Jobs 50764 -> 53460 -> 1484 active/queued, no duplicate.

19:30 CET 2026-12-24 — 1bd2bca Japanese paired free answer audited, both
correct and identical through EOS (56 steps). 7/8 visible equal and correct,
5/7 exact. Arabic running, 50764 -> 53460 -> 1484 unchanged. 27bfd1d adds
two passing report tests against 3147 frozen positions including Swedish
development regression. No new GPU job until calibration audit.

19:40 CET 2026-12-24 — Arabic reference still active (PID 66636, 70+
steps), then hybrid, calibration and breadth serially. fec2114 checks top-10
route shape, integer IDs, bounds and duplicates before counting coverage.
Two unit tests pass and all eight transfer cases reproduce saved report
exactly. No new GPU job or changes to pending calibration.

19:50 CET 2026-12-24 — Arabic reference 150+ of 192 allowed steps, active.
Keep truncation distinct from scored answers. No duplicate job. Added
bench/report_m5_cuda_direct.py for paired relative L2 and case regressions
against sweep. Two tests pass on 588 prior calls with simulated direct rows.
Run py -3.13 -B bench/report_m5_cuda_direct.py after real direct verification.

20:00 CET 2026-12-24 — Arabic hybrid 60+ steps vs 154 reference.
Re-audited the first 31 sweep controls. Same three quality failures
(transfer_zh, sv, ferry). Remaining eight breadth prompts await references.
Queue 50764 -> 53460 -> 1484 -> 50708 (session 69534, load("mixedBatch")).
Last job waits for breadth summary and CPU availability, then checks mixed
audit, probe 316 digest and both error reductions before any of 39 paired
replays. If rejected, skips replay. Resume missing only, avoid duplicates.

20:10 CET 2026-12-24 — 9c1015b sweep 8/8 correct visible transfer
answers, 5/8 exact, zh prompt still failed. ef77050 mixed calibration
passed both (-46.58%, -21.11% SSE), expert 316 matches, 588 calls direct
GPU under lock complete, L2 vs original 11.225% vs 13.580% sweep, no
fixture worse. No more direct run needed. Sessions 11390/48119 collected.
Breadth EN active 1484 (70912) then mixed 50708 (69534). Check summaries
and commit after audits. No full repack. Next prepare held-out prefixes.

20:24 CET 2026-12-24 USER OVERRIDE GPU ONLY for all feasible tests.
Automation updated. CPU sessions 70912/69534 exited 75 as requested after
DE prefill. Never resume CPU queues. EN/SV pre-migration reserve+sweep
artifacts audited, retain as CPU history (SV +0.8371% failed).
24ec19e CUDA panel is live under GPU lock stream-panel-58576 session 6770.
Run py -3.13 -B bench/report_m5_cuda_panel.py to audit partial results.
If stopped check reason before resuming with load("cuda39") via ps (NOT run).
39 fresh GPU prompt cases. Two verified at 20:23. Commit remaining audited
results. Original GPU NLL can differ from archived CPU, only paired comparisons.
Next port the held-out generation tasks to CUDA, no CPU fallback. Consider
caching CUDA prefix data, and same-device sweep controls before comparing.

20:25 CET 2026-12-24 — Repaired the scheduler prompt encoding, verified GPU
directive in UTF-8. Panel 6770 still active. First seven pass. CUDA free
answers implementation added (syntax checked only, uncommitted pending GPU).
Session 55475 PID 70792 waits for panel PID 58576 to exit, requires 39 reports
and successful metadata audit, then runs load("cudaAnswers") under GPU lock.
No duplicate. Check answer files, real GPU errors and commit after validation.
Tail states independent. Prefix cloned only at divergence. No CPU model jobs.

20:35 CET — 4e85655 all 39 GPU cases audited and committed. 35 pass,
all first predictions equal, 4 PPL failures, mean KL .00055646. No repack.
Session 6770 collected. 55475 code correct 20/20 identical through EOS,
tool and sv still running. After 70792, PID 69068 session 45320 queued
-Mode ablate to diagnose 4 failures via independent one-expert restoration,
rechecking unchanged and mixed controls first. Strictly diagnostic, do
not fit to failures. Check and commit runners and reports when verified.

20:45 CET — 55475 and 45320 complete, collected. 84e8182 validates
code/tool/sv correct identical visible answers; exact 20/69 code/tool,
Swedish first divergence at index 17, 52 vs 48 steps. Restoring expert
234 alone mitigates ES and AR, 442 DE, 40 SV. Diagnostics only, keep
quality and byte gates. No fitting to evaluation cases. New GPU session
24892 owner stream-answers-49940 runs load("transferGpu") free decoding
in eight languages under CUDA lock; checks prefill routing against paired
panel. Verify, then commit extended runner and audited reports. No CPU
tests. Plan GPU calibration-only scoring and fresh holdout before repack.

20:55 CET — 24892 still active, no duplicate. CUDA transfer_sv and
transfer_de both correct and identical to EOS despite their prompt PPL
failures. Added py -3.13 -B bench/report_m5_cuda_answers.py to audit
partial coverage. Use --save once when complete. Verify later fixtures
and commit. Unchanged GPU gates. Still do not repack.

21:05 CET — GPU 24892 active. 4/8 transfer answers verified correct and
visible-equal, ES exact 95 steps and ZH first divergence index 4, 66 vs 54.
Session 59723 PID 11772 waits on 49940 before exclusive CUDA -Mode gain.
New candidate: 24x768 signed bytes W2 output correction, unity-centered
ridge on calibration only, independent calchat check. 87,119,375 bytes.
Script syntax checked only so far. Audit both errors before proceeding.
If either fails, record negative result and do not promote. No CPU reruns.

21:15 CET — 24892 EN reached 110+ steps, 4 completed. 59723 waits
for 49940. New session 77836 PID 63220 waits for gain calibration PID
11772 then py -3.13 -B bench/report_m5_cuda_gain.py (exit 3 rejects)
and guarded gainpanel replay only upon strict improvement on both traces.
Checks matching GPU reference NLL, route counts, active set, byte budget
and gain cache. Scripts syntax checked. Commit only after live validation.

21:25 CET — 6 transfer completions audited. JA correct visible answers,
54 steps each, first divergence 46. EN reference truncated at 192, mixed
correct EOS 189; paired correctness indeterminate. Keep 192 gate unchanged.
GPU serial queue 24892 -> 59723 -> 77836 -> 92564 (PID 46592). Last waits
for PID 63220 and complete transfer panel then -Mode extend ONLY on unfinished
sides to 384, independent diagnostic, 3 GiB bounded invariant dense cache.
No raw answers stored. Commit extension after GPU validation. No duplicate.

21:35 CET — 820b71d French free answer 64 exact steps verified.
7/8 transfer complete, AR active under lock, other sessions still queued.
da3121a freezes 8 distinct confirm tasks, expected answers and verified token
hashes (739 positions), including Swedish/Japanese simulated tools and Python.
Keep sealed until candidate chosen. Use independent GPU pair, unchanged
quality gates and exact stripped targets. Never use confirm data to tune.
21:35:30 CET — 24892 exited 0, collected and summary saved. 8/8 Mixed
correct, 7/7 comparable visible equal, 5 exact, EN reference truncated.
Gain job 59723 now holds lock. 77836 and 92564 still queued.

21:46 CET — 59723/77836/92564 and 32832 collected. d10d65a row gain
rejected (-3.11%, +0.82%), EN extended original correct EOS 203 vs Mixed
189; preserve initial 192-step result. f57338e groupgain passed both CUDA
SSE gates -7.05%, -6.55%, 87113231 bytes total. Session 51676 owner
stream-groupgainpanel-40136 running 39 paired GPU cases. First sv passed.
Check results for regressions and recoveries against Mixed. If interrupted
resume via & bench/run_m5_cuda_unpack.ps1 -Mode groupgainpanel only when free.
Keep confirm sealed. No model CPU tests, no repack.

21:57 CET — 51676 complete. 37/39 pass, FR new regression, ES still fails,
mean KL slightly higher, gates closed. Session 25435 PID 48916 runs
-Mode tritgain (one trit per hidden column, 64 scale bytes + 820 packed
bytes per expert). 32530 PID 67604 waits then checks report_m5_cuda_gain.py
ternary and only runs -Mode tritgainpanel if both errors beat grouped gains.
Verify and commit runner changes after GPU test. If accepted use
py -3.13 -B bench/report_m5_cuda_gainpanel.py --mode tritgain --save
once all cases present. Keep confirmation data sealed. No CPU fallback.

22:05 CET — 25435/32530 collected. ae5d79c tritgain SSE 237.617 / 7.2044,
chat worse than grouped 6.9226, rejected before downstream. No promotion.
GPU session 52980 owner stream-groupanswers-53888 currently checking the
two remaining grouped PPL failures (transfer_fr, transfer_es), then code,
tool, sv. Standalone outputs bench/m5_stream_cuda_groupanswer_*.json,
mixed_* fields denote grouped candidate in those files only. Runner reuses
bounded dense cache and verifies reference steps/score/identity. Commit
runner and diagnostic outputs after audit. Confirm remains sealed.

22:15 CET — 45b4922 grouped-gain FR 64, ES 95 and code 20 identical
steps through EOS, all correct. PPL gate still fails. Tool and Swedish
remain under session 52980 owner 53888. GPU queue 81858 PID 29820 waits
for 53888 then load("joint") joint ridge gain trial (same 512 bytes per
expert, cross-group terms via Gram matrices on CUDA). Requires lower SSE
than grouped on both traces before any paired replay. Syntax checked only.
Verify and commit runner including shared PowerShell mode changes after
results. Final audit py -3.13 -B bench/report_m5_cuda_gainpanel.py --mode
jointgain --save only if all 39 completed. Confirmation still sealed.

22:26 CET — 52980/81858 collected. 3201567 grouped free tool identical
69 steps, Swedish correct visible 52 vs 48, joint ridge rejected on both
traces. b41f91f new calibration-only corpus of 8 languages, 843 positions
separate from all evaluation data. Session 73355 owner 49368 collects
calwide GPU activations. Session 71603 PID 52788 waits then load("wide")
fits W2 grouped gains on original calibration plus 8 new bodies excluding
repeated headers. Equal prior and squared routing weight mass. Same
byte budget, both SSEs must beat grouped before paired replay. Verify
and commit runners/results on completion, including negative attempts.
Use report_m5_cuda_gainpanel.py --mode widegain --save only if 39 done.
No CPU fallback. Confirmation remains sealed.
22:28 CET — 73355 collected, 09f02d0 validated all 24 cached tensors, 843 positions 214 calls covering 18/24 experts. Session 71603 currently calibrating. Prioritize a matched CUDA performance microbenchmark on sample only, no E2E until gates pass.
22:31 CET — 71603 collected. widegain rejected: calibration -16.58%, calchat +2.17%. Next GPU microbenchmark mixed vs native MXFP4 resident kernel, no full E2E or repack. Prioritize multi-layer quality and incremental packing feasibility.

22:37 CET — NIGHT priority until user stops. b146045 / 54a6d45 GPU
resident hot microbenchmark at K=10 MXFP4 41.40 us vs Mixed 55.75 vs
fast Mixed 54.23. See docs. c22d7d4 CUDA weights-only 512-expert pack
and bit-verified readback in 25.08 seconds, 20.35% saved vs ROW2 on disk,
18.24% vs raw GPU. Local files .stream-lab/layer67-weight-v1. Session
84987 PID 62436 owns stream-layerpanel-62436. 39 GPU cases -Mode layerpanel
(current first sv passed). Collect via write_stdin, report via
report_m5_cuda_gainpanel.stats and report_m5_cuda_panel.audit(key,row,
sha256(json.dumps(load("cuda_layerpack")["experts"],sort_keys=True).encode()).hexdigest(),
set(range(512))). Check all original controls vs cuda_panel. Commit real
results even if negative. This baseline does not use group gains, protected
experts or activation fitting. Next benchmark cold rotating MXFP4 vs
packed (rotate 10 experts across >L2 using real 512 packs, build cmd
.stream-lab/build-resident.cmd), then improve full layer via calibration-only
protection/activation weighted restoration and test cross-layer routing.
Preserve 15% disk sample budget, gates. No CPU fallback. Confirmation sealed.

22:40 CET — 84987 still active. First eight cases audited, three fail.
Use py -3.13 -B bench/report_m5_cuda_layerpanel.py --save once 39 exist.
Session 7382 PID 58436 waits on 62436 then runs -Mode rotate. CUDA DLL
compiled .stream-lab/build-rotate.cmd. Matched 10-expert hot, rotating and
recorded indices (843 steps per trial), real 512 weights all GPU-resident,
seeded independent W1/W2 inputs, excludes PCIe and activation. Verify and
commit kernel, harness and reports once run completes. Next improve quality
with GPU activation scoring and calibration-only protected expert subset.
Do not start overlapping GPU work. Keep confirm sealed.

22:50 CET — 84987 and 7382 complete, collected. e641b79 all-compressed
layer failed 31/39; rotating benchmark loses 31.5% for recorded routes.
New 55159 PID 63564 holds GPU -Mode protectedpanel. First sv passed.
Calibration-only 132 protected, 380 mixed, predicted ROW2 saving 15.10%.
Use py -3.13 -B bench/report_m5_cuda_layerpanel.py --protected --save
once 39 present. Its active/calls currently count all routes, add counts for
compressed only. Next improve activation-aware quality and benchmark
alternative: compressed host transfer vs GPU-resident original hot experts,
separate PCIe cost from unpack. No E2E, multi-layer expansion or full repack
of failed candidate. Confirm sealed.

22:59 CET — protectedpanel 55159 31/39 at last audit, improved KL
but many prompt PPL failures. Added compressed-only exposure counts. Use
py -3.13 -B bench/report_m5_cuda_layerpanel.py --protected --save when complete.
Queued 30557 PID 63676 waits for 63564 then CUDA -Mode momentpack full
512 experts using calwide Gram, dictionary selection, coordinate sweep,
sensitivity restoration. 34598 PID 65340 waits for 63676, requires complete
manifest and budget audit then -Mode momentpanel same 132 protected,
380 compressed. GPU code syntax checked, verify on actual run, no duplicates.
Inspect if failures. For partial pack rerun verifies existing payloads.
Report --moment --save only once complete. No CPU model tests. Confirm sealed.

23:10 CET — 7afd4ce protected baseline 19/39, KL .002505 and pooled
+0.351%, momentpack all 512 verified in 32.98s. 30557/55159 collected.
34598 active, rerun report_m5_cuda_layerpanel.py --moment --save once all
39 ready. Session 37137 PID 68124 waits on 65340 then -Mode offload,
timing pinned host-to-GPU copies of cold experts only with and without
both independent projections on a single stream. Excludes protected
expert cost, scheduling logic and dynamic cache; not throughput. Verify
and commit wrapper (includes momentpack, momentpanel, offload) with
results. Next consider route-aware activation scoring and a controlled
two-layer drift diagnostic. No repack of full model. Confirm sealed.

23:21 CET 4099a89. Moment panel 32/39, cold copy+project -9.51%
(see bench/m5_stream_suffix.md). Keep full repack blocked. Running
layeranswers PID 72344 session 53112 code,tool,sv,transfer_sv,transfer_es,
transfer_fr,transfer_de,transfer_ja,transfer_ar,transfer_zh,transfer_en.
Check owner and layeranswer files before retry; commit results after
reference checks. Next prepare two-layer drift (capture sub65 before 67,
calibrate on calwide only, compare original/65/67/both and router top10)
and investigate regularized W2 correction within remaining byte budget.
Confirm sealed. Do not start simultaneous measurements.

23:31 CET b86434e. First 3 generation probes (code/tool/sv) all correct
and visible answers identical to matched CUDA reference (20/69/48 steps).
Layeranswers 72344 session 53112 still running 8 transfer probes. Do NOT
duplicate. Serial continuation already queued, waiter pwsh PID 10612,
session 69643 waits for 72344 exit AND transfer_en file, then guarded
cal65 -> pack65 -> protect65 -> pairpanel sv,code,tools,transfer_sv,
dispatch_en,breadth_ja,fare_fr,breadth_ar. Each stage checks pause and lock.
On stop set .stream-lab/pause.flag first. New edits are staged for GPU
validation in working tree (not committed). Check sessions, active owner
and outputs before retry. Pairpanel must reproduce 67-only metrics and
original reference exactly before accepting 65 and combined results.
If partial, run remaining KEYS from report_m5_cuda_panel, never confirm.
If transfer probes take a while, prepare paired results audit + aggregate
report and calibration-only W2 gain experiment. No full model repack.

23:41 CET 7d54c83. New report_m5_cuda_layeranswers.py verified 5/11
completed, five correct and identical including transfer_sv and transfer_es.
PID 72344 session 53112 last reported transfer_fr 60 steps. Same queued
PID 10612 session 69643 as above. No second queue. After generation run
py -3.13 -B bench/report_m5_cuda_layeranswers.py --save and commit.
Prepared report_m5_cuda_pairpanel.py with conditional KL for switched
vs stable top-10 sets, plus paired control and histogram checks. Run after
protect65 and first 8 pair cases, --save only once 39 completed. Those
changes await GPU verification. New guarded mode layergain (not queued)
implements 4 matrix-free preconditioned CG iterations fitting 4096 W2
column corrections at 1 byte each per compressed expert solely on calwide.
Check calibration + calchat routed error vs moment control before
implementing layergainpanel. Payload estimated 1,393,839,953 B incl mask
and fixed-order gains. Next prepare GPU layergainpanel gated on passing
both, and examine cached dense/expert replay speed. GPU still occupied.
No confirm, no full repack. Other untracked sweep/reserve files unrelated.

23:50 CET 8/11 checked, all 8 correct and identical. transfer_ar in progress
PID 72344 session 53112. No concurrent GPU jobs. Queue PID 10612 session
69643 still waits for 72344, then cal65/pack65/protect65/8 pairpanel cases.
Added serial continuation PID 31164 session 99203, waits on PID 10612
and requires pairpanel_breadth_ar. Then guarded expand -> layergain ->
layergainpanel (last only if both calibration checks improve). Respect
pause.flag; do not launch anything concurrently or duplicate these modes.
New native CUDA direct-to-PyTorch expansion compiled via .stream-lab/build-expand.cmd.
Awaiting bitwise check across 512 raw + 380 mixed, then wall time per
expert on a recorded slice (includes file access, never inference tok/s).
New layergainpanel gates matched calibration, size and prior control.
New sources still uncommitted pending actual GPU verification. Next
extend report_m5_cuda_layerpanel.py for layergainpanel including gain hash
and payload size. Finish remaining paired prompts after queue. Confirm sealed.

00:00 CET Dec 25. Same chain 72344 (53112, layeranswers) -> 10612
(69643, cal65/pack65/protect65/8 pairpanel) -> 31164 (99203, expand,
layergain, conditional layergainpanel). 9/11 generation probes matched;
Chinese and English pending. Do not duplicate queues. Updated
report_m5_cuda_layerpanel.py --gain [--save only after 39]. All existing
metrics reproduced for 117 archived cases; initial unprotected summary
predates two exposure counters, checked these equal total calls/active.
New m5_cuda_prefix.py saves exact CUDA split inputs at 65 and 67 for
development fixtures after original branch verification. Reuses originals
only, keyed to fixture, source and model stamps. Awaiting live GPU checks.
Pairpanel can seed both; layergainpanel can reuse 67. Verify prefix_hit
and timings plus reference NLL, routing. No confirm. If no gain or failed
gain, still run remaining pairpanel after queue and inspect conditional KL.
Next prioritize verified direct expansion integration in diagnostic replay,
and measuring actual mixed resident+cold overlap. Keep main and originals untouched.

00:10 CET. 10/11 completed, all ten correct and visible answers identical.
Chinese took 64 vs 66 reference steps. English at 170 steps session
53112 PID 72344; 192-token reference expected incomplete (old 384-limit
diagnostic completed at 203). Check with report_m5_cuda_layeranswers.py
--save, commit and report final. Serial queue intact: 10612 session
69643 cal65 through 8 pair cases -> 31164 session 99203 expand, layergain
then layergainpanel only if both residual checks pass. No other queue.
Prepared guarded modes overlap and replaytime (NOT queued) for after 31164.
overlap built via .stream-lab/build-overlap.cmd; compares 4 paths with
all hot and cold projections, matching 132 resident expert set, overlap
only within a position, checks each against its fully resident control.
Synthetic independent projection inputs, 843 real calibration routes,
not inference. replaytime requires verified expand and 8 pair snapshots,
compares direct GPU expansion vs old CUDA path at fixed cached prefixes.
If verification succeeds integrate direct with faster method per format.
Complete remaining 31 pair cases. Keep confirm sealed. No full repack.

00:21 CET 638fcfd. Completed 11 free tests (10 correct, English both
incomplete at 192 with identical prefix), 512-expert layer65 pack, 8
two-layer diagnostics and verified CUDA direct expansion. W2 correction
FAILED calibration (+0.41% routed error), so layergainpanel skipped.
Overlap hot+cold same-position 193.01 -> 177.04 us per position
vs equally overlapped MXFP4. See bench/m5_stream_suffix.md for caveats.
Only current session 2685 PID 55716: replaytime (sv,code matched) then
remaining 31 pairpanel automatically. No other queue. Check report with
py -3.13 -B bench/report_m5_cuda_pairpanel.py [--save only at 39].
New oracle mode ready, NOT queued, compare frozen 67 top-ten membership
with natural perturbed route while preserving perturbed sigmoid weights.
Run on cached 8 first: sv,code,tools,transfer_sv,dispatch_en,breadth_ja,
fare_fr,breadth_ar; then full 39 if verified. Prepare aggregate report.
Do not change prefix sources (m5_ref.py, check_m5_cuda_panel.py and
m5_cuda_prefix.py) while using these snapshots. Commit wrapper with
tested modes. Gain panel/report not verified for new gain because failed
calibration, don't run it. Also run longer diagnostic English mixed
(384, reference 203 independently verified) after panel. Confirm sealed.

00:30 CET. 30/39 two-layer cases done, PID 55716 session 2685.
New serial continuation PID 60604 session 66465 waits for 55716 and
39 validated pair cases, then oracle 8 -> remaining 31 -> layerextend
paired English 384. No other queue. Report with py -3.13 -B
bench/report_m5_cuda_pairpanel.py --save and bench/report_m5_cuda_oracle.py
(--save only once 39 completed). Snapshot replay verified all 8 identical
with median direct/old elapsed ratio 0.673. Oracle uses fast 67 mixed
only. Commit pair results, oracle/report + expand helper, layerextend
and wrapper once verified. Avoid edits to prefix sources. Next decide
whether to target router stability vs intrinsic quantization based on
fixed-vs-natural KL. Keep confirm sealed. No full model repack.

00:41 CET 9a7c471. Full 39 paired and oracle diagnostics audited+committed,
see bench/m5_stream_suffix.md. Both 29/39, KL .003091. Constraining 67
membership to reference reduced KL only 9.93%, 28/39 passes. Focus on
reconstruction. English 384 paired diagnostic running PID 60604 session
66465. PID 50016 session 8839 waits for it + layerextend.json then runs
refine: GPU row-wise cross-block discrete coordinate updates on 380
compressed experts at 67, same bytes, regularized original W1/W2 outputs
and calwide activations only. Bitwise reread, matched routed calibration
and calchat gate. PID 25776 session 33063 waits on 50016 and runs
refinepanel only if both improve. Check sessions and do not duplicate.
Next audit results and commit tested changes including wrapper. If
negative, consider alternative budget allocation across experts with a
lighter 3-bit cold codec (smaller bitmap or zero restores) allowing
more frequent experts to stay original. Never fit to test data. No
confirm or full repack. No edits to prefix source files during reuse.

00:53 CET ea70ca2. English longer paired 203/203 correct identical.
Refine was rejected on calibration, artifacts committed e06859e.
Reranking on actual fitted errors + 134 protected now 34/39 vs 32/39,
KL .001195 worst +1.647%, no full pack. New mode 4 all-narrow records
omit constant bitmap on 173 calibration-unseen experts. All 1,088,421,888
values verified bitwise. Reinvested bytes in total 152 protected.
Current coldpanel PID 70012 session 28153 then container PID 69348
session 52704. After 39 use py -3.13 -B bench/report_m5_cuda_allocation.py
cold --save. Check container: actual one-layer indexed .msl in ignored
.stream-lab with 64-byte alignment, 512 record re-read, mode 0 lossless
raw+zlib scales for protected experts so real bytes differ vs ROW2 estimates.
Commit verified coldpack, coldpanel, container, layerpack, wrapper & results.
If next eligible, test 65 allocation reranking vs old controls using cached
65 prefixes. Never edit prefix sources while reusing. No full model or
confirm. Dormant gainpanel and report changes were not used.

01:02 CET 60f3d9d cold layer67 file 1,389,431,296 B verified incl
header/index/padding (15.2772% below ROW2), but 31/39 vs rerank 34/39.
PID 53400 session 77821 running budgetpair 140 protected at 65, frozen
134 reranked at 67. PID 70152 session 43252 waits for 53400 then saves
--budget report and runs budgetfiles, verifying actual aligned files
for these two layers using lossless protected records. PID 17364 session
72881 waits for budgetfiles, then calplus GPU captures both 65 and 67
on eight NEW calibration-only prompts, tokenized & checked for overlap.
Check sessions/errors. Commit verified results and scripts. Next use
calplus with calwide for ranking normalized routed error on 16 prompts,
compare same 140/134 budgets using existing pair replay. No fitting on
development tests. Do not edit prefix sources, no full repack, no confirm.
Wrapper has uncommitted mode additions, avoid untested gainpanel mode.

01:12 CET c34584c. Physical 65/67 indexed files 15.032/15.266% saved,
both verified. Budgetpair 28/39 vs earlier 29; no promotion. New
calplus (842) + calwide (843) ranking swaps 21 protected experts on
each layer. Combined calibration errors dropped ~31/50%, first eight
alone regressed. PID 69128 session 70769 running jointpair, per-case
independent jointcontrol then two-layer replay. PID 54008 session 85270
waits for 69128 then report_m5_cuda_pairpanel.py --joint --save and
guarded linked microbenchmark. No other queue. Compiled linked DLL with
.stream-lab/build-linked.cmd. Linked version uses real calplus inputs,
activations, weights, routes (unseen for the fixed 134 momentprotect
policy, not jointrank), compares all 8420 calls W1 -> relu2 -> MXFP8 ->
W2 -> weighted sum vs Torch CUDA. No router computation, cache admission,
or model E2E included. Inspect numerical gate before using timings.
Commit verified jointpair controls/results, wrapper, and linked kernel
when validated. Don't edit snapshot source files. No confirm or full pack.

01:24 CET 236cc7f. Jointpair 27/39 worse; linked real W1 activation W2
weighted output validated. At equal 144-slot MXFP4 budget 96 fixed + 48
LRU faster than 144 LRU across both layers/traces, +3.16/9.07% lower
latency on calplus, expert W2 output bitwise unchanged. Plans and seed
excluded. See m5_stream_suffix.md. Engine already has global place_core
LRU, so no engine win implied. Current job PID 57208 session 57618
allroutes CUDA captures 28-layer original top ten for 16 calibration
prompts, 2/16 at 01:24. No pending queue. Check progress and commit
verified results plus wrapper when done. Next implement CUDA global LRU
replay comparing GPU-planned fixed admission (frequency by calwide only,
evaluate on calplus) vs fully dynamic at 144*28 slots; vary budgets,
count per-layer misses, matched tie breaks and cold start charges. IDs
stored .stream-lab/allroutes/<sha>.bin int16 [positions,28,10]. Check
engine/m5.cu place_core baseline shared global stamps tie by slot, sort
current missed experts by index, touch all hits first. No service changes,
no confirm or full repack. Avoid modifying prefix sources.

2026-12-25 01:32 CET: 29c4fb3 allroutes and globalcache done. Equal pinned 96/layer at
4032 slots saves 5.19% transfers in continuous preseeded replay but loses
with resets and including seed vs empty; worse also at other budgets.
See bench/m5_stream_suffix.md. No deploy. Active decoderoutes PID 67692
session 98854 (English prefill verified), 8 calplus original CUDA greedy
max 48 decode inputs per prompt. Queued PID 59444 session 55691 waits
on 67692 then guards and runs decodecache only if all eight files present.
Check both before restarting; partial recovery via decoderoutes skips saved.
Verify per-case totals and compare with empty cold, matched preseed and
resets before local commit of both scripts, wrapper and result JSONs.
Next consider demand-only admission or protected first-touch learned
on calwide with zero seed overhead. Keep confirm sealed, no full pack.

2026-12-25 01:40 CET: decoderoutes 4/8 complete; PID 67692 -> 59444 ->
39400 session 58659 queued guarded batchcache after decodecache JSON.
Added tools/m5_stream_batch.cu compiled .stream-lab/build-batch.cmd sm120
34 registers no spills, and bench/check_m5_cuda_batchcache.py (not yet run).
engine/m5.cu batch_place dedups hits/misses by layer with single stamp;
test layer-major batches 32 and 256 + actual greedy routes vs empty LRU,
no seed and extra retention credit for frequent experts ranked on calwide.
Parity control chunk=1 vs old CUDA and independent torch GPU batch check.
Check all three sessions and results before local commit. No duplicate jobs.

2026-12-25 01:50 CET: 56e2cd0 all 8 x48 generated positions verified.
Static pinning rejected; batched demand retention cuts decode misses
4.62/10.91% at chunk 32/256, 4032 slots (see suffix, exploratory).
Finished and collected all three sessions. Frozen answertrace CUDA
PID 70700 session 23295 now active, code 19 decode positions correct,
remaining tool sv and 8 transfer cases. No confirm. Expected ~40 min.
Queued PID 58088 session 30752 waits on 70700 then runs answercache only
after 11 results. Do not duplicate. Verify all then commit answer scripts,
decoderoutes, batchcache pack refactor, wrapper & JSON. Next while busy
inspect engine/m5.cu place_core baseline stamp/credit and prepare isolated
matched GPU timing of actual placement overhead versus LRU (no service,
no live engine changes), gate on answercache transfer savings incl tail.

2026-12-25 02:00 CET: 3/11 answer traces complete. Active PID 70700
session 23295 -> 58088/30752 answercache -> 4840/4181 placetime if
at least one reset decode improvement. No other queue. Compiled isolated
engine/m5.cu place_core baseline and credit copy via py -3.13 -B
bench/build_m5_stream_place.py then .stream-lab/build-place.cmd (nvcc
sm120, 38 registers each, no spills); no engine edits. New untested
bench/check_m5_cuda_placetime.py CUDA graphs, original default chunk 128,
per-visit simulator parity, 8 ABBA samples per arm per prompt after warmup.
Synthetic 16-byte address stride, no actual expert fetch or E2E.
Check queues and status before doing more work. Next prepare independent
paired timing report (weighted medians and break-even cost per saved miss),
check default engine cache configuration and decide from answer results.
No full pack, no confirm.

2026-12-25 02:10 CET: answertrace 5/11 correct including English 203 steps.
Active 70700/23295 -> 58088/30752 -> 4840/4181 -> 66412/96090
(report recorded timing metadata then seedcache CUDA, conditional on
answercache JSON). No duplicates. Added report_m5_cuda_placetime.py
and check_m5_cuda_seedcache.py, M5_ORDERED_SEED compile variant
.stream-lab/build-seed.cmd (40 registers no spills), not yet tested.
Engine auto budget depends on free GPU memory and used_layers. Preloads
by reverse frequency, clock gap +1. Bench m5_cache.md used 5974 slots
with draft; experiment 5964 slots for 28 non-draft layers at 20 GB,
plus 2016,4032, all chunk 128. No real 16 GiB or draft claim. Verify
seedcache 4032_empty.reset per-case misses match placetime. Check tail,
seed sensitivity, timings before deciding if worth actual traffic test.
Next while busy prepare isolated real mapped-host expert payload fetch
benchmark using k_fetchl or existing fetch wrapper, guard/check PCIe
cost and memory, avoid launching before results. Keep confirm sealed.

2026-12-25 02:20 CET: 9/11 answer traces complete. Queue 70700/23295 ->
58088/30752 -> 4840/4181 -> 66412/96090 -> 68800/1005 for traffic
only if seedcache 4032_empty.reset decode misses improve and placereport
exists. Built .stream-lab/build-traffic.cmd after generator (48 regs
for exact extracted k_fetchl, no spill). GPU physical 4032 x 3342336 B
slots, pinned 512 layer67 raw MXFP4 payloads reused for 28 logical layers,
placement-only prefill and graph chunks <=16 tokens, validate changed
slots on GPU, cap 55%, require free >=24 GiB before allocation. No E2E,
no payload math. New scripts unverified until queue completes. Check
sessions and replay if necessary. Next compare paired ABBA 4 samples
per arm per case vs placement only, inspect steady tail and budget
sensitivity. Keep unrelated report_m5_cuda_layerpanel changes and
old untracked CPU experiments out of commits. Confirm remains sealed.

2026-12-25 02:32 CET: prior queue complete and collected. 9ce3321 plus
localtraffic results committed. See bench/m5_stream_suffix.md tail.
Original vs register credit prompt-local 6.50% lower placement+fetch
time 11/11, not E2E. Current job stream-evaltrace-55224 session 75661 only,
8 independent decode prompts max96 breadth/dispatch mixed languages,
~30 min. Next implement evaltraffic guarded GPU using check_m5_cuda_traffic
with evaltrace tasks and metadata, not answertrace; enforce frozen
credit224 after prompt and parity against independent delayed CUDA
simulator. Measure installation and ranking outside graph separately.
Check prefill first route histogram and no overlap with calibration.
No confirm, no production changes; fixed4032 20-bit key NOT production.

2026-12-25 02:39 CET: 2/8 new trace files. Active evaltrace PID 55224
session 75661 -> queued evaltraffic PID 58556 session 6868 requires 8/8
and idle guard. Added verification of CUDA place_core usage counters vs
prompt bincount, independent trace hashes, credit installation and ranking
CUDA events charged once per prompt on top of decode placement and fetch.
After success run py -3.13 -B bench/report_m5_cuda_evaltraffic.py on the
recorded metadata. Check per-case ABBA and tail. Scripts not verified yet.
Next separate kernel-only vs policy effect on same independent routes with
matched fast-LRU control, evaluate practical overflow-safe implementation.
No production edits or confirm. No additional queued work.

2026-12-25 02:50 CET: 6/8 traces. Queue evaltrace 55224/75661 ->
evaltraffic 58556/6868 -> evalreport then matchedtraffic then matchedreport
67188/15901 -> wideplace 65920/64240. Last two wait for success files.
Check all sessions before resuming; if rerun reports use py -3.13 -B
bench/report_m5_cuda_evaltraffic.py [matched]. Matched uses fasttraffic.dll
(both arms register keys) so isolates policy benefit vs faster plain LRU.
Wideplace new diagnostic compiled sm120 56 regs no spills. 46-bit
(stamp+credit,slot) key, two warp reductions, capacity 512..8192, guards
clock rollover; check exact miss traces and owner arrays through UINT32_MAX.
Not yet validated. No production edits or confirm. Commit only verified
changes after results, leave unrelated layergain/CPU files untouched.

2026-12-25 03:02 CET: prior queue including 92232 and 32322 collected.
95937b5 and next commit see suffix. Active PID 26528 session 59835
ratepanel 6/39, no queue. Scripts check_m5_cuda_ratecurve and ratepanel
CUDA scale-conditioned centroid candidate lambda .064, virtual only
(19.25/19.58 percent ideal saving). Verify exact GPU reference NLL,
route histogram and tables identical across cases, report 65,67,both
and commit ratepanel script + results. Next protect hot experts by
calwide only, allow for entropy overhead and test at matched budget.
No full packing, no confirm. Ignore unrelated layergain/CPU files.

2026-12-25 03:10 CET: 34b10ef unprotected ratepanel rejected (10/39).
59835 collected. Active 48852 session 21941 ratehot 18/39, 117/130 hot
experts exact by calwide frequency, 16.52/16.51% ideal savings. Queued
62648 session 88907 waits for all 39 then guarded rateimpact. Same 16.5%
ideal savings, choose exact W1/W2 separately or both via discrete Lagrange
allocation from actual weighted calwide activation errors. No panel fitting.
After collection run py -3.13 -B bench/report_m5_cuda_ratepanel.py ratehot
and rateimpact (once per finished panel); ratepanel summary already exists.
Check plans, timing, commit verified scripts, summaries and data. Skip
unrelated layergain and stale CPU files. No confirm or full repack.

2026-12-25 03:20 CET: 07d0cb4 ratehot and rateimpact rejected at
21/39 and 24/39, both sessions collected. Active 64024 session 67052
ratetier 9/39, using three reconstruction levels for each of W1 and W2
optimized jointly per expert on 16 cal prompts (no panel fitting).
16.5% empirical budget, no real file. Queued PID 60428 session 57621
reports ratetier then if not perfect runs ratefloor 10% as diagnostic,
only if floor perfect runs ratemid 12.5%. Guarded, automatic summary
report after each. No lowering the actual 15% gate. Check plans, summary
counts, worst PPL, routing and reference identity. Commit verified results
and negative tests only. No confirm or full repack. Consider targeting
activation-weighted centroid fitting rather than more ranking sweeps if
tier model fails. Keep unrelated layergain and stale CPU files alone.

2026-12-25 03:30 CET: adf26fa tiered 28/39 at ideal 16.5 and 30/39
at 10, both failed. Sessions collected. New active PID 63632 session 1976
ratechannel 11/39 uses exact W1, W2 columns ranked by weighted MXFP8 hidden
energy x actual squared residual, smoothed with W1 norm^4. Projected
16.5%, approx 56% W2 channels coarse, other weights exact. Auto summary.
Queued 40204/17852 channelbits CUDA recomputes masks + actual symbol
histograms vs projected rate, only after summary. Estimated metadata only.
No physical file. Check both sessions before continuing. Consider testing
a prefill-calibrated correction only if gains hold, otherwise return to
lossless cache path with real draft traces. No confirm, full repack,
service edits, or unrelated layergain/CPU files.

2026-12-25 03:42 CET: 1976 and 17852 collected. Channel compression
rejected 23/39. Wrapper edits remain for next commit. No full pack.
Now lossless cache work. Active PID 61024 session 8022 mtptrace 3/8,
unmodified engine/m5.cu CLI with real adaptive MTP, --side-pick, 4031
empty slots (139 x 29) under guarded memory cap. No services. Built
.stream-lab/m5_route.exe sm120a with bench/build_m5_stream_route.cmd.
Routes hashed .stream-lab/mtptraces. Queued PID 34792 session 98543
runs mtpcache 29-layer CUDA replay only if complete. Built
.stream-lab/build-mtp.cmd with M5_DELAYED and M5_TRACE_MTP.
Validate CLI aggregate choices and misses exactly before conclusions.
If mismatch inspect warm_graphs reset, command graph recording and
spec_read interleaved drafter history. Compare all vs trunk-only credit
on captured traces, not tok/s. Commit verified scripts and summaries.
Avoid unrelated layergain/CPU files; confirm sealed.

2026-12-25 03:51 CET: 6ea4b42 MTP placement and traffic. Prior sessions
8022,98543,52055 all collected. Initial prefill split failed and fixed:
only trunk 28 layers, MTP history skips experts. All eight real CLI
aggregate misses exactly reproduced. 4031 empty slots only 1.99% lower
placement+fetch time 5/8. See suffix. Active PID 3928 session 36077
guarded mtpbigtraffic 5974 physical slots (require 28GiB free, 72% cap)
then mtpsmalltraffic 2030, ID tie break no corpus, both auto reports.
Check results and commit. These are replay cache budgets, not E2E,
no full pack. Next evaluate isolated standalone quality parity for
unmodified weights/cache-only with fixed speculative schedule, no service
or original source edits. Inspect calibration overhead and timing shifts
before deciding promotion. Keep confirm sealed, skip unrelated files.

2026-12-25 04:01 CET: cd0d4f6 adaptive MTP replay cache budgets done
session 36077 collected; wrapper mode changes pending next commit.
Active PID 32780 session 87904 fixedpair original m5_route.exe vs
isolated generated m5_credit.exe (build_m5_stream_credit.py + .cmd,
only warning unused wbest). Single prompt fresh usage counters, no
service, unchanged weights, fixed MTP depth 1 copy disabled, 4031 slots.
Compare all token hashes, raw routes, choices per case. Queued PID
68388 session 30914 fixedreplay checks both arms against GPU simulator.
Inspect sessions and outputs before claiming parity. If successful,
plan paired standalone end-to-end CUDA timing at actual 5974 slots
on unchanged weights (adjust process VRAM guard safely to <29 GiB,
cold preflight <2700MiB, require large free host, no other users).
Use repeated warm generation within same process or matched ABBA per
prompt, isolate setup overhead, control output. No full model repack
or confirm, no production edits. Skip unrelated CPU/layergain files.

04:12 CET 25 Dec. Commit 1810a7f fixed MTP parity: 8/8 CLI
prompts, 523 matching outputs and route streams. CUDA replay split
28230 -> 27456 decode loads (-2.74%), identical prefill. Active
session 26970, GPU lock stream-fixedtime-34660: fixedtime ABBA/BAAB
32 fresh CLI processes at 5974 slots, ETA ~04:28. No route dump.
First two pass CLI hashes/counters vs 4031-slot reference, ~26348
MiB peak. Use existing stderr tps (first token excluded), cold_first_s
includes loading. No TPS conclusion yet. Check results before commit
of bench/check_m5_cuda_{fixedtime,mtptrace}.py, runner and fixedtime
JSON. Next prepare matched 16GiB test: 65*29=1885 slots, 6.4 GB,
guard combined observed use <16384 MiB, require startup headroom,
check CLI applied slots. No simultaneous GPU. Keep confirm sealed.

04:19 CET 25 Dec. 16/32 fixedtime measurements still running in
26970 PID 34660. All records validated so far including CLI binary
digests. Session 65874 PID 19860 waiting on 34660, fixed16 starts
only after successful fixedtime report and idle guard. 1885 slots,
6.4 GB decimal cache, observed whole-device limit <16384 MiB, initial
<2200 MiB, not a physical 5080. Same ABBA/BAAB and output checks.
No other queue. Added budgetreplay mode, run via runner only after
both reports, check 4 measurements per prompt against independent
CUDA replay including exact counts and binary identity. Commit these
together once verified. Next consider longer fixed windows or direct
cold vs steady transfer cost profiling depending on effect. No speed
claim before aggregates. No confirm or full repack.

04:30 CET 25 Dec. 26970 collected exit 0. 5974 slots actual fixed
CLI decode +1.78%, 7/8 prompts, see suffix. No cold-start win.
16GiB guard series active 65874 PID 19860, initial peak 13304 MiB.
Queued 97243 PID 58376 waits for 19860, requires fixed16 success,
then budgetreplay, compile .stream-lab/build-reuse.cmd and run reuse.
Do not duplicate. CUDA reuse screen counts hits since placement after
prefill, saturates after three, resets on eviction. Matched LRU and
credit224 controls vs budgetreplay required. Check totals and late
half separately, not timing. Commit timings and replay separately
from reuse after verification. Skip unrelated layerpanel files.
Consider 84*29 slots 8.2 GB cache if combined peak leaves headroom
or pursue reuse if meaningful. No lossy promotion or sealed confirm.

04:40 CET. fixed16 PID 19860 still running, first 20 peak <=13364
MiB. PID 58376 waiting as planned. Added CUDA stability analysis
to budgetreplay (AB vs BA and leave-one-prompt-out, logical payload
3,342,336 B per fetched MXFP4 expert). Added fit16 and fitreplay,
session 43449 PID 65248 waits for 58376 and valid budgetreplay,
reuse JSON, fixed16 peak <=13700 MiB, same pause/locking safeguards.
84*29=2436 slots, 8.2 decimal GB, estimated +1756 MiB over 1885
slots. Startup observed usage must be <1750 MiB, abort at 16384 MiB.
Check all three sessions next. Do not duplicate. No sealed tests.

04:50 CET. Collected 65874 and 97243 both success. Commits a447034
and a24f931: 1885 slots 89.98 -> 91.40 t/s (+1.58%), AB/BA both
positive. Independent CUDA replay exact all 64. Dynamic reuse extra
1.11% fewer transfers only at 1885, regression at 5974, shelve.
fit16 PID 65248 session 43449 active 8/32, includes fitreplay.
Added adaptive16 mode: same 2436 slots with stock MTP schedule/copy
vs same adaptive with cache credit. Check exact greedy output, prompt,
binary, not route count (timing-dependent). Counter parser verified
on eight prior adaptive logs. PID 30600 session 91897 queued after
65248 only if fitreplay exists, observed peak <=15600 and guards OK.
Next commit fit16 results once complete. Compare adaptive ABBA and
window counts once available. Fixed vs adaptive across series is
descriptive only. Window batch dominates first English fixed logs.
No production changes. No full model repack or confirm.

05:00 CET. 29/32 fit16 complete PID 65248 session 43449 then
fitreplay. 91897 PID 30600 adaptive16 queued as before. Commit
09538f6 metadata summary on earlier 64 GPU runs: window batch
87.14% / 80.18% at 1885 / 5974 with credit. After fit16 run
py -3.13 -B bench/report_m5_cuda_cli.py fit16 (also adaptive16
when complete, separately); exclusive output. New fork profiler
generated isolated .stream-lab/m5_fork.cu from candidate CLI via
bench/build_m5_stream_fork.py, resets g_fork_times after prefill,
M5_TIME_FORKS=1 instrumented CUDA only to isolate fetch vs overlap.
Session 52593 PID 67976 waits on 30600 and adaptive16 JSON then
build-fork.cmd -> forkprofile (16 fresh processes, alternating
2436 / 5974, hashes and transfer counts checked vs fit16 / fixedtime).
No duplicate. Check .stream-lab/fork-build.log on failure. Timestamp
kernels perturb scheduling, exposed is an upper estimate only.
Uncommitted adaptive and fork runner changes pending verification.
05:10 CET. Session 43449 exit 0. Commit bed077f includes fit16
and replay plus CLI summary. 2436 slots 99.68 -> 101.54 t/s fixed
single draft, peak 15157/15107 MiB whole RTX5090. Both orders positive,
7/8, all greedy outputs equal. Adaptive16 91897 PID 30600 still
active, run py -3.13 -B bench/report_m5_cuda_cli.py adaptive16
only after completed. Forkprofile 52593 PID 67976 queued after it.
New session 54068 PID 38748 waits on successful forkprofile report,
compiles bench/build_m5_stream_future.cmd via .stream-lab wrapper,
then runner future. CUDA-only diagnostic next-use bounds by layer
visit horizon with original LRU prefill; no change to deployed policy.
Requires exact original and prompt224 controls and small saturation
self-test. On failure check .stream-lab/future-build.log. No duplicate
queues. Use results to judge remaining transfer reduction potential
vs actual exposed transfer estimates. Skip unrelated layerpanel files.
05:21 CET. Collected 91897 exit 0. 5478b5d adaptive16 outputs and
CLI phase summary. Stock adaptive cache vs adaptive credit 100.04
-> 102.44 t/s (7/8), guard pauses 103 -> 52, windows differ by arm.
No paired adaptive vs fixed conclusion. PID 67976 session 52593
forkprofile running. PID 38748 session 54068 waits for that then
build-future and future. Added resident repeated CLI: 16 sequential
requests per process, eight prompts twice. No KV reuse. Keep expert
residency, clear prompt credits and usage, fixed single draft, require
all hashes, choice counts and first request misses. Timings from
before e.reset to first output, then decode. Generated two isolated
sources via py -3.13 -B bench/build_m5_stream_resident.py. Session
85135 PID 63884 waits for successful future, then compiles both and
runs resident ABBA at 2436 and 5974. Check .stream-lab/resident-build.log.
Guard extracted into guarded_cli and stdout tempfile avoids pipe
deadlock on larger outputs. Pending commits for mtptrace, runner,
fork scripts/results, future, resident after verification. No other queue.
05:31 CET. 52593 + 54068 exit 0. Commits aee7704 and c463092.
8484 trunk visits; exposed fetch estimate at 2436 slots 3.28 ms/token
vs 0.70 at 5974. Next-visit oracle saves 98/44347 only, 116 visits
ahead saves 5749. No future info used in CLI. Resident builds passed.
85135 mode resident collided with pre-existing microbench name; kept
old script and JSON unchanged, new script check_m5_cuda_warmcli.py,
runner mode warmcli and summary cuda_warmcli. Rerun 13122 PID 18440
active base and credit first 32 requests validated. 93472 PID 56072
waits for completed warmcli, then tailcredit CUDA prompt-only
temporal features plus smooth bonus shape at 3 capacities. No other
queue. Commit warmcli and tailcredit scripts, results and runner
after success. Check warm TTFT and total time vs decode in isolation.
No confirm, no production changes. Skip unrelated layerpanel files.
05:40 CET. Collected 13122 and 93472 both success. a737a1b
128/128 matching resident outputs. Second pass 2436 slots credit
102.50 decode vs 100.14, 809 ms TTFT both, 45.48 vs 45.02 incl
prefill. 5974 credit 160.07 vs 156.72, 539 vs 542 ms, 69.44 vs
68.65 incl prefill. Temporal GPU replay small gains only. Active
session 74513 PID 51920 fetchgrid ABBA 128 vs 64 M5_FORK_FETCH_BLOCKS
same loaded credit CLI, both budgets. Session 95405 PID 65584 waits
for success, compiles .stream-lab/build-exact.cmd, launches exactwidth
ABBA: fresh 114..158 token text prompts read as a single batch
instead of power of two splits (same decode and credit). Diagnostic
only; verify greedy hashes, choices, TTFT and total TPS, transfers.
If promising inspect per-layer route parity by a separate GPU trace;
no prefix reuse or server changes. No other queue or sealed tests.
05:50 CET. Collected 74513 exit 0. Commit 6f82670 fetchgrid results,
64 blocks marginal. Active 95405 PID 65584 exactwidth. At 2436 slots
candidate mean first token ~656 ms vs first control ~802, decode a
bit slower; wait for both capacities. 74031 PID 24408 waits on complete
exactwidth, compiles .stream-lab/build-audit.cmd and runs exactaudit
16 requests 2436 slots. CLI writes combined raw routes under .stream-lab,
GPU compares all ordered IDs with original normalized to 28 prefill
visits per prompt then unmodified decode visit boundaries. Cached
.stream-lab/exact-route-manifest.json enables verify-only resume.
13605 PID 63584 waits for successful audit then layercredit GPU
screen: causal layer-local frequency while prefill rather than after
prefill for exact-width cold start. Requires first request matches
exact CLI controls. No duplicate launches. Commit runner and pending
scripts/results once verified. No changes to engine or confirm.
06:01 CET. Collected 95405 74031 13605 exit 0. b22ea9f exactwidth
128 outputs matched, audit 954700 IDs over 16 requests. Second
pass mean first token 806 -> 652 ms at 2436, request 45.59 -> 50.59
but decode 102.53 -> 100.56. At 5974 TTFT 552 -> 529. Layercredit
screen scale 16/32 selected. Compiled isolated linear CLI session
6861 exit 0. Active 24394 PID 64048 linearcli ABBA exact vs linear
same one-pass, first pair 2436 passed hash and first cold replay.
Queued session 7317 PID 71932 waits on successful linearcli then
compiles .stream-lab/build-second.cmd and runs secondcli. Separate
8 prompts (opposite languages in breadth and dispatch, 104..186,
including Swedish), secondbase unmodified policy vs secondlinear
one-pass up to 192 plus scale 16/32, fixed MTP. Check all 128
greedy outputs and choice counts vs first 8 baseline across budgets.
Not sealed confirm. Commit bench/check_m5_cuda_exactwidth.py and
runner with linear scripts and results once verified, second scripts
and warmcli modifications when complete. Skip unrelated layerpanel.
No production edits or repack.
06:10 CET 25 Dec. Collected 24394 exit 0. a5ab3e0 linearcli verified
128 outputs, improved second pass decode to 102.53 and 162.76, small
first-pass total regression on 16 budget. Active secondcli 7317 PID
71932, 3/8 processes passed so far. 8521 PID 64788 waits for success
then compiles .stream-lab/build-functional.cmd and runs functional.
Already generated sources via py -3.13 -B bench/build_m5_stream_functional.py.
11 existing tasks code/tool/sv plus 8 transfer. Fresh 54..84 tokens:
candidate extends one-pass down to 48 without non-power-of-two graph
capture, same causal layer credit. Original vs candidate both budgets,
256 generation limit, exact visible answers and EOS via Tekken tokenizer,
never execute model responses, compare full token hashes and choice
counts, report failed and changed independently. No sealed confirm.
Commit secondcli, functional and warmcli/runner pending once verified.
If clear, target independent GPU route audit of actual combined variant
and longer contexts. No other queue. Skip unrelated layerpanel files.
06:21 CET. 7317, 8521 collected exit 0. Commit a9c8c19. 128 matching
outputs on second performance panel. At 2436 TTFT 785 -> 640 ms,
request throughput +12.67%, decode 99.78 -> 103.07. At 5974 TTFT
519 -> 507 ms and 160.37 -> 164.13. All 44 correctness calls passed
EOS, expected answers, full hashes and choice counts (11 distinct
tasks x two arms x two budgets). 26195 build and 17245 linearaudit
exit 0, 954700 ordered IDs per capacity exactly matched original
normalized one-pass trace. Pending session 45200 PID 58708 builds
widecli and runs it, check .stream-lab/widecli-build.log. Stock vs
one-pass/linear width up to 384, IDs from code,ferry,routes,sv,tools
and prefixes of length 255/256/257. Not long-context proof. Check drift,
TTFT, decode and VRAM. Commit bench/build_m5_stream_widecli.*,
bench/check_m5_cuda_secondcli.py and verified outputs. No other queue.
No original edits, sealed tests or deployment. Skip layerpanel files.
06:31 CET. 45200 exited 1: raw teacher-forced code text emitted
immediate EOS, no valid timing rows. Fixed widecli generator to wrap
original verified excerpts in chat with English/Swedish summary
instructions (venv-mistral-common Python -X utf8 -B for Tekken).
Actual lengths 296,316,269,384,243,255,256,257. No change to accuracy
requirements. Session 47097 PID 19812 rebuilt both and runs widecli.
71066 PID 61972 waits for successful widecli, then compiles generated
autocli (py -3.13 -B bench/build_m5_stream_autocli.py already run)
and runs ABBA adaptive MTP normal defaults, 16 distinct prompts
from both earlier panels compared to all fixed original output hashes,
both budgets. No other queue. Check .stream-lab/autocli-build.log.
If widecli fails, address and resume, keep controls and never overwrite
existing measurement rows. Commit verified changes and document failed
raw trial in suffix. No production, sealed tests, full repack.
06:41 CET. Collected 47097 exit 0. Commit 49dcce8 wide chat 128
continuations equal (96-token cap on all, not full answer). 2436 slots
1519 -> 1001 ms mean TTFT, 38.25 -> 48.80 with prompt. 5974 slots
1081 -> 882 ms, 56.31 -> 64.62. Pilot only. 71066 PID 61972 active
autocli panel. Added opt-in --one-pass in pilot engine/m5.cu only
(no default/server changes, --spec, respects --batch-max and skips
visual, handles fresh 64..384). Session 41133 PID 28836 waits on
autocli success, compiles .stream-lab/build-onepass.cmd (direct CLI
and generated resident widebase source, regenerated after CLI change
with venv-mistral-common Python -X utf8 -B bench/build_m5_stream_widecli.py).
Then runner onepass: direct smoke 141 tokens with full raw route
equality to first audited prompt, followed by resident ABBA same
binary --batch-max 384 both arms, only flag differs. No layer credit
so isolates one-pass benefit vs wider default 256 chunks. Never
assume t.stat[2] counts visits; it counts only visits with misses.
Commit engine option only after verification. Do not mix in unrelated
layerpanel files. No confirm, public release, full repack, or services.
06:52 CET 25 Dec. Local 2ec74a4 adaptive MTP ABBA 128 requests
identical bounded outputs, TTFT 802->667ms, incl prompt 46.01->50.97
tok/s at 2436 slots; 70.24->72.29 full. Direct CLI one-pass smoke
passed incl 74250 exact route entries. MSVC C1061 fixed by moving option
out of nested chain. Session 99087 PID 540 holds stream-onepass-540,
ABBA same exe --batch-max 384 no credits. Check onepass.json before
committing engine/m5.cu and bench/*onepass* with suffix notes.
Session 94523 PID 60052 already waiting behind 540, auto build then
-Mode chunkcli ONLY after onepass.json exists and lock released.
Do NOT double launch. Generated balanced chunks (limit 384) vs default
on 385..1280 repeated diagnostic excerpts, ABBA capped 96, same hash
and choices required. Separate commit after verification incl warmcli.py
and run_m5_cuda_unpack.ps1 changes. No service, confirm or full repack.
07:00 CET local 693fe3e opt-in --one-pass verified same exe vs
--batch-max 384 only. 128 requests identical capped outputs. TTFT
1298->1018 / 993->881 ms, incl prompt +13.5/+4.8%, decode -0.8/-5.5%.
No enable by default. Session 94523 PID 60052 running chunkcli, check
chunkcli.json. Session 47343 PID 35008 waiting on 60052 (requires
successful chunkcli.json, no lock or pause) for build-keepcli.cmd and
-Mode keepcli. Isolate retention vs zero credits same wide kernel,
fixed MTP, same exact batching, 256 output cap, match first 96 to
onepass and all generated IDs/choices to zero control on both budgets.
Check .stream-lab/keepcli-build.log. No duplicate launches. Shared
runner/warmcli currently include both modes, commit with verified
artifacts after both finish. No service changes, repack or confirm.
07:10 CET cb1e8d1 chunkcli complete ABBA 128 bounded outputs equal.
At 384, balanced TTFT 2.816->2.412 / 2.526->2.290 s, overall +12.2%
and +7.7%, full decode -1.2%. Shared harness committed including modes
for next two experiments. Session 47343 PID 35008 keepcli, check results
and commit bench/*keepcli* and bench/m5_stream_cuda_keep*.json after
verification. Session 95228 PID 56744 waits on 35008, keepcli.json,
then guarded maxchunk at 512, stronger control for balanced chunks,
same hashes and choices as 384 required. Already generated source and
queued, no duplicate launches. Commit *maxchunk* separately after.
No confirm, server changes or full pack.
07:21 CET 35a3e4e keepcli complete 128/128 bounded outputs match;
isolated retention improved decode on 8/8 at both budgets, +1.7% /
+5.0%. Six hit 256 cap. Same binary comparison, not server. Session
95228 PID 56744 building/running maxchunk auto. Check logs and commit
*maxchunk* after verified. Session 36832 PID 58156 already waits on
56744 and maxchunk.json then build-docs.cmd and -Mode docs. Real code
and docs at pinned f7bc9d6, 16 distinct inputs 357..1258 tokens, Swedish
and English instructions, normal adaptive MTP. Check bounded greedy hash
across runs, window choices can change. Manifest generated. Commit docs
bench files + shared check_m5_cuda_{warmcli,chunkcli}.py and wrapper after
success. No duplicate or service or full pack. Metadata replay of 384
report exact after changes. No sealed confirm touched.
07:30 CET maxchunk16 ABBA grouped mean TTFT 2.393->2.179 s,
misses per run 415924->366974. Stronger default 512 beats balanced
384 at 16 GiB on mean TTFT. Full budget 3/4, session 95228 PID 56744.
Commit *maxchunk* after verified combined summary. Docs session 36832
PID 58156 already waits, no duplicates. Additional session 63043 PID
10948 queued after docs.json and lock release for -Mode dockeep.
Generated diagnostic CUDA finish_prompt kernel uses full prompt counts
after all chunks (never normalize cumulative visits by final chunk).
Same balanced 512, adaptive MTP, same binary ABBA, verify against docs
first control hash. Separate prompt and decode miss counters. Check
.stream-lab/dockeep-build.log when active. Shared bench runner changes
now cover docs + dockeep; metadata replay chunk384 remains exact.
No service, sealed confirm or full repack. Consider opt-in balanced
CLI only after docs verifies benefits vs 512 default on real excerpts.
07:39 CET eb88d09 committed negative maxchunk at full budget.
TTFT 2.115->2.118s, decode 144.61->137.11, overall -1.4%. 513
splits 257+256 vs 512+1, reload penalty. 16 GiB overall +6.5%.
Docs session 36832 PID 58156 full 1/4, 16 GiB TTFT 2.907->2.618.
Dockeep session 63043 PID 10948 waiting on docs. NEW session 24575
PID 10596 queued on dockeep.json, -Mode doctail: preserve all full
512 chunks, only consolidate last 64..511, same 16 natural inputs and
adaptive MTP ABBA both budgets. Generated CUDA (no engine changes),
requires bounded hashes as docs16_0. Shared harness now includes all 3,
maxchunk report replay exact. Commit docs after summary with shared
harness; separately *dockeep* and *doctail* on verification. No more
queued until docs finishes. No confirm, full repack or service.
07:50 CET local 3cff99b docs ABBA 128 bounded hashes matched (all
capped 96). Balanced vs 512 stock incl prompt +7.8%/+3.2%, decode
-1.2%/-3.5%. Dockeep PID 10948 session 63043 then doctail PID
10596 session 24575 running/queued. New session 55111 PID 14984
after doctail.json automatically builds -Mode doccombo (check
.stream-lab/doccombo-build.log). Combined test vs original schedule
and placement, adaptive MTP, same 16 requests, 256 tokens, exact
last chunk + retention and wide eviction, same first 96 required as
docs16_0 and all tokens vs new baseline. Metadata-only replay of
autocli and docs exact. Commit each *dockeep*, *doctail*, *doccombo*
when verified; shared warmcli/autocli/wrapper go with doccombo. No
duplicate launches, sealed confirm, service or full repack.
07:59 CET 09fb51b dockeep complete, split miss totals and 280 prompt
choices per token verified. Decode speed improved on 16/16 averaged
tasks both budgets but 16 GiB pair gains varied +1.31 to +5.85%,
full +4.79/+4.60%. Isolated only, all capped 96. Added metadata
audit: after each successful summary use py -3.13 -B
bench/report_m5_cuda_docpairs.py doctail (then doccombo) and commit
matching *doctail* or *doccombo* incl _pairs.json and suffix notes.
Doctail 2/8, PID 10596 session 24575 running; doccombo PID 14984
session 55111 waits. No duplicate launches, service or full repack.
Shared warmcli/autocli/wrapper go with doccombo. Continue after 08
until explicit stop. Consider separate adaptive combined functional
256-token code/tool/language panel after doccombo.
08:10 CET latest user asked debrief only, delivered; no stop.
2e8bd11 doctail ABBA +8.05/+6.72% incl prompt but decode -1.74/-1.20%.
Session 55111 PID 14984 doccombo active. After summary run
py -3.13 -B bench/report_m5_cuda_docpairs.py doccombo and commit
matching *doccombo* incl _pairs, warmcli/autocli/wrapper, suffix.
Session 11423 PID 56040 waiting behind 14984 for doccombo.json
then automatically build eoscombo (log .stream-lab/eoscombo-build.log)
and run 11 code/tool/language tasks per arm and budget through EOS
against fixed reference hashes, correctness scoring, adaptive MTP.
Metadata replay of functional and autocli exact. Commit *eoscombo*
and m5_stream_cuda_eos*.json separately after checks. No duplicate,
service, sealed confirm or full repack. No automatic publication.
08:20 CET doccombo PID 14984 session 55111 full budget in progress.
Use py -3.13 -B bench/report_m5_cuda_docpairs.py doccombo after
summary, commit *doccombo* + shared harness. Then EOS PID 56040
session 11423 already queued, commit *eoscombo* and cuda_eos*.json
only after verification. New queue PID 2180 session 50255 waits on
56040 + all four clean EOS reports. Builds engine/m5.cu standalone
CLI opt-in --exact-tail with --spec --batch-max 512, default off,
no service changes. Check .stream-lab/exacttail-build.log. Runs
-Mode exacttail fixed MTP paired raw route capture 511/513/767/1280
on 2436 slots then CUDA ordered ID audit. Commit engine and
*exacttail* only on verified success. No duplicates, full repack,
confirm or publication. Latest actual user was debrief, no stop.
08:31 CET doccombo 6e53cfa 128/128 bounded hashes matched (all cap
256), total +8.23% 16 GiB 16/16 faster, full +1.49% just 8/16 faster
and -1.36% decode. Adaptive EOS e9e9572 all 44 complete outputs correct
including fixed hash. Standalone CLI --exact-tail d6aa6d0 CUDA audit
991550 ordered choices identical incl decode. No default change.
Session 24994 PID 52372 now compiling/running -Mode fixdoc full first
ABBA then 16, fixed single MTP draft vs adaptive doccombo controls.
Check .stream-lab/fixdoc-build.log. No other queue. After verified
run py -3.13 -B bench/report_m5_cuda_docpairs.py fixdoc, commit
*fixdoc*, shared check_m5_cuda_{warmcli,autocli}.py, wrapper and
report_m5_cuda_docpairs.py. No server, full repack, confirm or publish.
08:40 CET fixed-doc full control decode 154.75/154.56 vs combo
154.82/154.78, so no material decode gain even with fewer misses.
16 GiB in progress PID 52372 session 24994, logs named resident16-docbase
and doccombo. On completion py -3.13 -B bench/report_m5_cuda_docpairs.py
fixdoc, commit fixdoc files and shared harness as above. New session
8751 PID 71144 waits for fixdoc.json then build-policy.cmd and -Mode
policy guarded. Same combined binary crossover full budget mirrored
auto, nocopy, fixed, fixed, nocopy, auto to isolate copy draft and
adaptive decisions. Verify against fixdocfull_1 incl fixed miss counts.
Shared warmcli/wrapper include both modes, metadata replay passed.
No more queues yet, no services, publication, confirm or full repack.
08:49 CET 69873d5 fixdoc complete; 128 matched bounded generations,
16 GiB overall +8.52%, decode +1.83% (+3.51/+0.14 in pairs), full
overall +3.61%, decode +0.09%. No default change. Session 8751
PID 71144 still running full policy 6-way mirrored. Session 60602
PID 71104 queued behind policy.json (only on success) for -Mode
policy16 same binary, reverse order fixed/auto/nocopy then mirror.
Full run launched before parameterizing check_m5_cuda_policy.py.
After completion replay metadata for both with launch disabled to
verify summaries exactly. Commit policy full then policy16 records
separately. No more queued; no confirmed stop, no service, public
push, sealed split or full repack. Consider kernel profiling for
full-budget decode after policy comparisons.
09:00 CET bebe1b5 full crossover 96/96 match, same binary auto 150.42,
no copy 149.47, fixed 154.76 (11/16 faster than auto). Session 60602
PID 71104 policy16 mirrors fixed/auto/nocopy then reverse. After done
replay metadata check_m5_cuda_policy.run(None,small=True) with launch
disabled, commit policy16 wrapper and JSON records. Session 7675 PID
35076 waits behind policy16.json then build-forkdoc.cmd and -Mode
forkdoc; fixed window paired CUDA global timer profile of baseline vs
combined candidate, both budgets. Check .stream-lab/forkdoc-build.log
and timestamps. Counters matched prior standalone profile metadata.
Commit *forkdoc*, build_m5_stream_fork.py, warmcli + runner after
verified. No other queue or service, publication, confirm, full repack.
09:10 CET b1558b1 16 GiB 96/96 match. Fixed 101.06, auto 98.44
(96.50 and 100.46), nocopy 100.44. Same panel only. Forkdoc
profile running 1/4 PID 35076 session 7675. After verification
commit *forkdoc*, build_m5_stream_fork.py, warmcli + runner with
suffix notes. New session 50441 PID 47708 waits behind successful
forkdoc.json to build and run -Mode latepub. Generated CUDA only,
one barrier moved from every victim to after entire loop (winner
reduction already has two barriers, records mutated by thread zero).
Source diff and reference exe hash checked. Fixed combo ABBA both
budgets requires exact non-timing counters including split misses
and output hashes. Check .stream-lab/latepub-build.log. No other
queue. No service, confirm, publication or full repack.
09:20 CET bba2dde forkdoc complete. Full base->combo exposed transfer
upper estimate 0.678->0.699 ms/decoded token, 16 3.121->3.148 ms
despite fewer side misses. No evidence of reduced exposed time.
Latepub session 50441 PID 47708 ongoing. Commit *latepub* on verified
completion. New session 21701 PID 7704 waits on latepub.json then
build-gridoc.cmd and -Mode gridoc. Same binary mirrored 128,64,32
transfer blocks per side fetch, 16 and full, fixed combo with exact
non-timing stats. Check .stream-lab/gridoc-build.log. Commit *gridoc*
and warmcli and wrapper after checks. No other queue. No services,
confirm, publication or full repack. Last user was debrief, no stop.
09:30 CET 75f1629 latepub rejected, full 154.72->152.00, small
gain mostly final control slowdown. Session 21701 PID 7704 starting
gridoc, 12 groups 16 first then full. Behind it session 4335 PID
62212 waits for gridoc.json then build-binsdoc.cmd and -Mode binsdoc.
Breakdown of CUDA fork times by trunk layer 0..27 and number of misses
0..20 on the same baseline/combined fixed controls. Verify per-request
conservation of all 49 buckets, report exposed upper estimates. Check
.stream-lab/binsdoc-build.log. Shared warmcli + wrapper now include
both, forkdoc metadata replay exact. Commit each only after verified.
No more queue, no service, publication, confirm or full repack.
09:39 CET gridoc session 21701 PID 7704 4/12; first 16 GiB 32-block
decode 102.10/102.12 vs 128 control 101.08 (partial only).
Queued session 4335 PID 62212 binsdoc not started yet. Enhanced its
generated base prefill marker and both arms' accounting: require 280
choices/prompt token, 570 per fixed verification round, 28 trunk
visits per draft. Report separate prefill, trunk and MTP fetch totals.
Prior CUDA forkdoc logs confirm counters on all 64 calls. Combo 16
prompt/trunk/draft 285787/347514/14494 and full 249479/118187/6908.
Check per-layer cost before any retention changes. No duplicate,
publication, service, confirm or full repack. Commit gridoc when
complete, binsdoc separately incl shared forkdoc/warmcli/wrapper.
09:51 CET 15e615f gridoc 192 matched calls. 16 GiB 32 blocks
102.11 vs 128 101.06 t/s. Full 64 156.72 vs 128 152.69, high
variance on 32/128. No default. Binsdoc session 4335 PID 62212
building/running, check .stream-lab/binsdoc-build.log. Commit
*binsdoc* and check_m5_cuda_forkdoc.py when verified. Queued behind
binsdoc.json session 62280 PID 29312 -Mode load4; same generated
binary mirrored 32 vs 16 blocks vs 16 with four independent vector
loads. GPU bit comparison of 3 actual experts in separate scratch
before requests. Check .stream-lab/load4-build.log. Shared runner
and gridoc already handle load4; original gridoc metadata replay exact.
No other queue. No service, publication, confirm or full repack.
10:00 CET 65fe2d2 binsdoc verified. Indices 1/2/4 account for
~28% / 33.5% of estimated exposure. More misses on those three
at full despite fewer globally. Load4 session 62280 PID 29312
underway 12 groups, commit *load4* after verified. New session
67150 PID 49580 queued behind load4.json for -Mode layercost
CUDA replay 8 short requests using base/combined separately measured
miss costs per layer, uniform/sqrt/linear weighting. Exact uniform
controls vs prior layercredit. Proxies only, require actual paired
E2E before claims. Runner layercost uncommitted. No other queue;
no publication, service change, confirm or full repack.
10:10 CET load4 session 62280 PID 29312 still active; layercost
session 67150 PID 49580 already behind. New session 73416 PID 69920
waits on layercost.json then auto generate and build -Mode costdoc.
Predeclared linear layer scale from baseline profiles vs uniform,
same fixed combo binary ABBA full then 16 on 16 additional disjoint
pinned code excerpts (293..1092 tokens). Inputs preverified. Scales
generated by CUDA replay; evaluate real decode separately from proxy.
See .stream-lab/costdoc-generate.log and costdoc-build.log. Commit
*load4*, layercost, then *costdoc* incl build_m5_stream_costinputs.py,
shared warmcli and wrapper after verification. No other queue or
service change, confirm, publication, full model pack.

10:21 CET. load4 complete f161e95 (192 matching requests, rejected
general unroll). CUDA layercost fd7c158: full combo proxy 319.47 to
270.67 ms with more misses. Not measured speed. Generated and compiled
costdoc, now running PID 69920 session 73416 owner stream-costdoc-69920.
Independent 16 sources, full then 16 GiB, uniform vs linear ABBA.
No other queue. Check bench/m5_stream_cuda_costdoc*.json, logs and
session on completion. Commit bench/*costdoc*, build_m5_stream_costinputs.py,
shared check_m5_cuda_warmcli.py and run_m5_cuda_unpack.ps1 with report.
Keep confirm sealed, no full repack. No service changes.

10:31 CET. costdoc full ABBA verified (64 matching hashes, pooled
151.42 -> 152.55 decode within noise). 73416 stopped exit 75 before
small, idle desktop 1842-2102 MiB exceeded resident16 start 1750.
Keep guard unchanged. New matched full CUDA profile costbins PID
64092 session 65366, base passed, weighted running. 58784 session
7261 waits for successful profile then tries costdoc resume if free
<1750 for up to 2 min. Check both sessions. Commit bench/*costbins*.json
with observed exposed ms/token and miss split, and *costdoc16*.json
plus summary if available. If still busy use full-only matched work
under normal guards. No other queue or service changes.

10:40 CET. Full costbins committed 5bbbd9d: observed exposed transfer
upper estimate 0.7871 -> 0.7612 ms/token. 7261 exited 75. GPU fell
to 1594 MiB idle, resumed costdoc 16 GiB on PID 62052 session 96512,
reuse verified full logs. Next queued PID 62160 session 63543 waits
for release, runs new -Mode w2skip once (CUDA real ReLU2/MXFP8 cold
W2 activation masks at 65/67 using wide and plus calibration only).
Theoretical traffic ceiling, not actual speed nor disk savings. Checks
one single-visit masked W2 projection per exposed expert for equality.
Collect sessions, inspect results, commit *costdoc16*.json and costdoc
summary if available, plus *w2skip*, run_m5_cuda_unpack.ps1 and report
once verified. If substantial, measure on GPU selective column staging
vs full continuous transfer with actual gather costs before promoting.
No change to services, main, confirm or full-pack gate.

10:54 CET. Sessions drained. W2skip/stage 08f214f, W2project/cold
7ec07d1, W2exact/tile/wide latest commit. Read suffix tail. 1024
matched cold visits, 19-36% time reduction. Next priority simulate
partial residency with per-pair validity mask, repeated experts
across real token streams, one and two positions, test on CUDA
against dense exact kernel, include valid hits + refill costs. Avoid
declaring partial weights complete. Build via py -3.13 -B
bench/build_m5_stream_w2tile.py then .stream-lab/build-w2tile.cmd
(already built). No service or full repack. costdoc 16 first two
runs committed, stopped 75 before completion, idle VRAM 1820 >1750.
Resume -Mode costdoc only if guard permits. No active queue.

11:05 CET. Sessions collected. ad382d0 W2 cache, 91e21d1 native
scatter, 72292f9 paired reuse, w2sum weighted parity latest. Read
suffix tail. Four-channel granularity best, native cache, no restore.
Two separate calibration traces 3360 positions match bitwise. No E2E
claim. Next implement generated CLI pilot for only layers 65,67
(verify actual B.layer mapped indices, no assumptions). Keep original
host pointers intact, add separate pinned W2 for two layers only.
Use a slot validity map reset by EVERY eviction (incl prefill and
draft), no stale partial accepted on nonfork paths. Audit engine/m5.cu
batch_place, k_fetchl, expert_products and experts_fork_b. Keep
dense control matched. Before broad CLI tests check actual generated
decode visits, overlap. No full repack. costdoc 16 remains A/B only,
idle 2373 MiB too high for resident16. No pending queue. GPU locks
unchanged. All commits local.

11:15 CET. Active standalone W2 CLI session 31951 PID 34048 lock
stream-w2cli-34048, full BAAB then 16 GiB if safe. First build
rejected by zero counters (after warmup). Fixed before graph capture
and dense during warmup via device flag. First valid arm committed.
Reads layers.64/.66 confirmed as 26/27. See suffix for protocol.
Collect 31951. If exit 75 inspect idle VRAM. Summarize full paired
results even if constrained arm deferred. Commit remaining w2cli
JSON. No other queue. Current guard 1750 for resident16 remains.
Next candidate if full is neutral: target high-exposure layers 1,2
after verifying their tensor prefixes and isolated mask density,
or remove unconditional second transfer by folding refill into
next demand before prefill. Keep confirm sealed, no service changes.

11:27 CET. w2cli full complete 6f14013, ambiguous effect. Dense
28-layer CUDA demand map ea11544 matched physical loads, repair
previously wastes bytes for 27/28 layers. New -Mode w2target BAAB
on layers 2,4 with only missing groups restored. First arm passed,
session 30044 PID 68424 stream-w2target-68424 active, no other queue.
After 4 full outputs expected exit 75 because w2map16 required and
not yet available. py -3.13 -B bench/report_m5_cuda_w2cli.py full w2target
then commit remaining JSON with results. For 16 GiB guard idle <1750
run -Mode w2map first then w2target. If desktop busy prioritize
measuring actual critical path of new W2 patch/repair (CUDA fork
instrumentation) or reducing unnecessary work on cache hits. Keep
service off, no full pack, no publication. Ignore unrelated files.

11:37 CET. w2target neutral full BAAB 1340972, w2clock paired
CUDA profile e2b3858. Profile found sparse stalls when misses 1-2
but helps >=3. 16 GiB map deferred (idle 1790+ vs 1750). Collected
sessions 30044, 56789, 12329 and build 77549. New gated generated
CLI running -Mode w2gate PID 37004 session 17006 full BAAB. Check
all 4 w2gatefull JSON, report_m5_cuda_w2cli.py full w2gate, then
commit bench/*w2gate*, shared check_m5_cuda_warmcli.py,
check_m5_cuda_w2cli.py, report_m5_cuda_w2cli.py,
run_m5_cuda_unpack.ps1, suffix. Check threshold counts vs clock
bins and repair subset on every request. Expected exit 75 after
full if w2map16/clock16 absent. When idle <1750 safe sequence
w2map then w2target then w2clock then w2gate. No other queue.
If neutral, prioritize different bottleneck rather than sweeping
more thresholds. No service changes, confirm still sealed.

11:48 CET. W2gate completed, neutral, committed 2aa2ae3. New
prefside session 72852 PID 29184 owner stream-prefside-29184
still active. Two profiled runs accepted and committed. Uninstrumented
ABBA full 2..5 running then 16 if guard permits. Use py -3.13 -B
bench/report_m5_cuda_prefside.py full. Commit remaining results.
MoE block times down 10.84% in initial instrumented pair. If TTFT
gain holds, validate on fresh costdoc panel by injecting new panel
from build_m5_stream_costinputs.py, compare vs costdocfull_0, include
quality and EOS validation before opt-in. No other queue or service.
Keep confirm sealed. No full model repack.

11:57 CET. Initial full prefill ABBA fba3b3b: 32/32 faster TTFT,
-9.66%, request 61.40 -> 65.21, decode flat. Both EOS gates 11/11
passed (7/11 exercise wide). Session 71528 PID 58400 owner
stream-prefcheck-58400 timing new BAAB 2..5 on second source panel,
then 16 if guard permits. Use py -3.13 -B bench/report_m5_cuda_prefcheck.py full prefcheck
and commit remaining JSON. Queued session 49870 PID 72372 waits for
full results then builds .stream-lab/m5_prefaudit.cu generated from
engine WITHOUT changing engine, runs -Mode prefaudit. Verifies
511/513/767/1280 against exacttail reference using route-record hashes
and paired GPU checks full. Inspect .stream-lab/prefaudit-build.log.
bench/run_m5_cuda_unpack.ps1 includes both prefcheck+prefaudit changes,
commit with bench/*prefaudit* and bench/check_m5_cuda_exacttail.py.
Only after validated results consider opt-in --prefill-side in pilot
engine/m5.cu using the exact audited file. Keep default off, avoid
breaking bench/build_m5_stream_prefside.py (currently hooks same
visual_side declaration, wide bool and experts_fork_b). Keep confirm
sealed. No services, no publication. No other queue.

12:08 CET 25 Dec. 2b2577d second panel full TTFT -5.75%, decode
-4.45% late regression; no exclusions. b1ccae9 pilot CLI opt-in
--prefill-side off by default, 991550 route choices per arm and
all outputs identical. Active PID 33072 session 20925 prefcompact
then prefrepeat queued in SAME process with guards, do not duplicate.
Report via py -3.13 -B bench/report_m5_cuda_prefcheck.py compact prefcheck
and repeat prefcheck when _0 through _5 present for each. Check telemetry
against final six slow tasks. Commit results and update suffix. Next
measure actual standalone CLI flag without extra cache policy on same
matched prompts, guard and memory caps. Keep confirm sealed, no full
repack, service changes or publication.

12:17 CET 25 Dec. 6f3b798 compact complete 32/32 faster TTFT -9.20%,
peak 14265 MiB, total +4.17%, decode neutral. PID 33072 session 20925
now prefrepeat running, report via py -3.13 -B bench/report_m5_cuda_prefcheck.py repeat prefcheck
and py -3.13 -B bench/report_m5_cuda_preftail.py repeat. Commit repeat
JSON and suffix once verified. PID 63584 session 11199 ALREADY queued via
Wait-Process for PID 33072 (until 12:38) conditional on both _5 files
then prefcold then prefsmall with guards. DO NOT DUPLICATE. New uncommitted
bench/check_m5_cuda_{prefcold,prefsmall,exacttail}.py and run_m5_cuda_unpack.ps1
for those tests. Fresh audited CLI per task, no tracing/retention, 96
max tokens, 4 prompts indexes 1,3,4,7 each four runs alternating ABBA
BAAB, results bench/m5_stream_cuda_prefcold{full,compact}_{i}_{k}.json
k=0..3. Write report for prefill, cold TTFT including load, decode and
matched counts. Commit after verified. Keep other unrelated files out.

12:25 CET 25 Dec. 1d59c0e full ABBA repeat TTFT -9.84%, decode
-0.31%, pooling BAAB and ABBA TTFT -7.79%, decode -2.43%, request
+3.31%. Prior late slowdown not reproduced, no samples removed.
Only queue PID 63584 session 11199 prefcold then prefsmall. First full
row success. Use py -3.13 -B bench/report_m5_cuda_prefcold.py full
then compact (when 16 files each). Commit cold runner, report, wrapper
and JSON for verified tests only, update suffix. No duplicate queue.
Next: staged diagnostic CUDA generator bench/build_m5_stream_halves.py
produced .stream-lab/m5_resident_halves.cu successfully via venv-mistral-common
-X utf8 -B (not venv-train). NOT YET COMPILED. Transfer W1, use third
CUDA stream to bring W2 while ordinary k_exp1 executes, rejoin before
k_exp2, only P==2, unchanged cache and projections. Need add 'halves'
and 'halvescompact' after 'prefsmall' twice in bench/run_m5_cuda_unpack.ps1
after staging cold wrapper separately. When no GPU measurement active,
run & .stream-lab/build-halves.cmd, inspect errors, then guarded modes
halves, halvescompact. New check_m5_cuda_warmcli.py changes and *halves*
files uncommitted pending CUDA tests. py -3.13 -B bench/report_m5_cuda_halves.py
full or compact after six rows. No changes to services or main repo.

12:36 CET 25 Dec. ac614d9 fresh standalone full 8/8 prefill faster
median paired -10.16%. Cold first token -0.47% median paired, no
startup claim. Pinned expert fill median 16.4s 64.87% of pooled TTFT.
Active PID 63584 session 11199 prefsmall. When all 16 compact rows
exist use py -3.13 -B bench/report_m5_cuda_coldphase.py compact
(validates logs + writes coldphasecompact JSON), commit compact
results and suffix separately. PID 68144 session 44345 ALREADY QUEUED
to wait for PID 63584, then guarded compile .stream-lab/build-halves.cmd
(log .stream-lab/halves-build.log) THEN -Mode halves and halvescompact,
see load("queuehalves"). DO NOT DUPLICATE. Wrapper modes already added,
warmcli checks GPU path. If failed inspect and repair. Report using
py -3.13 -B bench/report_m5_cuda_halves.py full then compact. Keep
halves files separate from unrelated layerpanel and reserve files.
Consider startup optimization via file I/O profiling if both budgets
show fill dominates, no changes to weights, services or main repo.

12:47 CET 25 Dec. ef0577f compact fresh-process prefill 8/8 faster
median paired -10.26%, cold first token -0.98%, 63.8% of TTFT expert
fill. c9639cf diagnostic W2 concurrent refill compiled + scored EOS
11/11 both arms. PID 68144 session 44345 still running -Mode halves
THEN halvescompact, do not duplicate. For each _5 completed run
py -3.13 -B bench/report_m5_cuda_halves.py full then compact, commit
remaining JSON and suffix. No speed conclusion until matched timings.
PID 69680 session 79939 already waiting on PID 68144 then guarded build
.stream-lab/build-ioorder.cmd (log ioorder-build.log), -Mode ioorder
only after halvescompact_5.json. See load('queueio'). Generated .cu
via py -3.13 -B bench/build_m5_stream_ioorder.py. Source metadata
shows all 59392 expert parts consecutive within 4 safetensors files,
lexicographic order (0,1,10,100...). Compare 3 file I/O strategies in
one full GPU CLI: stock, one copy per contiguous expert, then sorted by
shard and byte offset. Same checked destinations, GPU placement, prefill
overlap and MTP. 18 mirrored launches. After completion use py -3.13 -B
bench/report_m5_cuda_ioorder.py full. Commit *ioorder*, wrapper and
check_m5_cuda_exacttail.py separately. No production changes. No CPU
inference. No duplicate PID or GPU launches.

12:57 CET 25 Dec. 32660d9 W1 execution parallel to W2 refill full
ABBA 154.204 ->161.151 decode (+4.51%, 32/32 faster), incl TTFT
73.328 ->74.880. Compact 0..3, PID 68144 session 44345 still active,
first pair 92.28 ->95.86, wait for 4..5 then py -3.13 -B
bench/report_m5_cuda_halves.py compact then commit compact JSON + suffix.
PID 69680 session 79939 already scheduled to compile and run ioorder
after PID 68144 exits. IOORDER NOW INCLUDES two extra CUDA byte checks
of all experts (ioauditfull_single,sorted) before timings, not in
timing totals. Verify with report_m5_cuda_ioorder.py full. Wrapper
has ioorder, not halfaudit. No other queue. See previous checkpoint.
Next standalone CLI route check generated via py -3.13 -B
bench/build_m5_stream_halves.py --standalone into .stream-lab/m5_halfaudit.cu
(default off --split-refill requires prefill-side fixed 1 copy-min 0).
Uncompiled .stream-lab/build-halfaudit.cmd and new bench/check_m5_cuda_halfaudit.py.
Add 'halfaudit' after 'ioorder' twice in bench/run_m5_cuda_unpack.ps1,
compile and run guarded after ioorder. bench/check_m5_cuda_exacttail.py
includes BOTH fill and split options, avoid partial staging. Verify
candidate matches 991550 prior expert choices. Independent docs panel
still needed. No change to production or original engine files.

13:07 CET 25 Dec. b40e8f1 compact W1/W2 ABBA +3.88% decode
92.25->95.83 (32/32), +2.21% overall, peak 14263 MiB. 846e480
two standalone I/O variants passed GPU comparison for 49,627,004,928
bytes each, all 14848 experts, no weight changes. PID 69680 session
79939 still running 18 mirrored ioorder timings. At completion run
py -3.13 -B bench/report_m5_cuda_ioorder.py full then commit remaining
ioorderfull JSON and report script + suffix. Initial sorted fill ~8s
vs ~14-16s but require all launches incl outliers. No startup claim yet.
PID 58564 session 80551 ALREADY WAITING for PID 69680, see load("queueaudit").
If ioorderfull_7_5 exists it will compile halfaudit and halfdocs then
run -Mode halfaudit, halfdocs, halfdocscompact, guarded. DO NOT DUPLICATE.
Wrappers configured. Independent BAAB generated CLI docs panel without
costdoc prompts; report via & "$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe" -B bench/report_m5_cuda_halfdocs.py full
and compact when _3 complete. First verify m5_stream_cuda_halfaudit.json
contains exact 991550 routing decisions per arm. Uncommitted working
diff on check_m5_cuda_exacttail.py and wrapper now only split changes.
Remaining new *half* scripts and build_m5_stream_halves.py support
--standalone and --docs. No pilot engine integration until validated.
Do not touch unrelated layerpanel or reserve JSON. Keep confirm sealed.

13:16 CET 25 Dec. c02a592 completed all 18 mirrored startup trials.
Sorted original tensors: median expert fill 15.076 ->8.002 s,
fresh process TTFT 24.095 ->17.364 s (median paired -27.02%, 6/6).
Single copy alone inconclusive. Keep outlier and don't promote until
repeat. PID 58564 session 80551 running halfaudit (both binaries built;
first pair exact), THEN halfdocs, halfdocscompact. Panel SHA and task
intersections empty. See previous checkpoint for report commands and
991550 ordered choice check. After all gates, evaluate pilot integration.
PID 50324 session 4226 WAITING (load('queueread')) for 58564 exit and
halfdocscompact_3.json, THEN compile and run -Mode ioread. No duplicates.
New build_m5_stream_ioread.py staged .cu from mapped loader, compare
stock vs sorted vs sorted buffered overlapped reads directly to pinned
destinations (one outstanding per worker). Each candidate separately
checked bytewise on GPU before 18 trials. Page faults and process I/O
counters, not physical disk bytes. py -3.13 -B bench/report_m5_cuda_ioread.py
when complete. No pilot engine changes yet. Working copy exacttail and
wrapper combine split + ioread flags, stage deliberately. Avoid unrelated
layerpanel files. No services or original changes or publication.

13:27 CET 25 Dec. c08b11d split CLI audit passed 991550 ordered
GPU choices per arm. 3482d3c full independent BAAB decode 155.365
->162.195 (+4.4%, all 32 faster). Combined 64/64 full wins across
two disjoint panels. Still running halfdocscompact PID 58564 session
80551, report with & "$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe" -B bench/report_m5_cuda_halfdocs.py compact
when _3 ready. Commit compact JSON and suffix. PID 50324 session 4226
is ALREADY WAITING (timeout 13:46 CET) then guarded compile + run ioread
when compact done. No other queue. See previous checkpoint.
Prepared combined candidate via py -3.13 -B .stream-lab/stage-combined.py
based on .stream-lab/m5_halfaudit.cu. File .stream-lab/m5_combined.cu
has default-off --file-order sorted coalesced reads + --split-refill
and rejects absent GPU placement, not yet compiled. When ioread finishes
and guards permit, compile & .stream-lab/build-combined.cmd then guarded
-Mode combined (8 CLI audits) then comboct, comboctcompact, standalone
exact-tail vs adding prefill-side + split-refill + file-order in one
binary. Use py -3.13 -B -c "import sys;sys.path.insert(0,'bench');from report_m5_cuda_prefcold import report;report('full',True)"
and compact. No runner queued for combined yet. Wrapper & exacttail
diff include both ioread + combined. Promote exact audited .cu only
after gates, update generators (halves flags, ioorder injection and
w2cli indentation) to keep them functional. Keep unrelated files out.

13:38 CET 25 Dec. f010ca9 independent compact BAAB +3.94% decode.
Pooled across both 16-task panels (each task twice per budget), 128
of 128 decode comparisons faster: 154.78 ->161.67 full and 91.68 ->
95.27 compact. af272ce GPU verified 49,627,004,928 bytes each
for sorted and explicit buffered reads. PID 50324 session 4226 active
ioread 18 launches. When _7_5.json complete use py -3.13 -B
bench/report_m5_cuda_ioread.py then commit ioreadfull JSON + report
and suffix. PID 69556 session 41973 ALREADY WAITING (load('queuecombined'))
for 50324 exit then guarded compile .stream-lab/build-combined.cmd
and -Mode combined then comboct then comboctcompact. DO NOT DUPLICATE.
See previous checkpoint regarding combined candidate and promotion.
Timing data now include evidence of file order, fork count, split sites
and expert fill duration. Check combined report via py -3.13 -B -c
"import sys;sys.path.insert(0,'bench');from report_m5_cuda_prefcold import report;report('full',True)"
and compact. Working diff on exacttail and wrapper now only combined
changes. No production, service or main folder changes.

13:48 CET 25 Dec. 757fb9f ioread full 18 trials, median paired TTFT
-24.59% ReadFile vs stock (6/6), -13.65% sorted mapped vs stock (4/6),
3/6 head to head. Keep both data sets. PID 69556 session 41973 ACTIVE
-Mode combined route audit (first pair passed), then comboct, then
comboctcompact. PID 66268 session 62638 ALREADY QUEUED via
load("queuecompactread") after PID 69556 exit if all rows exist to
run -Mode ioreadcompact, reversed loader order. No duplicates.
Use previous checkpoint combined report commands, py -3.13 -B
bench/report_m5_cuda_ioread.py compact after all 18 compact IO trials.
Combined .cu SHA256 79E70DD8C9B8616ED27CBFEBD0F96F1EF3B83049955A6645D2AF9C7970B7551A.
Fixed marker collision BEFORE compiling. Prepared adjusted builders in
.stream-lab/post-combined via .stream-lab/prepare-builders.py. Generated
sources there successfully against combined candidate, no GPU test of
adjusted builders yet. When gates pass copy unchanged audited .cu into
pilot engine/m5.cu and ONLY four updated build_m5_stream_{halves,w2cli,
ioorder,ioread}.py from post-combined to bench; other files are stale
copies. Update build_m5_stream_combined.cmd to stage engine source.
Wrapper diff includes ioreadcompact too. Leave unrelated files alone.

13:58 CET 25 Dec. b3c64b4 combined candidate reproduced identically
from checkout, passed CUDA audit 991550 ordered choices per arm and
matched all outputs. PID 69556 session 41973 ACTIVE comboct full
then comboctcompact. Report when 16 each using py -3.13 -B
bench/report_m5_cuda_combined.py full (then compact), commit JSON,
report and timing runner changes. PID 66268 session 62638 ALREADY
WAITING for 69556 exit before ioreadcompact. No duplicates.
New check_m5_cuda_comboeos.py and comboeoscompact + wrapper modes
prepared to verify combined binary directly through EOS and compare
11 scored responses with two prior GPU references. NOT queued yet.
When PID 66268 holds stream-ioreadcompact-66268 lock, use
await eval(load('ps'))(load('queueeos'),1000) once for those modes.
Report with py -3.13 -B bench/report_m5_cuda_combined.py full --eos
then compact --eos. See 13:48 checkpoint for pilot integration.
Now bench/build_m5_stream_combined.py is tracked, replace with minimal
stage from promoted engine file when ready. Worktree wrapper combines
comboct + ioreadcompact + comboeos modes, stage only verified parts.
14:02 CET 25 Dec. 667833a full combined fresh-process GPU CLI timing
16 launches, matched 991550 choices per arm. Full 27225 MiB, total
24.49 -> 19.1859 s 6/8 faster; prefill -10.31%, decode 139.55 ->
144.29 tok/s 8/8 each. File cache not flushed. PID 69556 session
41973 comboctcompact active 4/16 at 14:01:34. PID 66268 session
62638 still queued. Follow prior checkpoint for queueeos ONCE when
66268 owns lock. No promotion or full pack. Confirm still sealed.
14:09 CET 25 Dec. b05074f compact combined fresh launches passed
16/16, session 41973 exit 0. Peak 14235 MiB. Process -> last token
25.377 -> 19.743 s (-22.20%, 6/8), prefill -10.19% and decode
86.65 -> 89.78 (+3.61%) 8/8. No claim for native 5080.
PID 66268 session 62638 active ioreadcompact, sorted GPU byte audit
saved. PID 70956 session 11747 ALREADY queued via queueeos to wait
for 66268, require final timing file and idle, then comboeos full
and compact serial. Do NOT duplicate. Next report_m5_cuda_ioread.py
compact after 18 trials, commit IO scripts/results; then combined
--eos per prior checkpoint. Keep confirm sealed. No integration yet.
14:20 CET 25 Dec. 98b4193 compact IO checks and reversed trials
session 62638 exit 0. Both CUDA byte audits passed. Read vs stock
TTFT median paired -34.43%, 6/6, sorted vs stock +5.15%, 2/6.
Explicit buffered reads won 12/12 vs stock across both budgets.
Not measured with split yet. Keep sorted opt-in only. PID 70956
session 11747 active comboeos full (first code passed) then compact.
Do not duplicate. Follow prior checkpoint for reporting, integration
and builder updates. Next use updated build_m5_stream_ioread.py
from promoted engine, distinct exe m5_splitread.exe, extend exacttail
capture loader and split allowlists and site verification for this
binary, without --file-order since diagnostic implements layout.
Use new result paths and check CUDA bytes before timing. No full pack.
14:34 CET 25 Dec. 910e356 pilot CLI opt-in split refill and file
ordering promoted from identical audited .cu (79e70dd8...), EOS
11/11 per budget, 794 tokens each, 27189/14156 MiB, session 11747
exit 0. No defaults, services, original weights or confirm changed.
Updated four builders and combined staging. Reproduced diagnostic
source and compiled bench/build_m5_stream_splitread.cmd via
.stream-lab/build-splitread.cmd after build_m5_stream_ioread.py.
PID 58268 session 86537 ACTIVE splitread full then splitreadcompact
under guarded runner sequentially. Do NOT duplicate. Both budgets
have separate sorted/read GPU audits then 18 mirrored stock/sorted/
read trials with --prefill-side and --split-refill enabled in all.
Report after each via py -3.13 -B bench/report_m5_cuda_splitread.py
full (then compact). New direct read-vs-sorted report also verified
against earlier ioread data. Stage splitread scripts, exacttail,
ioorder check + report, wrapper, CMD and *splitcheck*json plus
*splitread*json when verified. Leave layerpanel etc alone. If read
reliable, prepare opt-in --file-read candidate with scoped Win32
handles, fail on bad spans or short reads, compare against baseline
and EOS before promotion. No full pack.
14:40 CET 25 Dec. PID 58268 session 86537 ACTIVE splitread full
9/18, both GPU byte audits saved, compact follows. No duplicates.
New staged candidate bench/build_m5_stream_fileread.py + cmd uses
ReOpenFile on the same validated file, scoped handles, one event per
worker, explicit offset, strict byte count, --file-read implies
--file-order. Source generated, not built or promoted yet.
PID 61492 session 20803 ALREADY WAITING for PID 58268 exit, then
reports full AND compact, requires >=5/6 wins with negative median
paired TTFT each vs stock, clean idle, expected engine hash. If met
compiles via .stream-lab/build-fileread.cmd then guarded fileread
GPU route audit. See load('filereadq'). Exit 75 on unmet criteria.
When committing splitread stage bench/check_m5_cuda_exacttail.py
and bench/run_m5_cuda_unpack.ps1 from corresponding .stream-lab/
pre-fileread-<name> snapshots via git hash-object -w --stdin (text
LF normalized) then update-index --cacheinfo; preserve working files
with extra fileread edits. Also stage report_m5_cuda_splitread.py.
Next when fileread passes add prefCold/eos runners for candidate
under unique names. No default changes. Confirm sealed.
14:50 CET 25 Dec. e7bd025 splitread full committed. 18 runs, both
CUDA audits matched. Read vs stock median paired TTFT -25.53% 6/6,
read vs sorted -12.18% 3/6. PID 58268 session 86537 compact 5/18.
Next report_m5_cuda_splitread.py compact and commit *splitcheckcompact*
and *splitreadcompact* JSON + notes. PID 61492 session 20803 queued
build and GPU route audit after 58268 ends and both budgets pass.
PID 58496 session 15034 ALREADY waits for 61492 and matching final
fileread.json before readct, readctcompact, readeos, readeoscompact
serially via guarded runner. See load('readctq'). Do not duplicate.
New files parse, both prior combined reports still verified. Run
py -3.13 -B bench/report_m5_cuda_combined.py full --file-read
(add --eos after 11 answers, repeat compact). At audit commit stage
bench/run_m5_cuda_unpack.ps1 from .stream-lab/pre-readct.ps1 via
git hash-object as above, plus build_m5_stream_fileread.py/cmd,
check_m5_cuda_{exacttail,halfaudit,fileread}.py and audit JSON.
Never promote until new evidence verified. Confirm sealed.
15:01 CET 25 Dec. 8cad4d7 compact splitread passed. Buffered read
TTFT vs stock -35.51% 6/6 vs sorted -36.11% 4/6, peak 14234 MiB.
f67373d standalone --file-read compiled and audited, matched all
991550 ordered choices per arm and prior combined hashes/chunks/
misses. Sessions 86537 and 20803 exited 0. PID 58496 session 15034
ACTIVE readct full then compact, readeos full then compact. Do not
duplicate. See load('readctq'). Report with py -3.13 -B
bench/report_m5_cuda_combined.py full --file-read then compact and
--eos after each 11 scored answers. Source .stream-lab/m5_fileread.cu
SHA 29EDE9878084ED0024D6FA70616D05655422E73DD04907FE196B6908D8FFD513.
Staged TWO post-promotion builders under .stream-lab/post-fileread/
bench/build_m5_stream_{fileread,ioread}.py generated sources OK
in isolation. If gates pass copy ONLY those two and audited .cu
to engine/m5.cu (ensure clean, verify hash). Optional followup CUDA
byte audit of revised diagnostic using the new production handles.
No default changes or promotion yet, confirm sealed.
15:10 CET 25 Dec. 78d8005 full reader pilot timings pass, 8/8
all metrics, mean process to last 24.350 -> 14.784 s (-39.29%),
decode +3.45%, peak 27268 MiB. PID 58496 session 15034 now active
readctcompact then readeos and readeoscompact. Do NOT duplicate.
Report per prior checkpoint, commit compact timings then EOS
scripts/results using wrapper snapshot .stream-lab/pre-readbytes.ps1
via git hash-object (the working tree adds two readbytes modes).
PID 67252 session 95606 ALREADY waiting for 58496, requires both
--file-read --eos reports and idle then compile diagnostic and run
readbytes and readbytescompact. See load('readbytesq'). New shared
m5_stream_fill_audit.py injects 43 lines only directly into staged
reader; old m5_ioread.cu regenerated byte-identically after refactor.
After both byte checks pass commit diagnostic changes then promote
as per 15:01 instructions, keeping new bench/build_m5_stream_ioorder.py
and shared module. Never copy stale ioorder from post-fileread.
No changes to defaults or confirm.
15:20 CET 25 Dec. ac809ca compact timings passed 8/8 all metrics.
TTFT -40.42%, process to last 24.881 -> 15.230 s (-38.79%),
decode 86.61 -> 89.59, 14234 MiB. PID 58496 session 15034 active
readeos then compact. PID 67252 session 95606 queued readbytes and
readbytescompact. See prior checkpoint. For readbytes commit stage
wrapper via .stream-lab/pre-balanced16.ps1; EOS via pre-readbytes.
New PID 34252 session 99443 ALREADY waiting for 67252 and successful
byte checks then idle <2100 MiB to run balanced16 mode (load balanceq).
No duplicate. ABBA 65 vs 78 slots/layer, same frozen halfdocs exe
SHA matched, same retention, prefill and split on 16 resident docs,
whole GPU strict <16384 MiB. New check/report_m5_cuda_balanced16.py
and edits check_m5_cuda_{warmcli,mtptrace,halfdocs}.py + wrapper,
syntax checked only. Report via py -3.13 -B bench/report_m5_cuda_balanced16.py.
If approval gates pass promote staged reader as above independently
of balanced16, since the latter uses frozen resident executable.
Leave layerpanel and other unrelated files alone. No full pack.
15:30 CET 25 Dec. Sessions 15034 and 95606 exit 0. 875dea2
--file-read passed 22/22 scored EOS (794 tokens per budget), de8e8ff
both GPU byte checks exact 49627004928 each, peak 27202 and 14168
MiB. f1a8f7b promoted audited source to engine/m5.cu, hash verified
after restaging. Optional CLI only, unchanged defaults. Post builders
regenerated audit and I/O diagnostic sources in isolation. No more
reader gates pending. PID 34252 session 99443 now ACTIVE balanced16
ABBA, first launch at 15:30:07, no other jobs queued. After exit
py -3.13 -B bench/report_m5_cuda_balanced16.py and commit only
balanced16 scripts, results, halfdocs/mtptrace/warmcli/wrapper
and notes. If clear improvement check 78 slots on independent
halves resident panel, use existing same guard 2100 idle/16384 cap
and compare to original 65 slots, including scored answers.
Original weights, confirm and unrelated layerpanel files untouched.
15:40 CET 25 Dec. e09baa7 verified resident 16 GiB 65 -> 78
slots/layer +8.05% decode 94.59 -> 102.20 tok/s 32/32 faster,
-12.1% decode misses, +4.30% overall, peak 15456 MiB. Session
99443 exited 1 only in reporter due to eager Torch import; fixed
lazy imports and reran report against all original GPU records.
PID 57804 session 17399 ACTIVE balancecheck; first scored launch
passed 11/11 EOS, 15333 MiB, now BAAB on disjoint 16-doc panel.
No queue. On completion py -3.13 -B bench/report_m5_cuda_balancecheck.py
checks both panels and pooled timings. Commit balancecheck scripts
and JSON, report_m5_cuda_balanced16.py, check_m5_cuda_halfdocs.py,
check_m5_cuda_warmcli.py, wrapper + notes. Leave layerpanel etc.
Next candidate if positive: 78 slots on 16 GiB actual promoted
--file-read CLI split + prefill vs 65 (no diagnostic retention),
ABBA timings same prompts against readctcompact refs and 11 EOS.
Guard 2100 idle, 16384 whole-card peak. No defaults or full pack.
15:50 CET 25 Dec. 0afb10d independent 78-slot test passed. Session
17399 exit 0. Pooled two panels 64/64 faster, 94.55 -> 102.08
decode tok/s (+7.96%), overall +4.38%, misses during decode -11.88%,
peak 15456 MiB. 11/11 complete scored answers matched.
PID 58008 session 54311 ACTIVE cacheeos: standalone promoted reader
binary without diagnostic retention, 78 slots. PID 70588 session
24765 ALREADY queued for after EOS and idle -> cachect 16 fresh
launches alternating 65/78, same exact-tail, file-read, prefill-side
and split-refill. No duplicate. See load('cachectq'). Report via
py -3.13 -B bench/report_m5_cuda_cachect.py --eos-only then without
--eos-only. After both pass commit cachect + cacheeos scripts and
records, check_m5_cuda_{comboeos,mtptrace,exacttail}.py and wrapper.
If timing still active, wrapper .stream-lab/pre-cachect.ps1 is the
EOS-only snapshot. Keep unrelated layerpanel files unchanged.
Next priority after confirmation: test retained per-layer frequency
policy on promoted CLI, paired 78 slots and full, as opt-in only,
or test cache sensitivity to long context before advising settings.
No full pack, no publication. Confirm sealed.
16:03 CET 25 Dec. e22425e sessions 54311 + 24765 exit 0.
Actual reader 78 slots passed 11/11 EOS, 8/8 faster decode
88.58 -> 95.19 tok/s (+7.46%), peak 15595 MiB, TTFT unchanged.
No defaults. New isolated prompt retention candidate from wide
eviction and shared halfdocs finish_prompt. Compiled (unused wbest
warning), PID 63976 session 62435 ACTIVE promptkeep then keepcompact
(78) then keepfull (206) sequential guarded, see load("keepqueue").
First control passed. This compares zero vs scaled credit on the same
wide kernel, NOT the production eviction kernel. No duplicate.
py -3.13 -B bench/report_m5_cuda_promptkeep.py audit then compact
and full when ready. Commit promptkeep scripts, shared kernel,
build_m5_stream_dockeep.py, exacttail, wrapper and valid records,
leave unrelated layerpanel files. If favorable, need comparison to
actual stock and scored EOS before promotion. --prefill-side
currently intentionally limited to 1280; no longer context claims.
No full pack, no publication, confirm sealed.
16:09 CET 25 Dec. 37a659c 991550 ordered choices per arm matched,
audit peak 27258 MiB, fewer total misses on all four prompts (full).
PID 63976 session 62435 ACTIVE keepcompact then keepfull. After
16 launches each run py -3.13 -B bench/report_m5_cuda_promptkeep.py
compact then full, commit timing JSON + notes. No duplication.
PID 8152 session 27233 ALREADY waiting for 63976 then guarded
keepstockfull and keepstockcompact sequentially. See load('keepstockq').
New --stock option in report_m5_cuda_promptkeep.py and corresponding
runner compare production m5_fileread.exe against wide + retention
directly with mirrored order reversed. Check each arm against prior
miss counts, output and choices. Both sides use split refill,
prefill side, exact-tail, file-read. Cap 78 places/layer for compact.
Pending scored EOS if favorable stock timings. No promotion without
actual improvements and quality parity. Keep confirm sealed.
16:19 CET 25 Dec. 15beb65 isolated retention compact +1.86%
95.14 -> 96.91 tok/s, 8/8. PID 63976 session 62435 ACTIVE keepfull.
An anomalous sv513 control took 1.172 s vs 0.666 s, do not discard.
Added median paired and leave-one-pair-out range to reporter. Prefer
these to the pooled estimate if outliers inflate it. PID 8152
session 27233 ALREADY queued for keepstockfull and keepstockcompact.
PID 60172 session 95236 waits for 8152 (35 min) then only runs
keepeosfull and/or keepeoscompact on favorable --stock comparison
(>=6/8 faster and nonnegative effects even dropping any one pair).
See load('keepeosq'). No duplicate. bench/run_m5_cuda_unpack.ps1
snapshot .stream-lab/pre-keepeos.ps1 for staging just --stock
wrapper modes. No new defaults, publication or full pack.
16:29 CET 25 Dec. 4bd3476 isolated full retention 8/8 faster,
median paired +6.58%, range dropping one pair +6.18..+15.99%.
Pooled +14.50% inflated by retained 1.172s sv513 control. Do not
use pooled as headline. Session 62435 exit 0. PID 8152 session 27233
ACTIVE keepstockfull then keepstockcompact; report with py -3.13 -B
bench/report_m5_cuda_promptkeep.py full --stock then compact --stock.
Commit runner, keepstock scripts and wrapper via pre-keepeos snapshot,
plus verified records. PID 60172 session 95236 queued guarded
keepeosfull and/or compact on favorable arms only as above, no
duplicate. New py -3.13 -B bench/report_m5_cuda_keepeos.py full
then compact checks 11 scored answers against original and reader.
Actual rollout should preserve stock place_core default: candidate
currently replaces it unconditionally. Consider a separate CLI build
with explicit --prompt-keep or templated dispatch for k_place and
k_pickplace including mb.layer MTP path. Validate against stock and
avoid perturbing isolated benchmark builders. No promotion yet.
16:40 CET 25 Dec. 5a03dec and 3db98eb stock comparisons complete
session 27233 exit 0. Full 7/8 wins +3.74% pooled, median +6.31%,
leave-one-out +2.82..6.99%; prompt plus decode only -0.15%.
Compact 8/8 +1.97%, median +1.78%, prompt plus decode -0.59%.
PID 60172 session 95236 ACTIVE keepeosfull then compact. After
both complete check py -3.13 -B bench/report_m5_cuda_keepeos.py
full and compact then commit EOS scripts + records plus comboeos
and wrapper via .stream-lab/pre-keeplong.ps1 snapshot.
PID 2928 session 61380 ALREADY waiting for 60172 and matching EOS
both budgets then guarded keeplongfull, keeplongcompact. See
load('keeplongq'). Four pinned docs indices 0,5,10,15 from halfdocs
verified manifest; 256-token paired stock crossover. Report via
bench/report_m5_cuda_keeplong.py full then compact. Pending verification
of actual long launches. No engine promotion, no publication, confirm
sealed. No other queue or duplicate.
16:50 CET 25 Dec. 0d4e898 session 95236 exit 0. Prompt retention
passed 11/11 scored answers for both 78 and 206 slots (794 tokens
each) vs prior reader. PID 2928 session 61380 ACTIVE keeplongfull
first control passed, then keeplongcompact. No duplicate or other
queued jobs. Report via py -3.13 -B bench/report_m5_cuda_keeplong.py
full then compact; stage exacttail, keeplong scripts, wrapper + data.
Next high-impact target: engine/m5.cu batch_width_at lines 4625-4647
returns zero after M5_TOPK=2048, so spec_read reverts to single steps.
Generated isolated bench/build_m5_stream_sparseprobe.py + .cmd,
.stream-lab/build-sparseprobe.cmd not built yet. Only change after
2048 is optional 4-row spec_read using existing GPU mask path and
round_capacity (bVR=4), not --prefill-side which caps 1280. Need
runner for fresh full budget 206 slots, file-read, fixed 1 MTP, no
prefill-side or split-refill. Use 2112 tokens from pinned docs with
manifest hashes checked; 4x512 then 64 singles vs 16x4. Compare
fresh GPU greedy and route-record before timing (group ordered
expert IDs by layer on GPU since chunks differ; include MTP). Fail
closed on drift. Compile after active timing under idle guards.
No changes to engine, confirm or full pack.
17:00 CET 25 Dec. 2f314fc full retention vs buffered reader on 256
output tokens. Pooled decode +0.86%, average prompt plus decode
+0.20% time. No promotion. PID 2928 session 61380 ACTIVE compact
16 launches; py -3.13 -B bench/report_m5_cuda_keeplong.py compact
after completion then commit compact JSON + notes.
PID 59052 session 93698 ALREADY waiting for 2928 then guarded build
and -Mode sparseprobe. See load('sparseq'). No duplicate. New inputs
via venv-mistral-common bench/build_m5_stream_sparseinputs.py pinned
code 2112 + Swedish README 2305. Manifest created. Isolated control
and 4-row candidate after position 2048. Each pair uses fresh GPU CLI,
guarded full capacity 5974 with --file-read, no --prefill-side.
check_m5_cuda_sparseprobe.py compares ordered per-layer expert IDs incl
MTP via stable CUDA sort in fresh subprocess after each pair; no timing
claims on traced launches. Stop on route or output drift; inspect
layer-wise disagreement on GPU and save negative if so. If both pairs
pass, add no-trace ABBA comparing 64 generated tokens against frozen
audit references using capture(owner,item,width,False). No change to
engine, confirm or full pack.
17:10 CET 25 Dec. 3a797aa compact retention at 256 outputs +0.83%
decode, prompt plus decode -0.54%, no promotion. da1bf76 sparseprobe
audit passed all 611880 and 665920 ordered choices by layer on GPU,
both 64-token hashes matched. Sessions 61380 and 93698 exit 0.
PID 26416 session 80257 ACTIVE -Mode sparsect mirrored 8 untraced
launches each English code 2112 + Swedish README 2305. First record
saved. No duplicate or other queue. After 16 launches run py -3.13
-B bench/report_m5_cuda_sparsect.py then commit sparsect scripts,
wrapper, JSON and notes. If useful test 8/16-row sparse prefill:
isolate attention scratch capacity from verifier state via replacing
round_capacity() in engine/m5.cu lines 3606..3614 and capacity checks
4457 and 4501 in generated diagnostic ONLY; inspect all buffer sizes
and mask kernels first. Do NOT widen draft/snapshot capacity. Compare
same 2112/2305 ordered CUDA routes and outputs against frozen width 0
before timing. Keep existing binary and audit unchanged. No promotion,
full pack, service or confirm changes.
17:21 CET 25 Dec. e62fc7c session 80257 exit 0. Untraced four-row
GPU sparse prefill vs scalar improved all eight pairs. 2112 input
7.103 -> 6.845 s; 2305 input 8.954 -> 7.703 s, median -12.43%.
Cold TTFT noisy. New isolated sparsewide build widens attention
scratch only to 32 rows, no MTP/snapshot change. NVCC session 41913
exit 0. PID 18896 session 65021 ACTIVE sparsewide GPU audit, width
0/4/8/16/32 on both pinned inputs vs original scalar route records.
After successful exit 0 ONLY, run guarded bench/run_m5_cuda_unpack.ps1
-Mode sparsegrid when idle, no other queue. Prepared scripts with
balanced Williams order for widths 4,8,16,32 on 2305 input.
Report via py -3.13 -B bench/report_m5_cuda_sparsegrid.py.
Stage audit wrapper via .stream-lab/pre-sparsegrid.ps1 snapshot,
bench/check_m5_cuda_sparseprobe.py and sparsewide build/check files
plus JSON. Stage check_m5_cuda_sparsect.py with grid scripts later.
On failure inspect drift on GPU, no timing unverified widths. No
promotion or default changes. Keep confirm sealed.
17:30 CET 25 Dec. 12fbf98 sparsewide full session 65021 stopped on
nvidia-smi failure 0xC000012D at 2305 control after all 5 widths
2112 verified. Guard killed child. Idle free commit ~84 GiB, added
commit_gib check in guarded_cli and sparseprobe (90 full / 72
compact preflight, 6 in-run). Do not restart full at this headroom.
No pagefile, services or unrelated processes changed.
PID 61056 session 63722 ACTIVE guarded -Mode sparsewide16 new series
1885 slots, 16384 MiB cap. First scalar matched 611880 choices,
peak 14282 MiB. No queue. Wait for successful exit 0 only, then
start & bench/run_m5_cuda_unpack.ps1 -Mode sparsegrid16 if idle
and unlocked. Never run sparsegrid full without full 2305 audit.
Report py -3.13 -B bench/report_m5_cuda_sparsegrid.py --compact.
Commit sparsewide16 JSON after success. Grid scripts uncommitted
including check_m5_cuda_sparsect.py/report_m5_cuda_sparsect.py,
wrapper, both grid launchers + report. Old sparsect controls still
verified. If audit fails inspect failed arm, preserve negatives.
No original weights, defaults, services or confirm changes.
17:40 CET 25 Dec. Session 63722 passed exit 0. 0848a06 committed
10/10 compact audits including output + all ordered CUDA choices,
14337 MiB peak. Guarded -Mode sparsegrid16 running PID 71900
session 19827, first of 16 timings width 4 8.501s 14244 MiB.
No queue. Collect session, includes --compact report after success.
If near end wait to finish. Commit grid scripts and evidence as above.
Then validate on independent longer prompts incl code/tools with
separate filenames and matched GPU reference before promotion.
Full budget blocked by commit headroom. No confirm or weight changes.
17:51 CET 25 Dec. 19827 exit 0. 6e01b05 committed grid16. 2305
widths 4/8 practically tied 271.26/271.82 tok/s; 16,32 slower.
Generated --long inputs 2499 code EN + 2560 MCP code SV (not tool calls).
New guarded -Mode sparselong16 verifies scalar vs 4 and 8 ordered choices
before 36 balanced timings (six permutations per length), resumable.
64201 captured first scalar 720810 IDs then 75 guard; retry same guard,
2240 MiB desktop above 2200 compact threshold. No thresholds changed.
Session 64265 PID 60568 waiting up to 288s for 3 idle samples then same
mode and py -3.13 -B bench/report_m5_cuda_sparselong16.py. Check session
before doing anything. No other queue. If 75 resume when safe as above.
Commit bench/build_m5_stream_sparseinputs.py, bench/run_m5_cuda_unpack.ps1,
bench/*sparselong*.py, bench/*sparselong*.json and m5_stream_suffix.md
after verification only. No full-budget restart at current commit headroom.
18:00 CET 25 Dec. 444b220 committed pinned --long manifests, old
token hashes reproduced. 64265 + 85432 exited 75 after 2499 passed
720810 choices both widths vs scalar, 2560 scalar only, idle desktop
fluctuating 2073-2412 MiB. Added up to 60s compact preflight per capture
in check_m5_cuda_sparseprobe.py for idle memory only (unchanged 2200
threshold, busy, pause, lock checks every 5s). Report checks all six
permutations + direct 8 vs 4. Session 28450 PID 78576 via load("long")
waiting up to 288s outside lock then -Mode sparselong16, report after
success. No other queue. Poll before any new work. Commit as above plus
bench/check_m5_cuda_sparseprobe.py when verified. If desktop stays above
limit do not relax; work on independent sparse scheduling implementation.
18:10 CET 25 Dec. 28450 exited 75 Windows commit preflight 73391
MiB < 72 GiB. Guard unchanged. 17263 PID 31188 via load("long2")
bounded preflight outside lock (3 samples <2200MiB and >74 GiB commit)
then -Mode sparselong16, report. Desktop hovering 2253 MiB. Check
session before more work. Resume if safe. No queue.
fb3d5d1 separate sparsefork diagnostic built successfully session 97175.
Next after long: -Mode sparsefork16 (8 traced controls) runner ready but
untested. No engine changes. New overlap kwarg check_m5_cuda_sparseprobe.py
requires 112 forks and >=28 splits, false default checks no forks/sites.
Wrapper now contains BOTH sparselong16 and sparsefork16, include both
when staging or stage selectively. No performance claim until verified.
If still above compact launch limit, consider independent small CUDA
cache simulation on verified route traces under guard, not a CLI launch.
18:20 CET 25 Dec. 17263 exit 75 preflight. 6645f96 guarded CUDA
sparsecache and sparseknee both exit 0. 13 compact + 5 full CLI miss
counts reproduced. 2305 sparse width16 +43.7% fetches vs 4 at 1885
slots; ranking reverses at 2204. 2499 always 4 fewer than 8 for
65-78 slots/layer. Traffic only. No timing or memory claims.
Desktop dropped to 2074 MiB. Session 66807 PID 2104 via load("long2")
preflight then -Mode sparselong16 and report; poll first. Still no
other queue. Next sparsefork16 as above. If blocked consider CUDA replay
of alternative intermediate widths from verified ordered prompt routes.
No thresholds relaxed, confirm sealed.
18:30 CET 25 Dec. Active session 66807 PID 2104 guarded sparselong16,
12/36 untraced launches so far. 7174d91 verified all six controls,
including 2560 737320 choices and identical output. No queued runs.
If 75, check headroom before resuming via load("long2"). Commit
bench/report_m5_cuda_sparselong16.py, bench/*sparselongtime16_*.json
and suffix after exit 0. No early claims from partial timing data.
Next -Mode sparsefork16 now includes 8 audits then 16 balanced timings
on 2305 + report. Wrapper's only remaining new mode is sparsefork16.
Stage bench/{check,report}_m5_cuda_sparse{ct,fork16}.py plus
bench/check_m5_cuda_sparseprobe.py, wrapper + fork JSON/docs only after
verified; old sparsegrid --compact report still passes. No limits changed.
18:40 CET 25 Dec. 66807 exit 75 on idle VRAM at 18/36 timings.
56083 exit 0 CUDA rebatching committed 499efa6. All 16 controls reproduced
exactly. Width 10 fewer sparse fetches than 4 on 4/4 inputs (small
on 2112); width 12 mixed. No speed claim. Later try separate generated
binary from sparsewide accepting 10/12 using generic linsb fallback,
check memory and GPU parity incl misses vs replay before timing.
Session 26101 PID 49816 active guarded sparselong16 resume via load("long2"),
rechecking audits. Poll first. No queue. Next sparsefork16 and commits
as above. No changes to memory limits or defaults. Retain all timings
including slow width8 position 15; use paired medians and note variance.
18:53 CET 25 Dec. ff70905 verified 36/36 compact launches. Session
26101 GPU suite succeeded; subsequent standalone report had unnecessary
torch import, corrected lazy imports and verified venv + system reports.
Width 4 prefill wins 12/12, 217.58 -> 257.29 and 207.22 -> 249.21.
No decode gain. Width 8 less consistent. Session 48079 PID 61300
active -Mode sparsefork16 via load("fork16"), no other queue.
Poll first. Verify 112 forks + split sites and ordered CUDA traces,
then all 16 balanced timings before committing fork as above.
If interrupted by idle guard, resume when safe. Do not start another
test concurrently. No full-budget restart at current commit headroom.
19:00 CET 25 Dec. 48079 passed 5/8 sparsefork16 audits, then stopped
75 at desktop 2268 MiB >2200. 2112 combined 112 wide forks, 140 split
sites, matching 611880 ordered choices. No traced timings used.
Session 66680 PID 2904 via load("fork16") outside lock waiting <2200
for up to 288s, then same guarded resumable fork. Poll first. No queue.
86014 compiled sparsemid sm_120a; source differs from sparsewide only
in width allowlist. Hash fa20bfc08c3c2fa004fae72b1ceee22023a264314cbaab80cf44a67d4632a809.
After fork, untested -Mode sparsemid16 does six traced checks 4/10/12
vs 2499/2560 frozen scalar incl exact cache predictions before timing.
Wrapper now contains both sparsefork16 and sparsemid16, stage selectively.
No thresholds relaxed or defaults changed. If desktop stays elevated,
use low-memory guarded CUDA residual-window replay to test replacing
scalar remainders with 4 or 8 + scalar for widths 10 and 12.
19:16 CET 25 Dec. c709c80 sparsefork16: 66680 guard stopped before last
timing, 13256 resumed exit 0. 8/8 audits matched, 16 timings validated.
2305 scalar 245.02 -> 275.82 width4 -> 298.73 combined, prefill time
-17.92%, process TTFT -7.49%, decode time -2.94% vs scalar in 4/4.
Active guarded session 26175 PID 69840 -Mode sparsemid16 via load("mid16").
No queue. Poll first. Now six audits 4/10/12 include replay predictions
then 36 timings automatically. Shared schedule/report extended (original
report revalidated), py -3.13 -B bench/report_m5_cuda_sparselong16.py --mid.
On success stage bench/{check,report}_m5_cuda_sparselong16.py,
bench/check_m5_cuda_sparsemid16.py, wrapper + sparsemid*.json and suffix.
Next prioritize production opt-in width 4 with dense overlap under strict
tested CLI conditions and boundary/independent GPU controls. Keep defaults,
confirm and original weights unchanged. Full-budget headroom still limited.
19:20 CET 25 Dec. Active session 26175 PID 69840 sparsemid16, all
6/6 audits passed incl exact predicted traffic, 36 timed launches under
way. No queue. Commit as above after successful report. Original
diagnostic generator pinned to f1a8f7b; regenerated source SHA matched.
New engine/m5.cu --sparse-prefill opt-in + bench/build_m5_stream_sparsecli.cmd
UNCOMPILED. Avoid nvcc during timing. Once GPU series done run
& .stream-lab/build-sparsecli.cmd from pilot (VC env wrapper), inspect
compile, check invalid config exits before load, then guarded compact
CUDA controls. Option requires --file-read --split-refill --prefill-side
--exact-tail --spec --mtp --side-pick --spec-fixed 1 --copy-min 0
--batch-max 512 and fresh 2052..2560 token text. Stderr sparse prefill
N four-row groups; compare exact outputs, cache misses and ordered routes
vs 2112/2305 sparsefork16 and 2499/2560 sparselong16, fresh CLI off vs
on 2052 boundary. Keep untested code unstaged. No default changes.
19:30 CET 25 Dec. Active 26175 PID 69840 sparsemid16 at 17/36 timings.
No queue; wait for completion before nvcc. New --edge token manifests
2052 EN, 2054 DE reproduced. CLI harness staged in workspace (not git),
bench/check_m5_cuda_sparsecli16.py + bench/check_m5_cuda_sparseprobe.py.
After build run py -3.13 -B bench/check_m5_cuda_sparsecli16.py reject
(seven invalid CLI argument checks with nonexistent weights before load).
Then guarded -Mode sparsecli16 when safe via load("mid16").replace(
"sparsemid16","sparsecli16") for 12 off/on traces incl all remainder
sizes, 4 inputs also vs frozen hashes and misses. Wrapper has BOTH
sparsemid16 and sparsecli16 pending, stage selectively. No server changes.
19:44 CET 25 Dec. 26175 exit 0, 19b14ae 36 intermediate timing runs.
Width 10 lost all pairs vs 4 despite fewer misses. 12 mixed. Retain 4.
32509 compile exit 0, .stream-lab/m5_sparsecli.exe hash 4cfdd5446692d45fe1fc482d769a386700c7ca8b321036e66fde146aa5a75321.
Seven CLI invalid configs correctly rejected before load.
90461 PID 64912 ACTIVE guarded -Mode sparsecli16 via load("cli16").
First pair 2052 matched all 595080 choices. No queue. Wait for 12
audit launches + exit 0. Then if safe launch load("clitime16") guarded
-Mode sparseclitime16 for 16 untraced comparisons with real CLI flag,
report standalone py -3.13 -B bench/check_m5_cuda_sparseclitime16.py.
After audit success stage engine/m5.cu, bench/build_m5_stream_sparsecli.cmd,
bench/check_m5_cuda_sparsecli16.py, bench/check_m5_cuda_sparseprobe.py,
bench/*sparsecli16_*.json, docs, wrapper selectively (now contains both
new CLI modes). After timing verify and stage ct runner and report changes,
sparseclitime16 script + JSON and wrapper. No other changes.
19:51 CET 25 Dec. 90461 exit 0. 4941d47 actual engine CLI opt-in
--sparse-prefill committed with 12 traces, all 3927790 ordered choices
matched per arm and six 64-token outputs, 14534 MiB peak. No defaults.
Session 32467 PID 73544 active guarded -Mode sparseclitime16 via
load("clitime16"), no queue. First control 2499 11.46 s. Wait for 16
timed runs and report, commit bench/check_m5_cuda_sparsect.py,
bench/report_m5_cuda_sparsect.py, bench/check_m5_cuda_sparseclitime16.py,
bench/*sparseclitime16_*.json, bench/run_m5_cuda_unpack.ps1 + suffix.
Then focus real decode efficiency: inspect existing MTP traffic and
profiling evidence before selecting experiment. Consider paired controlled
longer decode with same new CLI, report TTFT, decode and total with equal
tokens and explicit EOS accounting. Never time traced runs. Check full
budget headroom before any full experiment. Confirm sealed.
20:03 CET 25 Dec. 32467 exit 0. 38dc257 16 real compact CLI launches.
2499/2560 aggregate prefill 219.03 ->277.72 / 213.11 ->275.45.
Process TTFT -8.89/-9.99%, 63 subsequent tokens time -3.11/-3.18%.
All 8 pairs faster on all metrics, peak 14551 MiB.
Session 58362 PID 74468 ACTIVE guarded -Mode sparsedecode16 via
load("decode16"), 4 new audits + 16 untraced launches to 256 tokens
or EOS same CLI, first64 hash + ordered choices, report standalone
py -3.13 -B bench/check_m5_cuda_sparsedecode16.py. No queue.
4590 initial parser rejected sp_words 256 vs 255 emitted after first:
spec_write counts whole final window before stop. Fixed for fixed1 to
allow 0/1 extra, keep verified_words separate, count only emitted tokens
in speed. First audit matched short prefix. Commit verified sparse scripts,
wrapper, sparsedecode*.json + suffix only after success. No other changes.
Consider profiling verifier batch (~87% of round) next. Full budget
blocked by headroom. No confirm changes, no model repack.
20:16 CET 25 Dec. 58362 exit 0. 1eeecb8 256-token decode +3% replicated
8/8, 88.67 and 87.78 t/s. Window ~87%. Session 27474 build exit 0.
Session 26389 PID 47508 ACTIVE guarded -Mode verifierticks via load("ticks"),
4 isolated diagnostic launches, first matched 4284 layers / 26070 misses,
W1 5.525ms, exp1 1.604, exposed W2 wait 3.979, routed tail 5.655 per round.
Globaltimer deltas include launch overhead, not E2E. No queue.
Poll and verify then stage bench/build_m5_stream_verifierticks.py + .cmd,
bench/check_m5_cuda_verifierticks.py, wrapper + verifier JSON + suffix.
Next use observed misses to target verifier traffic, check prior work on
cache retention and W2 before new experiment. No production changes.
20:22 CET 25 Dec. 26389 exit 0. 9e6e9e1 four verifier GPU profiles.
Per round W1 fetch 5.21-5.53ms; W2 exposed wait 3.68-3.98ms;
routed work late 5.21-5.66ms. Overlapping intervals. No E2E claim.
Active 47176 PID 77092 guarded -Mode sparsefit16 via load("fit"),
strict <2100 idle for 78 places, unchanged <16384 sampled total limit.
No queue. Matched route bytes incl MTP and all 256 emitted tokens;
103529->93147 and 106253->96277 total misses. Peaks 15741,15811 MiB
in new audits. 1/16 fresh timings underway. Poll first. On exit 0
py -3.13 -B bench/check_m5_cuda_sparsefit16.py, commit sparsefit16
script + sparsefit*.json, sparsect runner and report, sparseprobe.py,
wrapper and suffix. No setting changes. Next replicate verifier stamps
with 78 places vs existing 65 on same traces to measure reduced wait.
No full-budget restart at current idle commit. Confirm still sealed.
20:36 CET 25 Dec. 47176 + 33017 exit 0. b4a06a7 78 slots/layer
decode 88.59->95.53, 87.70->93.59, prefill 290.63/288.24, 8/8 wins
all time metrics. Peak 15811 MiB incl traces. Not a default. 3401c5d
verified 78-place profiles: W2 wait 3.979->3.230 and 3.682->3.083 ms.
Session 37700 PID 58632 ACTIVE guarded -Mode sparsefetch16 via
load("fetch16"), no queue. Comparing 64 vs 128 blocks for split refill
on new sparse CLI at 78 slots (different from old resident fetchgrid).
First audit identical route bytes. 2 audits + 16 untraced comparisons.
On success py -3.13 -B bench/check_m5_cuda_sparsefetch16.py and commit
sparsefetch16.py, sparsefit16.py, sparseprobe.py, sparsect runner and
report, wrapper, sparsefetch*.json and suffix. Maintain <2100 idle,
16 GiB ceiling and commit headroom. Next prioritize reducing actual
verifier misses at same capacity if grid yields little. No defaults.
20:39 CET 25 Dec. 37700 PID 58632 still active -Mode sparsefetch16,
both audits matched, 4/16 timed. Keep slow fourth sample. Poll before
more GPU work. Same instructions for commit/resume. No queue.
Prepared bench/check_m5_cuda_sparsespread.py not run. After session
exits (even 75 if desktop is above balanced threshold but safe for
light replay), add 'sparsespread' to wrapper ValidateSet beside
'sparsefetch16' and run -Mode sparsespread guarded. Compares 12 causal
prompt-only policies incl distinct 32-token block coverage, recency
and blends at matched 1885/2262 slots. Must reproduce actual total
and instrumented verifier misses. Report traffic only. No defaults.
20:50 CET 25 Dec. 37700 idle guard 75 after 5/16. 3f8a526 CUDA
sparsespread replay passed but only 0.70-1.48% fewer transfers.
75203 PID 74156 ACTIVE -Mode sparsefetch16 resume via load("fetch16"),
6 timings so far. No queue. Poll first. Commit fetch scripts + wrapper
and results as noted above on success. Preserve slow samples.
Next prepared (not built) -DM5_PAIR in tools/m5_stream_batch.cu,
bench/check_m5_cuda_{batchcache,mtpcache,sparsepair}.py, build_m5_stream_pair.cmd.
When CLI finishes or idle guard stops it, run & .stream-lab/build-pair.cmd,
add 'sparsepair' to wrapper beside 'sparsefetch16' then guarded
-Mode sparsepair. CUDA replay retains experts selected by BOTH rows of
the most recent verifier visit for 28/56/112/224 visits credit. Verify
stock and prompt112 controls vs sparsespread. No CPU fallback. Stage
separately after results. No production changes.
21:00 CET 25 Dec. 75203 exit guard 75 after 7/16 timings. M5_PAIR
CUDA compiled + ran exit 0 a76e950, rejected small inconsistent effects.
Session 65142 PID 77720 ACTIVE sparsefetch16 via load("fetch16") at 8/16.
No queue. Keep slow desktop samples, do not claim tiny grid gains from
noisy results. On exit 0 report and commit fetch scripts as above.
Next generated diagnostic only bench/build_m5_stream_sparsemtp.py,
.cmd and .stream-lab/build-sparsemtp.cmd. Not compiled; after CLI timings
run & .stream-lab/build-sparsemtp.cmd. Isolated 4941d47 enables fixed
3 drafts + split refill only on snapping P4 vs fixed1 P2, prompt unchanged.
Compare decode with 256-token 2499/2560 at 65 slots initially, strict
guard. Require fixed1 hash/route match, fixed3 identical emitted tokens
and prompt routes, account differing rejected rows (cannot demand
identical total choices across depths); allow sp_words minus printed
0..3 at depth3. Inspect real widths. Reject if output drift. No defaults.
21:16 CET 25 Dec. 65142 idle 75 after 9 timings then 3089 exit 0.
a56b1f3 64 vs 128 blocks at 78 slots, same misses, 8/8 faster decode
97.23/92.27 vs 92.86/89.80, desktop variability so replicate elsewhere.
Session 64161 built isolated sparsemtp.exe exit 0. Active 39244 PID
1496 -Mode sparsemtp16 via load("mtp16"), no queue. At 2499 matched
all emitted tokens, prompt routes, fixed-one frozen trace; fixed3 needed
115 rounds vs 153, speed unknown. Wait for 2560 parity then automatic
16 timings at 65 slots. On success py -3.13 -B bench/check_m5_cuda_sparsemtp16.py
and commit build_m5_stream_sparsemtp.py + .cmd, check_m5_cuda_sparsemtp16.py,
{check,report}_m5_cuda_sparsect.py, check_m5_cuda_sparseprobe.py, wrapper,
sparsemtp*.json + suffix. Then independent 64-block replication on
fresh 2052 and 2054 EN/DE with reversed order and 256 cap, same outputs.
No default changes. Keep confirm sealed.
21:19 CET 25 Dec. 39244 PID 1496 still ACTIVE guarded sparsemtp16.
All four traced runs passed. At 2560 the two depths gave identical
output and 716800 ordered prompt choices, rounds 159 vs 123.
4/16 untraced launches. Poll before new work. No queue.
Prepared bench/check_m5_cuda_fetchrepeat16.py for EN/DE reversed
grid replication. AFTER completing and committing sparsemtp16 as above,
add 'fetchrepeat16' beside 'sparsemtp16' in wrapper then use load("repeat16")
for stricter 2100 idle preflight and 78 places. 4 fresh trace controls
incl earlier first64 hashes required before 16 mirrored timings.
Do not infer overall speed from rounds alone. No default changes.
21:31 CET 25 Dec. 39244 exit 0 a6a9135. Fixed 3 vs 1 MTP at 1885
slots reduced round count but lost decode 8/8 (71.62 vs 87.58 and
71.56 vs 87.65 t/s). No change to production. Session 15901 PID 64380
active -Mode fetchrepeat16 via load("repeat16"), matched 2052 grid
traces, 256 tokens each. No queue. Poll first. Exit 0 report via
py -3.13 -B bench/check_m5_cuda_fetchrepeat16.py then commit wrapper,
fetchrepeat16 script, fetchrepeat*.json, suffix only.
Next prepared check_m5_cuda_verifiergrid.py and modified
check_m5_cuda_verifierticks.py for 8 instrumented ABBA launches of
64/128 under same conditions. After above commit add 'verifiergrid'
to wrapper beside 'fetchrepeat16' and use load("vgrid") guarded
<2100 idle, 78 places. Verify identical misses and compare exposed
wait and routed tail. No instrumented speed claims. Confirm sealed.

## 2026-12-26 09:49 CET - resumed
Session 57083 completed both 2052 and 2054 matched controls (256 tokens,
64 vs 128 blocks) and timing 2052_0 before the idle guard exited 75.
Session 60327 PID 47936 started a guarded retry. Check PID, lock and files
before doing anything else. The preflight waits outside the lock.
If idle guard stops again, resume with
`& .stream-lab/start-compact.ps1 -JobMode fetchrepeat16` from pilot root.
Keep all limits. After 16 timings check with
`py -3.13 -B bench/check_m5_cuda_fetchrepeat16.py` and record results.
Then run `& .stream-lab/start-compact.ps1 -JobMode verifiergrid`
(registered today, instrumentation only), compare waits, document and
commit locally. No duplicate launches. Heartbeat active every ten minutes.

## 2026-12-26 10:00 CET - full budget resumed
60327 stopped at compact idle guard 2307 MiB, 1/16 timings. No limits changed.
Session 76021 PID 4688 sparsewide under shared lock, rechecked 2112 all five
widths, first 2305 control produced with peak 27709 MiB. Check session and
lock, collect remaining 2305 results before starting another run.
New sparsedecodefull mode prepared, compact metadata report reproduced.
If compact idle <2100 MiB resume fetchrepeat16 as above, else if idle <2700,
commit headroom >90 GiB and no other work, launch
`& bench/run_m5_cuda_unpack.ps1 -Mode sparsedecodefull`.
This mode compares 5974 slots sparse off/on to frozen 1885-slot controls
on 2499 and 2560 with 256-token decode. Four traces then 16 fresh timings.
Keep all GPU guards, no defaults changed. Commit verified results separately.

## 2026-12-26 10:08 CET - full CLI controls
76021 exited 0, both widths panels passed, d27efa8. At 2256 MiB idle
and 99.7 GiB available commit, launched sparsedecodefull session 18503
PID 53564. First 2499 scalar trace matched compact (786930 choices,
27918 MiB peak). Check lock and session before more work. On success
run py -3.13 -B bench/check_m5_cuda_sparsedecodefull.py for report.
If interrupted resume with same guarded wrapper when eligible. Compact
fetchrepeat16 and verifiergrid still pending when idle below 2100 MiB.

## 2026-12-26 10:19 CET - full CLI passed
18503 exited 0, repeated report ok, see m5_stream_suffix.md. Idle about
2254 MiB. Started sparsefetchfull PID 5692 session 19192. Check lock and
collect on exit. Compare blocks and verify all timing rows before commit.
Compact priority when <2100 MiB remains fetchrepeat16 then verifiergrid.

## 2026-12-26 10:29 CET - full grid comparison complete
19192 exited 0, 64 won 8/8 for decode at full budget and 6/8 total,
59bba97. Idle 2273 MiB. Started guarded fetchrepeatfull session 53567
PID 16048 at 10:28. Four EN/DE traces checked against compact then
16 BAAB ABBA timings. Check process, lock, files and session. On success
run py -3.13 -B bench/check_m5_cuda_fetchrepeatfull.py and document.
If compact eligible resume fetchrepeat16 then verifiergrid. If desktop
still >2100 MiB investigate full verifier timing or weight traffic.
No defaults changed.

## 2026-12-26 10:39 CET - full replication complete
53567 exited 0, repeated report ok, 930d42b. Full budget 64 vs 128 won
16/16 decode but 10/16 total across four prompts. No general change.
Idle 2235 MiB. Started verifiergridfull PID 8680 session 36373, first
2499 profile passed. Inspect lock, status and session. On success rerun
py -3.13 -B bench/check_m5_cuda_verifiergridfull.py and document stage
differences as instrumented only. Commit harness and eight records.
Resume fetchrepeat16 then verifiergrid if idle <2100. Otherwise inspect
the actual split refill implementation for a narrower CUDA grid trial
or measure verifier transfer bytes. Preserve existing limits.

## 2026-12-26 10:50 CET - split grid experiment
36373 exited 0, eight profiles in bf692ef. Main got faster at 64 while
tail and exposed W2 wait grew. Generated a diagnostic EXE in .stream-lab
(build-splitgrid.cmd exited 0). Production source untouched. Testing 32
vs 64 only for k_fetch_part, keeping k_fetchl at 64. Idle 2220 MiB.
Session 1398 PID 14884 splitgridfull holds lock. 2499 grid64 matched
786930 ordered choices. Check status and session, resume same guarded
mode if interrupted. Four traces then 16 timings. On success rerun
py -3.13 -B bench/check_m5_cuda_splitgridfull.py and document/commit.
If compact eligible resume fetchrepeat16 then verifiergrid. If still
blocked prioritize direct transfer accounting and a small STREAM pilot.

## 2026-12-26 11:01 CET - payload counters
1398 passed, 32 split-only rejected for general use d98d8cd. First
payloadfull diagnostic 18003 saw 56888 payloads vs 52025 reported.
Graph warm-up resets placement stats. Built explicit warm snapshot
and require end minus warm exactly equals miss bytes. CUDA counters
measure expert payload only, not wire traffic. Session 48974 PID
46728 running payloadfull, 2499 passed at 85.01 MiB per subsequent
token, 4863 extra expert payloads in warm-up. Inspect session/lock.
Document and commit on completion. If idle <2100 MiB run payload16
then resume fetchrepeat16 and verifiergrid using shared guards.
Otherwise prioritize STREAM pilot. Previous layergain.passed false,
do not run layergainpanel. Test more regularized W2 gains in separate
diagnostic against calibration and calchat, no held-out confirm.
48974 exited 0, both payload checks passed, 2560 at 96.94 MiB per subsequent token.
11:02 CET. 8bd9dee committed. Started gainridge session 8137 PID 6444 for calwide ridge 1.0 instead of 0.25. Verify both routed errors before any further quality tests. No confirm. If compact eligible resume payload16 then fetchrepeat16 then verifiergrid.

## 2026-12-26 11:10 CET - development panel and calibration probe
8137 passed both calibration checks, a6cf800. Session 38237 PID 8224
gainridgepanel underway. queue_chat already failed +0.576% PPL so no
full packing or confirm. Audit 39 cases and compare against momentpanel.
Built diagnostic m5_fixedcal.exe successfully, no production changes.
Session 16776 PID 54984 waits outside GPU lock for panel release and
39 files, then runs payload16 if idle <2100 else fixedcalfull via guarded
wrapper. Check BOTH sessions before starting anything. fixedcalfull
compares normal warm-up vs omitting only the speculative cost calibration
in fixed depth 1 no-copy mode, matched output and trace checks required.
Inspect warm_ms, warm_places, first token, total and decode separately.
Commit only verified work. Compact fetchrepeat16 and verifiergrid pending.

## 2026-12-26 11:19 CET - calibration timing and bytes
38237 exited 0. 39 cases audited, gainridge rejected 30/39 vs moment
32/39, 22ea51f. No full pack or confirm. Session 16776 PID 54984
fixedcalfull four traces passed, timings underway. Combined payload
build 59440 succeeded. Session 32940 PID 54196 waiting outside lock,
after all 16 timings pass metadata audit it runs payload16 if idle
<2100 MiB else calbytes (two prompts, calibration on/off counters).
Check both sessions and lock. Compare warm_ms, warm_graphs, warm_places,
cold_s and total, require post-warm traffic unchanged. Commit validated
diagnostic harness and data. No production changes yet.

## 2026-12-26 11:30 CET - calibration bypass validated in diagnostic
16776 passed, 32940 exited guard 75, guarded retry 3484 passed calbytes.
14.823 GB less CUDA payload per cold CLI warm-up, no decode gain. See
m5_stream_suffix.md. Added opt-in --fixed-warmup in pilot engine only.
Build 55079 passed and five negative cases passed. Session 73893 PID 12736
fixedwarmfull under GPU lock, verify four traces and 16 timing records
with py -3.13 -B bench/check_m5_cuda_fixedwarmfull.py. Commit engine and
fixedwarm harness only after validation. If compact eligible run payload16,
fetchrepeat16 and verifiergrid. Keep defaults unchanged, no publication.

## 2026-12-26 11:40 CET - CLI result and default grid audit
73893 passed, repeated report ok, cold improved 7/8. Added explicit
--no-graphs guard after review. New warmedge build passed 6 argument
checks after moving the CUDA import inside run. Idle 2202 MiB.
Session 59850 PID 40344 warmedge under lock checks flag off/on at
default grid against frozen controls across 6 prompts. Verify session
and all 12 results before committing engine, CLI tests and timings.
No publication. Compact payload16, fetchrepeat16, verifiergrid pending
when idle <2100. If still blocked, investigate prompt and verifier cache
miss reduction from CUDA payload and placement traces.

## 2026-12-26 11:50 CET - default graph guard verified, retention trial
59850 exited 0, all 12 traces verified, 4194550 ordered choices per
arm. Opt-in CLI committed 6030077. Smooth prompt-only CUDA replay
de15977 reduced misses on 4 prompts by 1.46% at 2262 and 3.35% at
5974. Diagnostic build 99282 passed. Idle 2207 MiB. Started guarded
smoothfull session 64059 PID 40872, same binary zero vs log112. Require
exact miss counts vs replay, identical output, routes and rounds. Check
session and lock, rerun py -3.13 -B bench/check_m5_cuda_smoothfull.py
on completion. Compare against previous unmodified 64-block CLI as well
as paired zero arm to identify overhead. Compact priority pending <2100.

## 2026-12-26 12:00 CET - retention mostly neutral
64059 passed, only 3/8 total wins. Idle 2203 MiB. Started smoothstock
session 45596 PID 14416 under shared lock. Reversed pairs on 2052 and
2054 with the original 64-block CLI against the candidate (binary hashes
as labels, stock first). Collect result and rerun py -3.13 -B
bench/check_m5_cuda_smoothstock.py before committing the new records.
If compact idle <2100 MiB resume payload16, fetchrepeat16, verifiergrid.
Otherwise favor a different bottleneck if this comparison also fails.

## 2026-12-26 12:11 CET - exact I8 vocabulary projection
45596 passed, smooth retention rejected vs stock (2/8 total wins), f325f36.
Diagnostic m5_headtwo.exe built via .stream-lab/build-headtwo.cmd (60521).
Specializes W_I8 head for n=2 C=1, with fixed strides and unrolling.
Session 88589 PID 11920 headtwofull started at idle 2216 MiB. On 2499
all 153 rounds passed on-GPU bitwise checks against reference projection
before top-1 (2 x 262144 logits per round). Check session and lock. Traces
run both kernels, so ONLY use head_ms from headtwotimefull for speed.
Verify 16 timings via py -3.13 -B bench/check_m5_cuda_headtwofull.py.
Compare against stock, document and commit. If useful test additional
inputs at the same precision. Compact priority payload16, fetchrepeat16,
verifiergrid when idle <2100. No production changes to the head.

## 2026-12-26 12:21 CET - compact payload measured
88589 exited 0, headtwo rejected (ca591d5). 83293 payloadsmall passed
both 65-place controls, 338.16 and 330.51 MiB per token, exact CUDA
replay agreement. Session 41574 PID 56272 running sparsefetchsmall at
65 places (fixed16 guards unchanged). Check lock and session, resume
via wrapper if exit 75 when eligible. At <2100 MiB prioritize payload16
(78 places), fetchrepeat16, verifiergrid. If waiting for memory investigate
reducing transferred weight bytes with exact, GPU-decodable scale packing.

## 2026-12-26 12:30 CET - compact timing and lossless transport
41574 stopped at idle guard; 61572 PID 45596 resumed sparsefetchsmall,
both traces matched, timings in progress with idle guard retries.
Session 6305 PID 52852 waits outside lock for 45596 to release it, then
launches rowfetch via shared wrapper. Check both sessions before any
new GPU job. New rowfetch diagnostic DLL built cleanly. One-layer
pilot packs scales on CUDA and uses existing row2 device decoder while
copying from mapped host memory to native GPU layout. Check for exact
byte equality W1/W2 on all 512 experts and both block counts, then
inspect timings. Standalone transfer results only, no E2E claim.
If guard interrupts small, resume with wrapper when eligible. At <2100
prioritize payload16 then fetchrepeat16 then verifiergrid.

## 2026-12-26 12:32 CET - debrief
61572 stopped at idle guard 2301 MiB, both traces passed, 2/16 times.
6305 exited 0, byte-exact but slower rowfetch rejected. Retry guarded
sparsefetchsmall. If desktop stays above guard, prioritize a coalesced
scale-read pilot and investigate W2 exception overhead, no relaxed limits.

## 2026-12-26 12:41 CET - exact scale transport win, isolated only
94301 stopped idle 2211. Early metadata version f36b5b6 passed two
microbenchmarks. Verifier replay 78357 passed after handling zero-miss
visits. See m5_stream_suffix.md. First check lock and sessions. Retrying
sparsefetchsmall under original 2200 guard. Next validate noncontiguous
fetch list (device pointer arrays, same real miss counts) and evaluate
overlap. Prioritize payload16 then fetchrepeat16 when idle below 2100.

## 2026-12-26 12:51 CET - scattered and concurrent row2
96436 idle stop 2204 MiB. Sessions 80887 and 62276 exited 0, verifier
replay pointer-list and concurrent W1 tests passed (see suffix). No jobs.
Idle 2375 MiB. Next try a bounded actual CLI pilot for W2 only on four
trunk layers. Keep original mapped raw data and native slots intact,
CUDA-pack scale sidecars only for the selected layers, verify every
scale byte on GPU before use. Compare at same cache capacity with native
controls, accounting for preparation and decode separately. Do not pack
whole model. If idle <2200 resume sparsefetchsmall or below 2100
prioritize payload16, fetchrepeat16 then verifiergrid. Keep guards intact.

## 2026-12-26 12:59 CET - four layer W2 pilot prepared
Built diagnostic .stream-lab/m5_sidefour.exe (27759 exited 0), based
on current CLI source. CUDA packs only W2 scales of layers 24..27 in
a temporary mapped buffer. Validates 201326592 bytes before use and
keeps native weights and slots. No original file changes. Desktop idle
2775 MiB, above 2700. Session 34518 PID 17528 waits outside lock for
up to 8 minutes then invokes guarded sidefourfull if eligible.
Check PID/session and lock before retry. Capture preparation time and
actual calls/loads, validate output and routes. If 75, resume via
& bench/run_m5_cuda_unpack.ps1 -Mode sidefourfull when idle. At <2100
prioritize payload16 then fetchrepeat16, at <2200 sparsefetchsmall.
Do not raise any limits. No performance claim until measurements pass.

## 2026-12-26 13:09 CET - sidefour controls passed
34518 exited 75 after first control. Resumed session 31163 PID 54544
sidefourfull. All four traces passed. report_m5_cuda_sidefour.py passed
counter checks. On completion run both py -3.13 -B
bench/check_m5_cuda_sidefourfull.py and py -3.13 -B
bench/report_m5_cuda_sidefour.py --timed. Record total, decode, prep
and commit timing files separately. No speed claims from traces. Keep
original limits and prioritize compact when eligible.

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

## 2026-12-26 13:44 CET - compact reuse experiment pending
New uncommitted compactreuse mode compares causal hit credits with
offline next-use horizons on four matched 2262-slot traces, including
stock and verifier counter checks. Smooth prompt credits previously
saved only 1.46% of compact misses. No GPU results yet. Guard 75,
session 55653 expired outside lock, desktop 2720 MiB. No active run.
Next: below 2100 prioritize payload16 then fetchrepeat16, below 2200
sparsefetchsmall, otherwise below 2700 run
& bench/run_m5_cuda_unpack.ps1 -Mode compactreuse
Review and commit only after GPU validation. Do not change guards.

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

## 2026-12-26 13:50 CET - hitpilot16 compiled, not timed
Isolated generated m5_hitpilot.exe built successfully (47541).
Uncommitted generator, build script, runner and hitpilot16 wrapper.
Only run & bench/run_m5_cuda_unpack.ps1 -Mode hitpilot16 below 2100
after payload16. Four trace controls require exact predicted misses,
output and routes, then compare against stock for 2560 and 2054.
No process pending. Desktop 2741 MiB. If compact still unavailable,
extend compactreuse GPU replay to holdout lengths using existing
matched long traces or evaluate combined prompt and causal credit.
No edits to engine sources. Commit pilot after validation.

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

## 2026-12-26 14:32 CET - confidence gate timing active
Guarded session 10285 PID 59532 holds stream-gate50-59532. No duplicate.
Isolated m5_gate50 narrows verification to anchor after paying for a
draft below 0.50 confidence. Full-budget controls matched all four
256-token outputs. Rounds increased 153->160,159->166,146->152,157->166
while misses fell by 71/407/228/350 respectively. Timing ABBA BAAB
on 2499 and 2560 in progress, 2/16 saved. No speed claim.
Collect session, on guard 75 resume & bench/run_m5_cuda_unpack.ps1
-Mode gate50 when eligible. At completion run py -3.13 -B
bench/check_m5_cuda_gate50.py and commit timings. Next replay actual
gate50 route traces at 2262 with paired stock on CUDA, checking full
miss parity and position continuity in gate_log. Prioritize payload16
and hitpilot16 when desktop <2100 MiB, sparsefetchsmall <2200.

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
Session 78812 PID 54608 stream-amixfull-54608 active, first timing saved. Collect, resume via guarded -Mode amixfull if guard 75. After 16 timings run py -3.13 -B bench/check_m5_cuda_amixfull.py then commit results. Next inspect k_amix_group (default off) or profile index separately. Compact priorities unchanged.

## 2026-12-26 15:43 CET - earlier attention list mixing
Session 78812 and standalone amixfull report passed. Same stock
executable, --amix-from 8192 vs 4096, 64 refill blocks, 5974 slots.
Matched outputs and routes. Decode improved 144.72 to 146.85 and
136.60 to 139.33 tok/s. All eight decode and prefill pairs won.
Cold TTFT and total only 5/8 wins. Keep opt-in pending more prompts.
Session 35624 PID 44252 stream-mixgroup-44252 active. Two grouped verifier controls passed. Collect and verify py -3.13 -B bench/check_m5_cuda_mixgroup.py after 16 timings. On guard 75 resume -Mode mixgroup. Next interleave winner vs earlier list directly, or extend amixfull to 2052 and 2054. Prefer compact when eligible. No default changes.

## 2026-12-26 15:50 CET - grouped CUDA attention first timing
Session 35624 exited 0, independent mixgroup report passed. Same
5974 slots, 64 refill blocks, 256 output tokens, grouped mix at 4096
versus masked stock 8192. Decode 144.72 to 157.38 and 136.62 to 148.56
tok/s (+8.75% and +8.74%), 8/8 wins. Prefill 351.32 to 356.05 and
360.72 to 365.96, 8/8 wins. Cold TTFT 6/8 and total 7/8 wins. Same
output hashes, routes, misses, rounds. Diagnostic only, still need
direct comparison against early list, compact results and broader
numerical checks before rollout. No default changes.
Session 44783 PID 54896 stream-mixdirect-54896 active. Same 4096 threshold, two new inputs 2052/2054, reversed order. Collect, resume via guarded -Mode mixdirect if 75, check py -3.13 -B bench/check_m5_cuda_mixdirect.py. Commit harness and new controls/timings on success. Next add opt-in grouped flag with parity checks on actual mix values and compact guard when eligible.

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
No active jobs. Next build uninstrumented engine/m5.cu in a fresh .stream-lab binary, test CLI flag conflicts and same-binary grouped vs stock, adding grouped forwarding to sparsect. Prioritize payload16 then gatehit16 below 2100 and sparsefetchsmall below 2200. Do not overwrite any historical binaries.

## 2026-12-26 16:13 CET - uninstrumented grouped CLI controls passed
Fresh engine/m5.cu compiled into .stream-lab/m5_groupcli.exe with
bench/build_m5_stream_groupcli.cmd. Six invalid combinations rejected
in both argument orders. Eight CUDA traces matched prior outputs,
ordered routes and counters for masked 8192 vs grouped 4096 on four
prompts. Added amix and grouped checks to paired timing validation.
Prior amixfull, mixgroup and mixdirect metadata reports passed again.
Session 14672 PID 8452 holds stream-groupcli-8452. 32 timings in progress. Do not duplicate. On 75 resume guarded -Mode groupcli when eligible. At completion run py -3.13 -B bench/check_m5_cuda_groupcli.py and commit timing results. Compact mode groupcli16 ready below 2100 MiB after payload16. Never overwrite historical binaries.

## 2026-12-26 16:24 CET - same binary 24/32 validated
Session 14672 PID 8452 still running under stream-groupcli-8452.
No duplicate. Partial saved-file audit passed first three inputs,
12/12 decode wins. No pooled figures until complete. Collect, run
py -3.13 -B bench/check_m5_cuda_groupcli.py and also
py -3.13 -B bench/report_m5_cuda_groupcli.py (new offline audit).
Commit remaining 2054 timings and summary. If 75 resume guarded
groupcli. Prioritize payload16 then groupcli16 below 2100 MiB.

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
Session 85747 PID 46204 holds stream-ikjoin-46204. 2/16 timings saved. Collect, resume guarded -Mode ikjoin on 75 if eligible. After completion run py -3.13 -B bench/check_m5_cuda_ikjoin.py and commit timing results. Next consider pre-normalizing IQ then including it in same launch with separate quantized input, or inspect B.iw. Never pass four-row B.iw to unbounded maddb. Prefer payload16 then groupcli16 below 2100 MiB.

## 2026-12-26 16:52 CET - IK timing and IQ controls
Session 85747 passed 16 launches. Key projection co-launch at full
budget improved grouped decode 157.63 to 158.19 and 148.39 to 149.12,
7/8 wins. Total only 3/8. No promotion. IQ extension also includes
normalized query projection with separate scratch for quantization,
leaving four-row IW untouched. Four controls matched 6297600 actual
key and query output values bitwise plus ordered routes and answers.
Session 7224 PID 57168 holds stream-iqjoin-57168. Timings underway. Collect, resume guarded -Mode iqjoin on 75 if eligible. After completion run py -3.13 -B bench/check_m5_cuda_iqjoin.py and commit 16 timings. Next evaluate bounded B.iw projection or profile remaining GDP costs. Prefer payload16 then groupcli16 below 2100 MiB.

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

## 2026-12-26 17:12 CET - Paired GDP input pilot
Default GDP BF16 matrices are recoded to I8 on GPU. Built an isolated
3072-column six-matrix P2 verifier using the original I8 accumulation
order with four-way loop unrolling. First trace 2499 matched grouped
routing, misses and output with 181426176 bitwise checks, zero mismatches.
Session 85618 PID 54716 stream-gdpair-54716 runs four controls then
16 mirrored timings with audit disabled. Collect before starting more.
No speed claim. Compact gates remain unchanged, desktop 2627 MiB.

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
No jobs or locks. Next inspect batch-max limits, memory scaling, prefill chunk reuse and capture plan. Target fewer prompt fetches within unchanged budgets. Preserve routing and output. Prefer payload16 then groupcli16 then groupbytes16 below 2100 MiB or sparsefetchsmall below 2200.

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
Session 17629 PID 58964 stream-widetime-58964 in progress. First two same-binary controls passed. Collect remaining controls then 32 mirrored timings. Resume -Mode widetime on 75 only if safe. Report py -3.13 -B bench/check_m5_cuda_widetime.py after completion. For compact budget prefer payload16 then groupcli16 below 2100 MiB. Consider scratch reuse before wide compact trial.

## 2026-12-26 17:40 CET - Wide memory follow-up staged
Session 17629 PID 58964 remains active under stream-widetime-58964.
8/8 same-binary controls passed, 9/32 timing files so far. No duplicate
GPU jobs. Collect before proceeding. After completion validate via
py -3.13 -B bench/check_m5_cuda_widetime.py and commit timing files.
Built isolated -Mode widescratch (nvcc success, GPU validation pending).
Reuses main-stream memory between GDP, attention and dense, enables
compact score stride, caps expert hidden tile at 128 after placement.
Side scratch separate. Check matched ordered routes, byte counts and
peak memory on full budget before considering 2048 or compact. If
desktop <2100 MiB prioritize payload16 then groupcli16, below 2200
sparsefetchsmall. All existing memory guards unchanged.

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
Session 59451 PID 13304 stream-singleprefix-13304 testing one 2048-row prefix with bounded scratch. First 2499 prompt matched output, 68.05 GB vs 151.154 original, peak 28583 MiB. Collect all four and ordered GPU checks before timing. Next compare 1024 vs 2048 bounded scratch with same uninstrumented binary and mirror timings if safe. Compact priorities unchanged.

## 2026-12-26 18:00 CET - Single 2048-row prefix traffic
Session 59451 complete. Four 5974-slot grouped GPU captures matched
all four output digests and 2916750 ordered per-layer expert choices.
Prompt fetch GB 68.050/68.448/41.071/41.258 vs two-pass bounded
99.525/96.731/73.809/72.362. Peak 28583 vs 28147 MiB. Decode MiB
per subsequent token 85.01/96.94/102.29/99.65, including a small
increase on edge prompts. Fetch payload only. No timing inference.
Session 20154 PID 54232 holds stream-singletime-54232. Same binary 1024 vs 2048 bounded scratch, first two controls passed. Collect remaining controls and 32 timings, resume -Mode singletime if eligible after 75. After completion run py -3.13 -B bench/check_m5_cuda_singletime.py and commit. Prior widetime report passes after refactor. Desktop 2669 MiB. Compact priorities and thresholds unchanged.

## 2026-12-26 18:10 CET - Candidate prefix CLI staged
Session 20154 PID 54232 still owns stream-singletime-54232. All eight
controls and 17/32 timings saved. Do not duplicate. Collect and rerun
py -3.13 -B bench/check_m5_cuda_singletime.py when complete.
Built an isolated candidate from unchanged engine/m5.cu with optional
--prefix-rows 1024 or 2048 for grouped sparse text only, ordinary
scheduling and default scratch otherwise. Nine CLI rejection checks
passed. Next run guarded -Mode prefixcli for 12 GPU controls including
stock, compare each against prior capture digest and output. Only
consider promotion after controls and timing review. If promoting,
preserve older pilot builders against their original source revision.
Prioritize payload16 then groupcli16 below 2100 MiB and sparsefetchsmall
below 2200. No compact wide CLI enabled.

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
Session 3109 PID 30748 holds stream-prefixe2e-30748. 32 final same-binary 512 vs 2048 timings active. Collect, resume guarded -Mode prefixe2e on 75 only if safe, report py -3.13 -B bench/check_m5_cuda_prefixe2e.py and commit. Desktop 2585 MiB. Prioritize payload16 then groupcli16 below 2100 or sparsefetchsmall below 2200. Do not enable compact 2048 without separate headroom analysis.

## 2026-12-26 18:29 CET - Balanced prefix screening
Session 3109 PID 30748 remains active under stream-prefixe2e-30748,
11/32 full-budget CLI timings recorded. Collect and verify report
before further GPU work. No concurrent GPU jobs.
Prepared guarded -Mode prefixe2e16 for 512 vs 1024 grouped 2262 slots.
Metadata --plan passed. Highest historical 16 GiB peak minus first
telemetry sample was 13787 MiB. At 2100 idle, adding worst observed
full-budget width differences (42 and 478 MiB) leaves estimated 455
and 19 MiB respectively. This is a screen, not proof of fit. Exclude
2048. Existing 2100 start and 16384 stop limits unchanged. Requires
both compact traces to match corresponding full-width routes and
outputs, 512 misses to match historical 16 GiB, and each timing to
match compact misses. No compact run yet. Prefer payload16 then
prefixe2e16 and groupcli16 below 2100, sparsefetchsmall below 2200.

## 2026-12-26 18:39 CET - Final grouped CLI result
Session 3109 and report passed. Same binary, 5974 slots, 64-block
split refill and grouped attention throughout. 512 to 2048 prefix:
pooled prefill 365.84 to 436.19 tok/s (+19.23%), mean cold TTFT
16.124 to 15.166 s, median paired 989 ms saved. Prefill, cold and
total improved 16/16 matched pairs. Decode 153.04 to 152.50 tok/s
(-0.35%), 3/16 decode wins. Overall peak 28034 vs 28498 MiB.
This width change helps reading. The 16 GiB target remains open.
18:40 CET. Session 56996 PID 22320 stream-stacke2e-22320 active. First two controls matched. Compare masked 512 vs grouped 2048 plus fixed warmup, same CLI, 64-block refill. Collect 8 controls and 32 timings, resume -Mode stacke2e if eligible on 75, report py -3.13 -B bench/check_m5_cuda_stacke2e.py and commit. Desktop 2585 MiB. Compact priorities and guards unchanged.
18:49 CET. Session 56996 PID 22320 still owns stream-stacke2e-22320. All 8 controls passed and 15/32 timings saved. Collect and report py -3.13 -B bench/check_m5_cuda_stacke2e.py before any next job. Prepared -Mode stackbytes with fresh CUDA counter binary for both CLI paths. Counter parser verified against four archived groupbytesfull logs, no new GPU launch. Run stackbytes next if full budget eligible, payload16 then prefixe2e16 below 2100 MiB, sparsefetchsmall below 2200.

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

## 2026-12-26 19:03 CET - STREAM W2 rank-one pilot
Session 1057 passed both routed calibration controls on GPU. Fit only
calwide, dominant W2 residual direction weighted by actual hidden states.
380 records x 3332 bytes (block I4 right, I8 left plus FP32 scales).
1393549633 total bytes within layer budget. Routed squared error
3222.757 to 3156.214 and calchat 19.592 to 17.034. Session 31987
PID 14920 stream-rankonepanel-14920 now running 39 development cases.
Replay folds outer product in FP32 before W2, calibration applies
separate correction after W2, so no bitwise equivalence claim.
Collect, verify KL/PPL/pass count vs momentpanel, commit results.
No confirm, no full repack. Desktop 2566 MiB, compact guards unchanged.

## 2026-12-26 19:10 CET - Reject first rank correction, test ridge
Session 31987 passed integrity audit on all 39 cases. Rankone passed
32/39, same as moment, mean KL .001334 vs .001324 and worst PPL
+1.510% vs +1.295%. All first tokens matched. Reject for promotion.
Session 98677 fit rankridge to combined W1/W2 errors on calwide only.
Same 3332 bytes per expert. Fold in FP32 before W2 in both calibration
and development. Routed calibration errors 3222.757 to 3181.029 and
19.592 to 17.372. Both controls passed. No confirm or full repack.
Session 82605 PID 3084 holds stream-rankridgepanel-3084. Collect and run py -3.13 -B bench/report_m5_cuda_rankonepanel.py rankridge and commit. If no gain, stop rank-one tuning and investigate calibration coverage or bit allocation. Desktop 2584 MiB. Prefer payload16 then prefixe2e16 below 2100 or sparsefetchsmall below 2200.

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
Session 13031 PID 53472 holds stream-distinctpair-53472. First replay passed integrity. Collect and run py -3.13 -B bench/report_m5_cuda_pairpanel.py --distinct --save then compare --joint, commit. Prefer payload16 then prefixe2e16 below 2100 MiB or sparsefetchsmall below 2200. Desktop 2580 MiB.

## 2026-12-26 19:29 CET - Reject deduplicated layer 65 ranking
Session 13031 complete. All 39 matched cases audited against joint.
Both-layer passes fell 27 to 22, mean KL .002929 to .002999, worst
PPL +2.482 to +2.536%, changed routing positions 583 to 635 of 4894.
Layer 67 alone stayed identical. Calibration error on unseen rows did
not transfer to development quality. Retain the joint reference.

## 2026-12-26 19:31 CET - Projected allocation pilot
CUDA sessions 65602 and 4972 compared isolated expert errors measured
after actual routed RMSNorm and up projection vs local relative error.
The second run used directly weighted packed terms instead of residual
reconstruction. At 65, same keep list, 16/16 calibration folds better
(.003630 to .002984 mean projected relative loss). 67 only 8/16 so
retain prior joint ranking there. No dev labels used for allocation.
Session 41304 PID 34712 holds stream-projectpair-34712. First three
GPU replays verified. Collect then py -3.13 -B bench/report_m5_cuda_pairpanel.py --project --save and compare --joint. Commit results.
No full repack or confirm. Prefer payload16 then prefixe2e16 below 2100
or sparsefetchsmall below 2200. Desktop 2580 MiB.

## 2026-12-26 19:33 CET - Priority reset to 16 GiB E2E
Robin flagged slow progress. Session 41304 still running, collect once
and audit --project --save. Pause new lossy packing variants after it.
First eligible GPU job is now -Mode stack16 below 2100 MiB desktop.
Four stored reference checks passed via --plan. The actual compact GPU
comparison is pending. Masked 512 vs grouped 1024 + fixed warmup,
same binary and 2262 slots. Check outputs, decode, prefill, TTFT and
peak per prompt. Keep existing guards. If blocked by desktop memory
prioritize profiling decode under expert cache pressure via guarded
GPU replay and reduce scratch or traffic. Do not count replay as E2E.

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
Session 2774 PID 51876 stream-stackhit-51876 active. Both 2499 controls passed. Collect, verify py -3.13 -B bench/check_m5_cuda_stackhit.py and commit. No full timing for credit alone. First priority stack16 when desktop <2100 MiB (2580 before test). Otherwise address actual server integration: serve_m5.cu already parses --mix-group but lacks --amix-from and defaults to 8192; test 4096 via isolated offline harness without launching services. Respect locks and memory.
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
## 2026-12-27 10:27 CET - interrupted sweep
Widebytes ABCCBA passed, matching output, logits, decode counts.
Eager / selective / selective + early TTFT 697.6 / 702.3 / 629.6 ms.
Wide piece payload across four prompts 144.29 / 111.79 / 111.79 GB.
Keep early routing with selective. Full device widepressure 12 GB cache
passed (20220 MiB device peak, 115.4..119.4 tok/s). Interrupted before
remaining points, no live worker. Checked stale owner 32736.
Prioritize stack16 if still under 2100 MiB and permitted after interruption.
Resume widepressure later, skips recorded 12 GB. No 16 GiB claim.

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
BAAB replication widerepeat16 session 61284 PID 30680 in flight. Collect, verify indices 4..7, commit. Next measure threshold 30 vs 50 or profile remaining slow prompts. Keep short gate off, confirm sealed.

## 2026-12-27 12:35 CET - selective verification replication
BAAB strict 16 GiB 102.11 -> 103.61 tok/s, 10/12 wins. Combined ABBA
and BAAB 22/24 paired wins, pooled 100.71 -> 102.50, 12 -> 17/24 >100,
min 96.6 -> 98.5. Mean offline reply 9.130 -> 8.984 s. Peak 15490 MiB.
Same 6 prompts x4 per arm, 48 exact outputs. Decode fetch -5.96%,
prefill 213.64 -> 213.78 GB per six. Time drift across blocks exceeds
the gain, so compare paired runs only. No sustained >100 claim.
widethirty16 session 81847 PID 19420 ABBA 30 vs 50 underway with deterministic replay checks. Next profile residual traffic for 2054/2499 or test 50 under residentfull. Keep confirm sealed.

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
widebins16 complete. Gate 0 confidence 0.40-0.49 rounded accepted 29.1%, 0.50-0.59 accepted 46.2%. Narrow ~10.6 vs wide ~15 ms verification. 50 plausible at 16 GiB. Keep default off at full.
12:51 CET wideend16 session 21772 PID 51568 strict 1536 cap crossover in flight. Collect, verify vs wideend27, commit driver and results. Then investigate cache-aware gating on broader dev fixtures, no confirm.

## 2026-12-27 12:58 CET - strict extended crossover
1536 cap, six existing fixtures twice per arm. 24/24 exact vs wideend27,
8/12 EOS per arm. Threshold 0 -> 50, pooled 101.82 -> 102.30, min 96.8
-> 98.6, above 100 6 -> 10/12. 8/12 paired wins, peak 15491 MiB.
TTFT 759 -> 761 ms, mean total 11.400 -> 11.352 s. Decode transfer
1915.03 -> 1799.85 GB per six. Gain small vs between-run drift.
widemulti16 ABBA session 73966 PID 47836 in progress with first control saved. Eight new dev prompts SV ZH DE FR AR ES JA EN 513..2355. Rebuild via venv-mistral-common bench/build_m5_stream_sparseinputs.py --multi (verified twice). Collect and verify, commit JSON. Full cache companion with same prompts next. No confirm.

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
13:11 CET widepair16 session 97667 PID 54576 underway. Interleave per request ABBA then invert, two rotations. First launch verified. Collect and commit pending JSON. Compare paired, then address short prompts under strict budget. Keep confirm sealed.

## 2026-12-27 13:16 CET - interleaved multilingual control
Strict 16 GiB 2262 slots. Within-process ABBA repeated twice, reversed
in paired processes, two rotations. Threshold 50 wins 15/16, pooled
101.95 -> 104.72 (+2.72%), min 95.9 -> 100.0. Strictly >100 in 15/16.
TTFT 691 -> 692 ms, mean total 10.327 -> 10.073 s. Peak 15503 MiB.
2323.04 -> 2184.70 GB decode per eight. All 32 outputs and logits
matched the per-policy controls. Smaller than launch-level gain. Use
this estimate for this panel. Does not isolate clocks from all drift.
13:18 CET shortghost16 session 78451 PID 39128 running. Per-expert GPU timestamps during decode only. A reload within 464 layer visits gets credit 116. First 2/8 launches exact, 381.10 -> 379.45 GB only. Collect remaining and verify before any claim. Next profile split refill vs verifier arithmetic on short prompts. No confirm.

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
## 2026-12-27 14:50 CET - selective MTP plus eight W2 layers
GPU lock stream-gateeight27-54872 session 36865 active, collecting second
audit then ABBA indices 2..5. Both dense demand maps verified. Fixed parser
shadowing the file tag and recovered panel 1 after checking the executable
and fixture hashes, rotation and gate. First audit avoided 151.646 GB net
including repair (95.29 ms), 15911 MiB peak. No gated timing claim yet.
Next collect session and verify with py -3.13 -B bench/check_m5_cuda_gateeight27.py.
If idle <2100 MiB run gateeight16, otherwise gateeightrepeat (BAAB 6..9)
after checking lock, memory and active jobs. No concurrent launches.
## 2026-12-27 14:57 CET - gated ABBA, asymmetric device load
Session 36865 exit 0. Both audits and all 12 pairs checked including
rounds, choices, narrow passes, hashes, EOS and repairs. 151.646 / 151.598
GB of requested W2 payload avoided per six including repairs. ABBA 101.53
vs 106.72 pooled, min 89.5 vs 103.6. Dense index 5 peaked at 19246 MiB
from 2047 idle, far above other runs, so DO NOT attribute the whole
difference to W2. Keep and disclose all data. No strict 16 claim.
BAAB session 28228 PID 47144 gateeightrepeat active, idle was 2102 MiB.
After exit run py -3.13 -B bench/report_m5_eight27.py gateeight27.
Report script reproduces 103.07 vs 107.07 fixed-depth controls. If idle
below 2100 and memory OK run gateeight16 then gateeight16repeat. Otherwise
prepare 20 GB pilot. No overlap, keep all existing guards.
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
Session 24788 PID 51740 gateeight16 still active on ABBA 2..5, check
before resuming. Next gateeight16repeat if idle <2100 MiB and RAM OK.
Use py -3.13 -B bench/report_m5_eight27.py gateeight16 after both.
New fixed-depth fullmap27/fulleight27 compiled successfully during demand
profiles only, before timing. If strict blocked or complete, run guarded
fulleight27 then fulleightrepeat for 20 GB cache (5974 slots). New GPU
paths untested. Do not rebuild existing reference binaries.
## 2026-12-27 15:17 CET - first gated 16 GiB eight-layer crossover
Session 24788 stopped code 75 after index 2. Once idle 2078, resumed
session 65113 exit 0. Revalidated complete ABBA from disk with new driver.
Six long offline inputs, two rotations, 7.6 GB cache 2262 slots. Same
output hashes, rounds, routing counts and repairs checked. Pooled decode
101.52 -> 105.02, min 97.9 -> 101.9, >100 on 8 -> 12 of 12. Mean total
9.070 -> 8.795 s, mean first token 766.13 -> 767.70 ms, prompt tokens
per TTFT second 2955 -> 2949. Peaks 15617 -> 15481 MiB device-wide.
RTX 5090 under strict budget, not physical 16 GB hardware or HTTP.
BAAB session 57169 PID 9864 gateeight16repeat running. Verify after exit
with py -3.13 -B bench/report_m5_eight27.py gateeight16. On 75 recheck
lock, idle <2100 and host memory before resume. New modes multieight16
then multieightrepeat for strict 8 languages, 8 prompts rotations 0/4,
reference widemulti16 indices 1/2. Untested, use when strict feasible.
Otherwise use fulleight27 and fulleightrepeat as planned. No overlap.
## 2026-12-27 15:20 CET - PAUSED at user request
Heartbeat deleted. Session 57169 exited after validated index 6 (15762 MiB
peak, 159.662 GB net requested payload avoided). Guard returned 75 before
the remaining results. No active pilot process or lock. ABBA complete,
BAAB incomplete. Do not claim a pooled reverse result or restart until
requested. On resume check lock, jobs and memory, then gateeight16repeat
for indices 7..9 using the existing validated files. Next use the
multilingual and desktop modes described above. No production promotion.
