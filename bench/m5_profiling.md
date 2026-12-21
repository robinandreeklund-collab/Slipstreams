# Mistral 5 Nano profiling, 2026-12-21

One HTTP stream, 20 GB expert cache, context 32800, fixed one MTP proposal, no copying. M5_ROUTE_EARLY=1, M5_SINGLE_BUFFER=1, M5_SELECT_MAX=4096. Compare uninstrumented timing with each probe. Client time to first streamed text includes HTTP and can include reasoning.

## Generation

36 requests, 6 tasks, 3 passes per arm including warmup. Text, output ID hashes, initial logit hashes, lengths and stop codes matched. Means below exclude warmup. Times in ms per speculative round, not per token. Screen included in draft. Fetch counts are logical weight bytes per generated token, not physical bus utilization.

| Prompt tokens | Draft + screen | Target batch | Total | Expert MB/token |
|---:|---:|---:|---:|---:|
| 22 | 0.87 | 7.96 | 9.86 | 67.91 |
| 39 | 0.89 | 8.55 | 10.50 | 92.08 |
| 97 | 0.89 | 8.34 | 10.29 | 82.17 |
| 2960 | 0.93 | 10.35 | 12.39 | 81.26 |
| 11760 | 1.16 | 11.04 | 13.43 | 108.90 |
| 32368 | 1.58 | 11.95 | 15.09 | 104.69 |

## Wide prompt read

M5_PROFILE=1 enables CUDA event intervals in prompt_spec. Disable it for speed comparisons. Use --fetch-layers with the profile arm. Reprocess the two arms with python -I bench/m5_profile.py bench/results/codex-profile1.

At 11760 and 32368 tokens GDP input products plus recurrent state took 369.2/788.2 and 1011.4/2077.8 ms respectively. The 2960-token selective read changed from 565.1 to 664.6 ms client time with instrumentation. Its 420.6 ms routing interval includes host activity and synchronization. It cannot be interpreted as router arithmetic alone.

## Verification inside CUDA graphs

Only compile with -DM5_NSYS_VERIFY for a dedicated capture. Use nsys profile --trace=cuda --sample=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite with one scripted fixed-width request per process. The range covers step_batch of the 25th speculative round. Reprocess with python -I bench/m5_overlap.py bench/results/codex-trace1/short.sqlite bench/results/codex-trace1/long.sqlite.

One sample per input. The short verification span was 7.175 ms, including 0.090 ms with only k_fetchl running. The long span was 19.249 ms, including 4.917 ms with only k_fetchl and 6.732 ms overlapping other kernels. Trace overhead, kernel contention and prompt content prevent attribution to context length alone. The Windows profiler ran without CPU context-switch tracing. Fetch-only time is a timeline observation, not guaranteed removable latency or a measurement of RAM speed.

## Low-overhead selective read

M5_PROFILE=host times existing CPU synchronization and expert copy submission without CUDA event stamps. codex-host1 ran prefixes of the same input. 30 matched requests, four measured passes per arm after warmup. Medians in milliseconds.

| Tokens | Base client | Probe client | Logical GB copied | Host waiting for router counts and prior GPU work | Host copy submission |
|---:|---:|---:|---:|---:|---:|
| 512 | 354.66 | 357.65 | 16.33 | 313.77 | 2.09 |
| 1536 | 458.88 | 456.61 | 20.71 | 408.31 | 2.52 |
| 2960 | 549.30 | 552.64 | 22.97 | 475.10 | 2.80 |

These waits include queued work. Do not add host waits to GPU time. Next isolate selective expert traffic by varying cache residency on the same prefixes, then repeat the target batch traces across positions and tasks. Retain the output identity checks.

## Two-row verification, block size

The short Nsight trace had 100 launches of k_linsbt with 384 blocks, 256 threads per block and 3,072 output rows. Tested four instead of eight warps per block for those two-position products, leaving one warp per row and identical summation order. Both compiled to 48 registers per thread with no spills. The [72-request ABBA test](measurements/m5-2026-12-21/codex-lin128/summary.txt) used six prompts, fixed one draft, no copy, a 21 GB cache and 192 generated tokens. All output, initial logit, round-count and draft checks passed. Expert traffic was unchanged. Verification time changed by -0.11%, generation by -0.08% and client wall time by -0.01% with different signs by order. Reject the extra kernel variant. The experiment patch is archived alongside the results. Next isolate weight conversion and instruction costs in the 18,528-row GDP projections while keeping the existing order of floating point operations.

## GDP input, two-position verification

The 32 launches with grid X=2316 accounted for 1354.8 us (short) and 1385.1 us (long) of summed kernel duration in the original traces. The runtime probe confirmed six I8 projections. Each pass reads 18528 x 3072 x 1.125 bytes of logical weights and scales per layer, or 2.049 GB for 32 layers. This gives about 1512 GB/s of logical reads on the short trace. That number does not measure physical DRAM throughput or prove saturation.

Tested constant width 3072 with loop unroll 2, guarded on all six input widths and limited to the two-position group. The separate build used 40 registers instead of 48, no spills. [72 HTTP requests](measurements/m5-2026-12-21/codex-gdp2/summary.txt) under the same protocol as above matched on all checks, peak 29166 MiB. Verification took 0.44% longer, decode 0.35% longer and client wall time 0.45% longer (+0.50% and +0.39% by order). Only [3 of 24 verification pairs](measurements/m5-2026-12-21/codex-gdp2/paired.txt) improved. Reject this combination. The trial source and patch are isolated under results. Before further unrolling, compare throughput on the same weights for pure reads, conversion and full computation using CUDA events outside the HTTP timing path.

## GDP input: separating weight reuse from arithmetic

Two isolated CUDA-event runs on the actual 32 layers and deterministic nonzero synthetic activations. Default stream, 48 samples per cell after warmup, alternating order. Each interval launches 32 kernels. Streaming visits all 32 layers, repeat uses the same layer 32 times. Repeat changes locality, it does not measure a hardware cache hit rate. No HTTP, expert transfers or prompt reading in these measurements.

[Stage controls](measurements/m5-2026-12-21/codex-gdp-isolate/summary.txt) in ms, median streaming / repeat. Read + checksum 1.455 / 0.464, scaled sum 1.468 / 0.506, specialized I8 product 1.476 / 0.655, production product 1.362 / 0.590. All 1,185,792 specialized outputs matched production bitwise. The compiler schedules these kernels differently. The checksum costs more than production while streaming, so subtracting these numbers would give misleading component times. Production P2 time falls 57% with reuse. This supports a strong locality constraint for GDP inputs, without establishing the memory limit of the full engine.

[Stock kernel widths](measurements/m5-2026-12-21/codex-gdp-widths/summary.txt), streamed medians P1/P2/P3/P4/P8: 1.338/1.360/1.448/1.629/2.151 ms. Every position matched the single-position reference bitwise across all layers. P3 costs 6.5% more than P2 here, P4 costs 19.7% more. Next audit existing two-draft trials before any new run. Evaluate accepted tokens per second including drafting, rollback, expert traffic and attention. Keep the current policy pending HTTP evidence.

## One or two MTP drafts over HTTP

The earlier [20 GB screen](measurements/m5-2026-12-21/codex-width3/summary.txt) already favored one. [21 GB ABBA](measurements/m5-2026-12-21/codex-d2-abba/summary.txt) held the binary, prompts, fixed cache seed, copy disabled and 192 output tokens constant. 72 exact on text, IDs, initial logits and finish. Draft and round checks matched within each arm. Peak sampled 29184 MiB. Means exclude the first pass at each start. The fixed two-draft policy lost on all six tasks in both orders.

| Metric | One draft | Two drafts |
|---|---:|---:|
| Generated tokens per round | 1.671 | 2.011 |
| Target batch ms per round | 9.544 | 11.448 |
| Target batch ms per request | 1095.5 | 1093.0 |
| Draft including screening ms per request | 120.4 | 195.3 |
| Logical expert fetch GB per request | 15.58 | 17.85 |
| Decode ms per request | 1353.9 | 1419.8 |
| HTTP wall ms per request | 2069.1 | 2139.2 |

The second proposal increased useful tokens per round by 20.4% but target batch cost rose 20.0% per round. Nearly all of the batch savings disappeared before paying for the second draft. The 6.5% isolated GDP increase is not representative of the whole path. Fetch volume rose 14.6%, a correlated cost that can overlap computation. Keep two drafts experimental. This does not compare the adaptive policy with fixed one.

## Full speculative round trace

[Four consecutive rounds](measurements/m5-2026-12-21/codex-trace-round/summary.txt) from round index 24, including MTP, screen, verification, head and history, using scripted token IDs, 21 GB cache, fixed one. Nsight captured four k_screen calls per workload. Traced spans per round were 9.47 ms for prose and 17.52 ms for 32k. Screen 227 us and top-c 145 us per round were similar at both lengths. The long trace had 1737 us of k_asoft and 1306 us of k_amix_li per round. Inspect k_asoft by grid shape and active positions next. Kernel sums overlap across streams and profiling affects timing. CPU context switches were unavailable. Use HTTP for decisions.

## Sparse softmax, --soft-bits

The 32 two-position k_asoft calls accounted for 1561 of 1737 us/round of softmax time in the long trace. Use the existing list of selected positions to build a bitmap in shared memory. Enumerate set bits in each original thread's order. Keep the sum reduction identical. Enabled only by the experimental server flag on listed target batches with context capacity up to 40960 (BT=256). Other paths keep the original softmax.

[GPU differential test](m5_softbits_test.cu) checked 52 cases including 2048 boundaries, padding, tied scores, concentrated thread assignments and the last valid position. All score buffers including untouched entries matched bitwise. [Repeated CUDA events](measurements/m5-2026-12-21/codex-softbits-check/summary.txt) for two rows of 16 heads, synthetic random masks at 32368, median 177.86 to 30.85 us. The [72 HTTP requests](measurements/m5-2026-12-21/codex-softbits/summary.txt) used fixed one MTP draft, no copy, 21 GB cache, 192 generated tokens, ABBA, reversed prompts. Text, IDs, initial logits, draft hashes and rounds matched. Peak sampled 29167 MiB. At 32368 tokens generation fell from 1678.2 to 1577.6 ms (-6.00%, forward -6.13%, reverse -5.87%), client wall -2.79%. At 11760 tokens generation -2.24%. Short controls -0.05%. Keep opt-in pending adaptive policy and conversation reuse tests with the integrated build.

## Ordered attention value mixing, --mix-group

For listed attention in batched verification, the original k_amix_li had every thread scan 2048 indices just to accumulate its own class modulo four. Warp ballots and an exclusive scan now partition the list in shared memory. The order of each partial sum and the final reduction is unchanged. The optional server flag targets only the 256-dimensional head and 2048-position configuration. Single-row paths and defaults are unchanged.

[Integrated GPU test](m5_amix_test.cu), [timings](measurements/m5-2026-12-21/codex-amix-guard/summary.txt). All 425984 unrounded outputs across 52 inputs matched bitwise, including padding and skewed classes. Synthetic two-row median at 32368 positions fell from 125.84 to 39.34 us. The experiment used 38 registers and 37392 bytes of shared memory per block without spills.

[HTTP ABBA](measurements/m5-2026-12-21/codex-amix-group/summary.txt) compared soft-bits alone with soft-bits plus mix-group. Fixed one MTP draft, no copy, 21 GB cache, 192 output tokens. All 72 requests matched on text, IDs, initial logits, draft checks and round counts. Peak sampled memory 29167 MiB. On four long inputs mean decode fell 5.72% (5.60% and 5.83% by order), verification 7.17% and HTTP wall time 2.96%. Short control decode +0.08%. Decode improvements by prompt length were 5.92% at 11760, 5.77% at 15984, 5.20% at 24576 and 5.94% at 32368. The 24576-token prefix of L64 had no 12-token subsequences in common with L32 or nat. L16 overlaps them. The 24k input is a raw prefix, not a complete conversation. No cumulative claim against the original baseline until testing both flags together against neither with adaptive MTP.

## Prompt ingestion, Nsight Systems

[Wide reader trace](measurements/m5-2026-12-21/codex-trace-wide/summary.txt) and [time interval unions](measurements/m5-2026-12-21/codex-trace-wide/overlap.txt), one scripted capture per length, 21 GB cache. At 32368 tokens the kernel span was 2114.57 ms. The I16 product family ran 1536 times for 678.47 ms and k_gdp_walk took 349.69 ms. Host-to-device copies moved 34.99 GB over 606.4 ms. Of those, 562.55 ms overlapped kernels and 43.83 ms had no kernel active. This does not account for concurrent bandwidth contention. Prioritize the I16 products before adding prefetch work.

[Width ABBA](measurements/m5-2026-12-21/codex-gq7168/summary.txt). M5_GQ=7168 gives 56 tiles instead of 32. For grid X of 12, 24, 36 and 72 the resulting block counts are close to multiples of 340, the worktree's estimate of two resident blocks per SM. Both attention flags enabled, fixed one MTP draft, 64 generated tokens, 21 GB cache. 72 exact matches. Mean client first payload for four long prompts improved 1.58% in aggregate, 1.69% and 1.48% by order. At 32368 tokens 2109.9 to 2075.0 ms. Long decode time rose 0.24% and logical expert transfers rose 0.42%. The larger workspace can affect expert residency. Short controls varied by +1.17%. Keep 4096 as the default until testing variable sizing and lease pressure.

[Full I16 tile specialization](measurements/m5-2026-12-21/codex-i16full/summary.txt), same protocol, M5_GQ=4096. Compile the full 128-row path without tail tests or row indirection, retaining generic dispatch for the last partial group. All 72 exact checks passed. The compiler reported 64 bytes each of spill loads and stores instead of 12 at 128 registers. Mean long client first payload rose 1.29% (+1.43% and +1.15% by order). Short controls also slowed, so this does not isolate a causal spill penalty. No gain, reject. Patch retained with results only. Next test an input-length-aware width that leaves smaller prompts at 4096 and verify the expert loan size before adopting a larger workspace.

## Prompt GDP width within the existing workspace

The first [72-request screen](measurements/m5-2026-12-21/codex-gqfit/summary.txt) tried 7168 rows when the baseline workspace was large enough and 3584 for intermediate lengths. The 3584 case increased first-data latency at 11760 tokens by 1.48%, so it was removed.

Set M5_GQ_FIT=1 to try 7168 instead of 4096 for a wide read. The candidate must fit within the scratch memory already reserved by the larger of the attention and expert stages. Width resets at each open. Explicit M5_GQ takes precedence. The number of bytes passed to loan_for is always the baseline. This preserves the expert cache budget.

[Holdout ABBA](measurements/m5-2026-12-21/codex-gqguard/summary.txt). Six lengths from a different region of the L64 fixture, 64 generated tokens, one fixed draft, both attention flags, 21 GB cache. All 72 requests matched on output text, token IDs, initial logits, draft checks, stop and rounds. Paired scratch reservations and expert slot loans matched in both orders. Peak 29156 MiB. Width stayed 4096 at 8192, 12288 and 14336 tokens. It rose to 7168 at 16384, 21504 and 28672 tokens, reducing client time to first data by 1.80%, 2.91% and 1.12% respectively. Both orders improved at each eligible length. Logical expert transfers remained unchanged. Keep opt-in pending combined adaptive measurements.

## GDP walk output indexing

M5_STATIC_WALK=1 selects fixed output indices for the 16-row long-read kernel. Each warp still writes the same positions. With CUDA 13.5 on sm_120a the compiled kernel has zero local load/store instructions (previously 50 static LDL/STL instructions) and a zero-byte stack frame (previously 128 bytes). Both variants use 255 registers.

[HTTP ABBA](measurements/m5-2026-12-21/codex-gdp-static/summary.txt) with M5_GQ_FIT=1, --soft-bits --mix-group, 21 GB cache, one fixed draft, 64 generated tokens and zero cached prompt tokens. All 72 requests matched. Excluding the first repetition per prompt and arm, mean time to first data fell 4.85% across four long prompts and total time fell 3.62%. At 32k first data moved from 2075 to 1974 ms. Two short prompts averaged 2.19% slower to first data with conflicting signs across run orders. Keep this opt-in pending adaptive MTP and short-prompt validation.

[Kernel comparison](measurements/m5-2026-12-21/codex-gdp-static/differential.txt) found bitwise identical output and final recurrent state with a nonzero starting state, three key correlations, both rounding modes and lengths 1 through 9, 15 through 17 and 4095 through 4097. The guard row remained intact in all 90 cases.

[Adaptive MTP follow-up](measurements/m5-2026-12-21/codex-gdp-adapt/summary.txt) repeated the same comparison with automatic draft width and copy selection. The 72 responses matched in output, token IDs, initial logits and finish. Draft paths varied even within an arm. At 32,368 tokens first data went from 2065 to 1976 ms. Across the four long prompts first data improved 4.05% and total time improved 2.29%. The two tiny prompts averaged 3.3 ms more to first data. They are below the 384-token wide-read threshold, so this cannot establish a direct short-prompt cost of the new walk.

## Mistral GDP megakernel

M5_GDP_MEGA=1 combines key and query normalization, state updates, gate and output normalization in one block per head for batches of 1 through 8 positions. The convolution remains separate. Only the batched recurrence path uses this switch. Wide prompt processing, single-step GDP, paired lanes and --gdp-old retain their existing paths.

Build [the probe](m5_megakernel.cu) with the same model dimensions, -DM5_FLOAT_SUMS and -fmad=false as the server. It compares all output, state and optional rollback snapshot bytes at eight widths, two rounding modes and both snapshot settings. Times use CUDA events around eight replays of a 32-step graph, with 12 samples per arm in ABBA order. Repeated inputs and state addresses favor a hot cache. These figures describe the GDP subgraph only.

The [serial prototype](measurements/m5-2026-12-21/codex-gdp-mega/micro.txt) normalized keys one position at a time. At width two with snapshots it took 26.88 us against 19.74 us. [Parallel preparation](measurements/m5-2026-12-21/codex-gdp-mega/parallel.txt) instead prepares independent positions before the recurrence. The same comparison took 13.74 us against 19.70 us. Both passed all 32 cases. The parallel kernel used 92 registers, 19,968 bytes shared memory and zero stack bytes on sm_120a.

[Repeat on the integrated kernel](measurements/m5-2026-12-21/codex-mega-adapt/micro.txt) passed all 32 cases again. With snapshots, two positions fell from 19.69 to 14.57 us.

[Fixed MTP HTTP comparison](measurements/m5-2026-12-21/codex-gdp-mega/summary.txt) used one stream, a 21 GB expert cache, --spec --copy-min 0 --spec-fixed 1 --soft-bits --mix-group, M5_STATIC_WALK=1 and M5_GQ_FIT=1 in both arms. Each process served six prompts three times with zero prompt cache hits and 128 generated tokens. All 72 requests matched on prompt length, text hash, output token IDs, initial logits, draft checks, finish reason and round count. Exclude repetition zero and pair the remaining requests by prompt, repetition and run order. Verification time per round improved in 22/24 pairs and decode time improved in 19/24. Mean decode time fell 1.16% (918.75 to 908.12 ms). Mean HTTP wall time fell 0.21% (1861.65 to 1857.77 ms), with a 0.35% regression at 32k. Expert fetch volume was unchanged. These are repeated measurements on six inputs.

[Adaptive MTP HTTP comparison](measurements/m5-2026-12-21/codex-mega-adapt/summary.txt) repeated this with automatic width and copy selection. All 72 requests matched on output, IDs, initial logits and finish. Decode improved 6.02% (18/24 pairs) and HTTP wall time improved 3.06% (16/24 pairs). Long prompts improved 3.78% end to end in aggregate, with gains in both orders. The two short prompts regressed 0.43% with conflicting signs. Mean rounds fell from 81.375 to 76.250 even as measured verification time per round rose 8.02%. Across measured requests, width-four windows changed from 87 to 191 and copy rounds from 33 to 138. These policy changes confound attribution. The adaptive gain is a system observation, not an isolated kernel speedup. Keep opt-in pending another fixture with copy controlled.

[Adaptive MTP without copy](measurements/m5-2026-12-21/codex-mega-nocopy/summary.txt) repeated the 128-token test on the same binary and prompts with --copy-min 0. Both arms logged zero copy rounds. All 72 responses passed the output checks and matched the copy-enabled text hashes. Verification per round improved in both orders (2.63% and 0.97%). Mean decode time fell 3.34%, but increased 0.65% in the first order and fell 7.27% in the reverse order. HTTP wall time fell 2.18% overall with 15 wins in 24 pairs. The drafter paused 192 versus 307 rounds in the first comparison and 306 versus 64 in reverse. Copy selection alone cannot explain the variability. Keep the kernel opt-in and test a fixed width of four on other prompts.

[Fixed width four](measurements/m5-2026-12-21/codex-mega-fixed4/summary.txt) used --spec-fixed 3 --copy-min 0 with 192 output tokens, the structured fixture and five L64 slices from offset 32768. All 72 requests matched including drafts and round counts. Each arm logged 874 measured windows of width four and zero copy rounds. Verification improved 0.84% (22/24 pairs) and decode improved 0.55% (23/24 pairs, 0.56% forward and 0.55% reverse). HTTP wall time improved only 0.22% (13/24 pairs). This supports a small, repeatable decode gain under fixed scheduling. The earlier adaptive 6.02% result should not be used as a kernel performance estimate. Keep opt-in and prioritize profiling draft pauses and width selection.

## Draft pauses and verification prices

Two scratch builds recorded verification durations, selected widths, guard decisions and pause flags in memory, then logged them after generation. Each compared an experimental policy with the current selector in ABBA order, using the same six prompts as the adaptive no-copy run, 128 generated tokens, copy disabled and GDP fusion enabled throughout. Each run matched all 72 responses including IDs, initial logits and finish, with identical text hashes to the earlier copy-enabled run. The profiles exclude the first repetition per prompt and process. Width counts include forced probes.

* [All widths](measurements/m5-2026-12-21/codex-window-median/summary.txt) replaced each price with the median of up to nine recent verification durations after five observations at that width, excluding the first four rounds. [Round profile](measurements/m5-2026-12-21/codex-window-median/profile.txt). Paused rounds dropped from 192 to 128 and total rounds fell 5.31%, but verification time per round grew 8.54% and decode took 0.20% longer. The 24k slice improved 4.54% while the 16k fixture regressed 4.82%. Reject this change. On control traces the rolling median predicted the next observed width-two duration with lower median absolute error (0.781 vs 0.866 ms), but was worse at width one (0.519 vs 0.433 ms).
* [Limited use](measurements/m5-2026-12-21/codex-window-wide/summary.txt) used the width-two median only when deciding whether to continue drafting after a first proposal and recent first-proposal acceptance was at least 0.75. [Round profile](measurements/m5-2026-12-21/codex-window-wide/profile.txt). The 24k slice used exactly eight width-four rounds across four measured calls in each arm. Mean decode improved 0.64% with conflicting signs by order and a median paired saving of 0.95 ms. The 32k case accounted for nearly all the aggregate saving. No production change. Next compare decisions at identical prefix positions using actual accepted tokens per millisecond, especially the cost of obtaining second and third proposals.

## Matched prefix costs for one versus three drafts

[Fixed width ABBA](measurements/m5-2026-12-21/codex-window-anchors/summary.txt) used verification widths two and four on the same six prompts, 128 generated tokens, copy disabled and GDP fusion enabled. All 72 responses matched in output, initial logits, finish and token IDs. Width four reduced round count by 25.28% but increased logical expert transfers by 24.83% and decode time by 18.06%. Only the 24k slice improved (7.30%).

[Matched intervals](measurements/m5-2026-12-21/codex-window-anchors/aligned.txt) use the intersection of round start positions for each pair of measured requests. Each interval ends at the next shared position, so both paths cover the same tokens. Sum whole round times within each interval. Omit the unpaired suffix and the warmup repetition per prompt and process. The first proposed ID, confidence and first acceptance matched at all 1192 interval starts. The 2992 covered positions include repeats of the same inputs. At each shared start the extra two proposals cost 2.306 ms on average, with another 4.626 ms spent in verification. Only the highest confidence bin (at least 0.99) improved in aggregate. It still lost on both short inputs. This is exploratory since the interval endpoints depend on both paths and first confidence does not describe subsequent proposals.

[Confidence gate ABBA](measurements/m5-2026-12-21/codex-window-conf99/summary.txt) compared fixed width two with extending to width four when the current position was at least 8192 and the first proposal confidence reached 0.99. Copy and pauses stayed off. The structured fixture and five nested slices from offset 32768 generated 192 tokens each. All 72 responses passed the output checks and matched the earlier width-four text hashes. Decode fell 1.02% overall (1.00% forward and 1.05% reverse). HTTP wall time fell 0.55% with 17 wins in 24 pairs. At 16384 tokens decode increased 3.03% in both orders combined, despite reducing rounds from 103 to 80. Across all inputs logical expert transfers increased 10.50%. Keep the rule experimental. The comparison used fixed width two as control, so it cannot establish a gain over adaptive MTP. Next measure the marginal cost of expert transfers and continuation acceptance before extending a high-confidence first draft.

## Expert fetches by speculative phase

[Instrumented repeat](measurements/m5-2026-12-21/codex-window-misses/summary.txt) of the confidence gate used the same six fixtures and fixed width-two control. A scratch build copied one device counter on the serving stream after proposal one, after all proposals and after verification plus history. Host reads came after generation. All 72 responses matched and every per-round sum reconciled with request totals. Counts represent logical fetches of 3,342,336 bytes each. They do not measure PCIe stall time. The 16k decode regression repeated at 3.02%.

[Matched intervals](measurements/m5-2026-12-21/codex-window-misses/aligned.txt) covered 4424 positions in 1604 intervals, including repeated inputs. Among 588 intervals starting with an extension, the candidate averaged 20.84 extra fetches per interval, including 18.65 in verification plus history. When only two positions survived the initial wide round, the interval averaged 43.55 extra fetches and 7.63 ms extra time. When all four survived, it saved 2.85 fetches and 5.49 ms. Intervals can include more than one round.

Grouping by the second proposal's confidence suggested a testable rule. Below 0.95, intervals averaged 30.14 extra fetches and took 8.23% longer. At or above 0.95, they averaged 11.16 extra fetches but took 8.53% less time. This retrospective split does not include the cost of obtaining and then discarding a second proposal in the control path.

[Two-stage gate](measurements/m5-2026-12-21/codex-window-second/summary.txt) repeated the 192-token HTTP ABBA without the phase probes. At positions from 8192, try a second draft if the first confidence is at least 0.99. If the second confidence is below 0.95 discard that draft and verify only the first. Otherwise produce the third and verify all three. This test includes the discarded work. The control always uses one draft. Both disable copy and pauses and enable GDP fusion.

All 72 outputs matched. Decode improved 2.88% overall (22/24 measured pairs) and 3.44% across the five long prompts, with improvements in both orders at every long length. At 16384 tokens the new candidate was 2.92% faster than the control. Mean HTTP time improved 1.40% (20/24 pairs) and logical fetch volume grew 3.98%. The short structured input never triggered the gate. The thresholds were selected on this suite, whose five long prompts share a prefix. Keep the prototype isolated pending a comparison with the adaptive selector on independent inputs, including copy-enabled traffic.

## Adaptive draft selection on independent texts

[HTTP ABBA](measurements/m5-2026-12-21/codex-window-independent/summary.txt) compared the current adaptive selector against two-stage selection at positions from 8192 in ordinary MTP rounds. Both kept automatic copy, pauses, mandatory probes, --soft-bits, --mix-group, GDP fusion, static walk and wider GDP projection enabled. Each process served three repetitions of six raw string completions with 192 generated tokens, a 21 GB cache and no prefix hits. Response checks include warmups. Timing excludes each prompt's first repetition per process.

Inputs at 5497d14 were the first 42000 characters of engine/q4.cu, 43000 of tools/m5_ref.py, 55000 of MISTRAL5.md and 57000 of ANALYSIS-AND-MVP-PLAN.md, plus a synthetic 510-row inventory and a short dialogue. The five long inputs were 9282 to 17375 tokens with distinct prefixes. These are continuation tasks. They do not measure conversational quality.

All 72 outputs matched on text, token IDs, initial logits and finish. The candidate improved CUDA, Python and records decode by 2.06%, 1.86% and 3.69%, but regressed notes and plan by 6.10% and 1.55%. Decode rose 0.28% overall. [Round counts](measurements/m5-2026-12-21/codex-window-independent/breakdown.txt) show that on notes only 4 of 64 second proposals led to full extension. Width-one rounds fell from 121 to 4, while logical expert traffic grew from 17.50 to 21.29 GB per answer. Reject unconditional replacement.

[Selective extension](measurements/m5-2026-12-21/codex-window-selective/summary.txt) left ordinary adaptive decisions intact below 0.99 first confidence. At or above that threshold the 0.95 second-stage test applied. Fewer than two extensions in eight trials disabled the override for 32 eligible rounds. This was exploratory tuning on the same suite. [Round counts](measurements/m5-2026-12-21/codex-window-selective/breakdown.txt) and timings show 4.26% lower mean decode time and 2.74% lower HTTP wall time, with 16 wins in 24 pairs. All outputs matched the first comparison. CUDA regressed 2.85%. The short dialogue, where the override never ran, regressed 2.06%. Control mean decode time moved from 1316 to 1373 ms across experiments while the two candidate means were 1320 and 1314 ms. Separate server starts may produce very different window and copy choices. Keep this isolated until a within-process comparison can share startup calibration and balance request order.

### Sharing startup calibration

Two fresh processes each warmed all six prompts once, then served each prompt four times consecutively. Alternate ABBA and BAAB across prompts, reverse prompt order and invert each assignment in the second process. A is the regular adaptive selector, B is the selective override above. The harness verified assignment, equal initial costs within each process, zero cached prompt tokens and matching output hashes, token IDs, initial logits and finish across all 60 requests per comparison. Each pair consists of adjacent requests at positions 1 and 2 or 3 and 4. Cache contents and online timing observations may still differ.

[Copy enabled](measurements/m5-2026-12-21/codex-window-paired/summary.txt). Mean decode time fell 0.78% and HTTP time fell 0.46%. Only 11/24 pairs improved on either metric individually. The [breakdown](measurements/m5-2026-12-21/codex-window-paired/breakdown.txt) shows the gain concentrated in synthetic inventory rows, where copy rounds increased from 10 to 144 and decode time fell 10.58%. Excluding this prompt, mean decode increased from 1337.46 to 1346.42 ms. The short dialogue never entered the gate and still varied by 1.88%.

[Copy disabled](measurements/m5-2026-12-21/codex-window-pairnocopy/summary.txt). Same binary with --copy-min 0, [zero copy rounds](measurements/m5-2026-12-21/codex-window-pairnocopy/breakdown.txt). Mean decode fell 1.84% (16/24 wins) and HTTP time fell 1.08% (17/24 wins). The inventory advantage shrank to 0.24% with opposite signs across processes. The copy setting changed between experiments with separate calibrations. Keep defaults unchanged. Next isolate copy and extension together in a within-process factorial test on several structured inputs and nonrepetitive controls.

### Separating draft extension from prompt copying

[Within-process factorial comparison](measurements/m5-2026-12-21/codex-window-factor/summary.txt). Each of two processes warmed six prompts then rotated four treatments in balanced orders 0132, 1203, 2310 and 3021. Each treatment occupied each position once per input across the four blocks. Treatment 0 is adaptive MTP with copying, 1 adds selective extension, 2 disables copying on the original selector and 3 uses extension without copying. All 108 requests matched on text, IDs, initial logits and finish with 192 output tokens. GDP fusion and the prompt optimizations remained on.

With copying enabled, extension reduced mean decode time 5.15% on synthetic inventory, telemetry and JSONL rows. On CUDA, Python and notes it reduced mean decode time 0.31%, with opposite signs across processes. Disabling copying on the original selector increased decode time 9.24% on structured rows. Inventory gained only 0.34% from extension without copying, while telemetry and JSONL still gained over 8%. This interaction varies by input.

A prototype accounting issue affects interpretation of every selective-extension run through the factorial comparison. When the second proposal failed its confidence check, the prototype kept only one proposal and divided the elapsed cost of both by one. This can inflate the next draft cost estimate and influence copy selection. The HTTP times include all work. The original adaptive control never entered that branch. The follow-up counts all computed proposals before the confidence check.

[Corrected accounting on fresh inputs](measurements/m5-2026-12-21/codex-window-account/summary.txt). Two process-local ABBA/BAAB comparisons kept copying enabled and used 256 output tokens. Prompts came from the start of engine/serve_q4.cu and engine/dflash.cuh, a different slice of ANALYSIS-AND-MVP-PLAN.md, and synthetic events, SQL inserts and Markdown rows. All 60 responses matched. The corrected prototype reduced round count 11.94% but increased logical expert traffic 6.00%, mean decode time 0.70% and mean HTTP time 0.34%. SQL decode fell 6.91% while events increased 15.20%. The fixtures and response length also changed, so the difference between studies cannot be attributed to accounting alone. Reject the override as a general default and retain the original selector. Return optimization work to long prompt processing.

## Wide prompt convolution

[CUDA event sweep](measurements/m5-2026-12-21/codex-conv-sweep/micro.txt) compared the existing float4 kernel with ten variants. Names list channels per thread, loop unroll factor, positions per block and threads per block. All outputs and guard rows matched on nine lengths from 1 to 7168. Rotating forward and reverse order gave 22 samples per variant and timed length. The 1/4/16/128 tile reduced median time from 397.70 to 371.92 us at 4096 and 684.26 to 652.34 us at 7168. Its 7168 p90 rose to 1076.38 us. A single-kernel median cannot establish an HTTP gain.

[Packed intermediate](measurements/m5-2026-12-21/codex-conv-packed/summary.txt) combined that tile with storing the already BF16-rounded convolution outputs as 16-bit words and expanding them in GDP readers. Existing workspace reservations stayed unchanged. [All 90 comparisons](measurements/m5-2026-12-21/codex-conv-packed/diff.txt) matched on output, guard and recurrent state including partial groups and the 4096 boundary. The 72-request HTTP ABBA used fixed one-draft verification, copy disabled, static walk, GQ fit and both attention flags. No prompt cache hits. All response checks matched. First data at 32368 tokens rose from 1998.96 to 2224.13 ms (+11.26%). Both orders regressed. Reject the combined change.

[Scalar tile alone](measurements/m5-2026-12-21/codex-conv-scalar/summary.txt) kept the original float intermediate and changed only the convolution kernel to 1/4/16/128. All 72 HTTP checks matched. First data averaged 0.68% earlier across four long prompts. The 32368-token case changed from 1972.655 to 1972.306 ms with opposite signs in the two orders. The two short controls bypass this kernel but improved 3.57%, so the experiment cannot resolve a reliable 32k gain. Keep the existing implementation and return to I16 product profiling.

## I16 products by shape

[Nsight breakdown](measurements/m5-2026-12-21/codex-i16-shapes/summary.txt) and [time interval unions](measurements/m5-2026-12-21/codex-i16-shapes/overlap.txt) with static walk, GQ fit and both attention flags. One scripted capture per length. At 32368 tokens the captured span was 1990.53 ms. The 960 I16 kernels totaled 643.57 ms. Launch order matched the six GDP products in every group. Key projection (9216 outputs by 3072 inputs) took 284.39 ms, value projection 148.87 ms and query projection 96.04 ms. Device copies without concurrent kernels accounted for 40.86 ms of host-to-device activity. The older trace used a different configuration.

[Block order](measurements/m5-2026-12-21/codex-i16-order/micro.txt). Synthetic I16 inputs with 3072 columns, three output widths, six input lengths, both final rounding modes and an output guard. 192 variant checks matched bitwise. Case 0 is normal order, 1 transposes the grid, larger numbers group weight tiles into stripes of that width. At 7168 positions and 9216 outputs, transposition changed 1940.51 to 1940.24 us and stripes were slower. Reject without HTTP testing.

[Register pressure](measurements/m5-2026-12-21/codex-i16-reg/micro.txt). Same fixtures, 216 bitwise checks. The four settings are minimum blocks per SM requested from the compiler, unroll of the two scale groups, input tiles and weight tiles. Cases 0 through 6 used (2,2,4,4), (1,2,4,4), (2,1,4,4), (2,2,2,4), (2,2,4,2), (2,1,2,4) and (1,1,4,4). CUDA event medians over 28 rotating forward and reverse samples per variant favored case 1 for all nine timed shapes. At 7168 by 9216 it took 1768.06 vs 1834.58 us. The compiler reported 206 registers and no spills vs 128 registers with 12 bytes each of spill loads and stores.

[HTTP ABBA](measurements/m5-2026-12-21/codex-i16-http/summary.txt). M5_I16_REG=1 selects a minimum of one block per SM for individual I16 products with nD input columns and at least nD output rows. This covers the Q, K and V projections. The default stays at two. Same executable, one fixed draft, 64 generated tokens, copy disabled, static walk and GQ fit with both attention flags. All 72 requests matched in prompt length, text, finish, initial logits, draft checks, token IDs and rounds. At 32368 tokens mean client first data fell from 1973.68 to 1957.66 ms (0.98% and 0.64% faster by order). Across four long inputs first data improved 0.65% and wall time improved 0.44%. The short controls bypass this change but improved 1.29%. Keep opt-in pending a within-process holdout with shared startup calibration.

[Shared-calibration holdout](measurements/m5-2026-12-21/codex-i16-paired/summary.txt) switched only the I16 register budget per request in a scratch server. Each of two processes warmed six prompts then alternated ABBA and BAAB across prompts, reversing both prompt order and assignments in the second process. Fixed one draft, copy off, static walk and GQ fit, attention flags on and GDP fusion off. The long fixtures use the initial token and slices of L64 at offsets 14885, 24127, 39991, 11375 and 33123 for lengths 32368, 28671, 21629, 16399 and 12313. The short control uses the first 83 IDs of bz/struct. Slices overlap and are not independent workloads.

All 60 responses matched on text hash, token IDs, finish, initial logits, draft checks and round count. No cached prompt tokens. Excluding warmups, client time to first data improved at every long length in both processes, with 15 wins in 20 adjacent pairs. At 32368 tokens it fell from 1983.80 to 1964.44 ms. Across long inputs first data improved 0.80%, engine time 0.66% and wall time 0.68%. Short control results varied (+5.38% and -9.71%). Keep opt-in pending more diverse workloads. The wrapper failed to append the final lock-release line after the test. The lock was confirmed free and re-running validation reproduced the saved summary.

### GDP walk at VB16 with static output indices

[Stage probe](measurements/m5-2026-12-21/codex-gdp-phase/diff.txt). At 4096 positions with uncorrelated synthetic keys the sampled block spent roughly 2553 cycles on dot products, 1600 on recurrence and output, 1221 on reduction and 902 on state update per group. Clock reads and instrumentation increased kernel time from 1022 to 1243 us. Use these numbers for prioritization only. Repeating the first input group changes the answer and is diagnostic only.

Two independent sweeps used three key correlations, eleven lengths from 1 to 4096, two rounding modes and five candidates each. All 660 output, guard and final state comparisons matched byte for byte. Timings are CUDA event medians of 12 rotated samples with rounding enabled at the three lengths used in the long prompt.

* [Column groups](measurements/m5-2026-12-21/codex-gdp-columns/diff.txt) of 1, 2, 4, 8 or 16 retained the per-column FMA order. No consistent improvement over 32.
* [Partial double buffering](measurements/m5-2026-12-21/codex-gdp-prefetch/diff.txt) used cp.async for the first 4 to 20 key rows and register prefetch for the remainder. Even the best candidate at 4096 took 1217–1223 us versus 1020–1025 us.

Neither candidate advanced to HTTP. Keep the existing walk. Next investigate repeated reduction work across warps while preserving addition order.

### Shared GDP reduction

With M5_STATIC_WALK=1 and the 16-row walk, M5_SHARED_REDUCE=1 gives each half-warp four of the 32 columns. Each thread sums eight partials in the original order, scales the result and reuses the first partial's shared memory. One extra block barrier makes the result available to all consumers. The default remains off.

[Five layouts](measurements/m5-2026-12-21/codex-gdp-reduce/diff.txt) matched 330/330 checks using the sweep above. Variant 2 retains the original layout and assigns column group warp + 4 * (lane / 16). At 4096 positions it took 854–857 us vs 1019–1027 us. The [integrated probe](measurements/m5-2026-12-21/codex-gdp-shared/probe.txt) runs with m5_prompt_probe.exe --shared-check and adds 4097 and 4099 to cover state carry across the 4096 split. All 78 comparisons matched including the output guard.

[Paired HTTP](measurements/m5-2026-12-21/codex-gdp-reduce-http/summary.txt) repeated the I16 shared-calibration holdout protocol above with I16 enabled in both arms. Only the GDP reduction switched within each process. All 60 requests matched, including draft checks and initial logits. No prompt cache hits. Excluding warmups, client time to first data at 32368 fell from 1977.66 to 1926.60 ms and wall time from 2458.81 to 2407.01 ms. Across the five overlapping long inputs first data improved 2.25% (18/20 pairs), wall time improved 1.64% and decode took 0.38% longer. The short control bypasses the kernel and varied by process (+5.82%, -4.34%).

[Server integration](measurements/m5-2026-12-21/codex-gdp-shared-http/summary.txt) checked the ordinary server with the option enabled against the paired reference on the same six prompts twice. All 12 matched. This checks integration only. The timing comparison above uses the experimental build with per-request switching.

### Profile after shared reduction and fixed I16 tiles

[Two 32k captures](measurements/m5-2026-12-21/codex-gdp-profile/summary.txt) used L32 with I16 register tuning and the same static walk. Sharing reductions reduced GDP time from 265.78 to 218.94 ms across 288 calls. The kernel span went from 1953.34 to 1917.49 ms. With shared reduction enabled, [interval unions](measurements/m5-2026-12-21/codex-gdp-profile/overlap.txt) show 565.06 of 606.56 ms of H2D copies concurrent with kernels. This measures overlap, not the effect of contention. I16 alone occupied 626.77 ms. The live log writer hit a sharing violation during summarization. Both complete SQLite traces were validated again offline.

M5_I16_FIXED=1 together with M5_I16_REG=1 makes the individual Q/K/V products use all four row tiles per warp, removing dynamic row checks inside the repeated multiply loop. The last partial block fills unused input rows from its first valid row. Output stores still check row bounds. Both settings default off.

[Two padding strategies](measurements/m5-2026-12-21/codex-i16-live/micro.txt) compared the reference (0), repeating the first row (1) and zero fill (2). All 168 checks matched. The first-row approach uses the existing copy helper. [Integrated m5_i16_fixed_probe](measurements/m5-2026-12-21/codex-i16-fixed/micro.txt) matched 84/84 checks with an independent output guard. All 12 timed shapes improved. At 7168 by 9216 the median fell from 1867.58 to 1711.81 us.

[Paired HTTP](measurements/m5-2026-12-21/codex-i16-live-http/summary.txt) repeated the shared-calibration protocol above, with shared GDP reduction and I16 register tuning in both arms. All 60 requests matched, including initial logits and draft checks. No prompt cache hits. Excluding warmups, client time to first data at 32368 fell from 1939.03 to 1891.77 ms (2.39% and 2.48% by process). Across five overlapping long inputs first data improved 2.12% (18/20 pairs) and wall time improved 1.67%. The short control bypasses I16 and varied by process (+8.53% and -8.23%). [Production server check](measurements/m5-2026-12-21/codex-i16-fixed-http/summary.txt) repeated all six prompts twice with both options enabled. All 12 matched the paired reference. The paired experimental build supplies the performance comparison.

### Extending fixed tiles to the remaining GDP products

M5_I16_REG=1 with M5_I16_FIXED=2 extends the Q/K/V path to individual gate (3072 to 1536), output (1536 to 3072) and combined decay/beta (3072 to 128) products. Mode 1 remains Q/K/V only. The default stays off.

[Three alternatives](measurements/m5-2026-12-21/codex-i16-gate/micro.txt) compared the default (0), one minimum block per SM (1), fixed tiles alone (2) and both (3). All 252 comparisons matched. Fixed tiles alone regressed. Both together won all 12 timed shapes. The [expanded probe](measurements/m5-2026-12-21/codex-i16-all/micro.txt) checks all six shapes at 14 lengths in both rounding modes, with a guard row. All 168 matched. Timing columns give positions, input width, output width, reference and fixed times in microseconds.

[Paired HTTP](measurements/m5-2026-12-21/codex-i16-gate-http/summary.txt) used the same two-process protocol and overlapping prompts as above, with Q/K/V fixed in both arms. All 60 requests matched, including draft checks and initial logits. No prompt cache hits. Excluding warmups, client first data at 32368 went from 1899.63 to 1889.41 ms, with 0.02% and 1.06% reductions by process. Engine time at that length fell 0.76%. Across long inputs first data improved 0.71% (14/20 pairs), engine time 0.69% in each process and wall time 0.54% (12/20 pairs). The short control varied by process (+7.06% and -6.79%). Keep experimental given the small effect. The [ordinary server](measurements/m5-2026-12-21/codex-i16-extended-http/summary.txt) matched the paired reference on all 12 integration requests.

### Shared copy matching across Qwen4 and Mistral

[Streaming HTTP regression](measurements/m5-2026-12-21/codex-copy-http/summary.json) for 55f4a59 against its parent. Four separate servers received six messages each sequentially at temperature zero, 128 tokens maximum and 2048 context. Qwen4 used s4 with DFlash, one slot, ENGINE_KEEP=0 and ENGINE_COPY=8. Mistral used --spec --copy-min 8 with a 21 GB expert cache and fixed expert-use input. Compare each model only against its own previous version.

All 12 pairs matched in streamed text channels (SHA-256 of sorted JSON excluding the role), prompt and completion counts, finish reason and token signatures. Qwen4 signatures hash the prompt and reply ID log line. Mistral signatures use the server output ID digest. Qwen4 took 16 copy rounds in each run, Mistral 26 then 24. Four Qwen4 cases stopped naturally. Both other Qwen4 cases and all Mistral cases hit the length limit. These checks cover generated prefixes, not speed, tool calls or concurrent requests.

### FP4 expert scheduling and tail occupancy

Qwen4 groups jobs of eight for one expert and shares unpacked weights in q4_wide.cuh and q4_exp.cuh. Mistral already sorts by expert and shares a weight tile across up to 128 rows. We tested temporal locality across adjacent tasks, which may span different experts. The arithmetic stayed in Mistral's own kernels.

[First sweep](measurements/m5-2026-12-21/codex-fp4-group/summary.txt) used uneven synthetic expert loads, both directions, three lengths and eight rotated CUDA event samples per case. All 18 comparisons matched the reference bytes, including hidden codes and scales. At 32368, summed medians were 10.70 ms per layer for the reference and 13.26 ms for the existing M5_PROD4 path. Transposing the grid or allowing more registers did not improve the total.

[Adjacent jobs](measurements/m5-2026-12-21/codex-fp4-near/summary.txt) interleaved 2, 4, 8 or 16 tasks per weight tile before advancing to the next tile. Ten rotated samples per case. Group 16 took 10.63 vs 10.79 ms at 32368. [Sensitivity](measurements/m5-2026-12-21/codex-fp4-skew/summary.txt) used synthetic counts from ten distinct choices per position. Modes 1–4 draw from the first 64 experts with probability 0, 50, 80 or 95 percent before duplicate rejection, otherwise from all 512. The 16-task layout won three totals but lost on uniform counts. All 56 additional comparisons matched.

[Paired HTTP](measurements/m5-2026-12-21/codex-fp4-http/summary.txt) switched only the task layout in a scratch server using the prior two-process protocol with I16 mode 2, shared GDP reduction and 21 GB cache. All 60 requests matched, including draft and initial logit checks. First data at 32368 went from 1877.39 to 1874.59 ms. Across long inputs first data took 0.05% longer and wall time took 0.09% longer. Keep the existing layout.

[Actual routing](measurements/m5-2026-12-21/codex-fp4-counts/summary.txt) used M5_COUNTS on the same long fixtures plus L64 slices at offsets 27000 and 31000 for 8192 and 2048 tokens. Exclude the startup pass of 1024 positions. The wide path rounds down to a multiple of eight. Each fixture covers 28 layers. The 83-token control skips this path. Unused rows are a fraction of scheduled capacity, not a time estimate. The current kernel already skips some math for tails. Smaller blocks need a separate measurement, especially at 2048 and 8192 positions.

### Expert format feasibility, offline only

[Size and reconstruction results](measurements/m5-2026-12-21/codex-expert-format/summary.txt). Reused the Qwen4 encoder at beam 64, widening 4, on both matrices of release experts (layer, expert) = (5,0), (34,255), (66,511). Decode original MXFP4 with m5_ref.Store. Use pack_q4's rotation, per-row scale and qformat tile encode/decode, with NumPy default_rng sign seed 10 * layer + matrix index (0 or 1). W1 has 768 columns. Rotate in blocks of 256 and reshape consecutive row pairs to 1536 columns for storage only, reversing the reshape before scaling. All 18 code round trips matched the chosen quantized codes. This paired-row layout would need a new kernel. The padded column is a size estimate for padding W1 to 1024, without a corresponding error measurement.

Sizes extrapolate to 29 x 512 experts with FP32 scales per recoded row and one FP32 sign vector per recoded matrix per layer. Original scales cost one byte per 32 weights. No container headers or runtime workspace included. Output error is relative Frobenius distance from W2 ReLU(W1 x)^2 with 64 synthetic standard-normal inputs per expert (default_rng seeded by layer, float32). No activation quantization, routing or language quality is measured. Keeping W1 native and recoding W2 alone at 3.5 bits projects 45.29 GB with 6.55% mean relative output error. Do not substitute this for the exact path.

[Scale probe](../m5_scale_probe.py) takes the release directory as its argument. It round-tripped 80 scale matrices at each of three bit widths. Store one bitmap bit per 256 scales, one byte minimum per packed group and raw exceptions. Two-bit deltas save 3.952% of sampled expert bytes with unchanged weight codes. This excludes alignment, lookup tables and GPU decoding cost. Measure the latter before drawing throughput conclusions. No HTTP test or model replacement in this experiment.

### Smaller FP4 prompt blocks

[Isolated measurements](measurements/m5-2026-12-21/codex-fp4-small/micro.txt). Synthetic top-10 routing without replacement from 512 experts, mt19937 seed 7 + mode. Modes 1, 3 and 4 draw 0%, 80% and 95% of proposals from the first 64 experts and the remainder from all 512. Compare 128x128 against 64x128 (128 threads, four weight vectors per thread, separate scale loads) and a mixed schedule using the latter only for tasks of at most 64 rows. Prebuilt task lists exclude scheduling cost. Ten CUDA event timings per configuration with rotating order. All 36 output comparisons matched byte for byte.

Summing the six medians per length, 64 rows everywhere cost 2.00%, 15.13% and 18.34% more time at 2048, 8192 and 32368 positions. Mixed changed time by -0.86%, +6.94% and -0.73%. Keep the default. At 2048 only, mixed W1 won all three cases (-5.05% summed), while W2 regressed 3.16% in aggregate. Replay real expert counts for W1 before integrating any scheduling change. No HTTP or expert cache involved.

### W1 replay with actual expert assignments

[28 layers](measurements/m5-2026-12-21/codex-w1-replay/micro.txt). Instrumented the prompt pass immediately after k_seat on the 2048-token L64 fixture (BOS plus 2047 IDs at offset 31000). The HTTP text hash, finish and completion count matched the earlier counts run. Captured 512 totals and 20480 grouped position IDs per layer. Each position appeared ten times, IDs increased within each expert and padded capacity matched 1737472 rows across the layers.

Replayed those lists with synthetic operands in the W1 probe above. All 56 comparisons were byte-exact. Summed medians in ms were 19.8688 baseline, 20.6563 small (0/28 wins), 19.5562 mixed (27/28 wins). Mixed saved 0.3126 ms before the cost of forming separate lists. The replay excludes the HTTP path and expert cache. Skip integration and HTTP A/B given the small absolute effect. Return to the long-prompt I16 profile.

### Fixed I16 block size and register limits

Grouping the shared GDP 32k trace by grid width and registers gives K 282.04 ms, V 141.13, Q 92.27, gate 50.32, output 48.00 and decay/beta 13.02. This trace predates fixed tiles. Qwen4 wide kernels reuse unpacked weights across columns, but the trellis decoder cannot directly replace the two integer products here.

Both probes use the fixed 128-row path with one minimum block per SM as case 0. Six shapes, 14 lengths, both final rounding modes and a guard row as above. Adjacent kernel diffs describe experimental copies of k_prod. Timed shapes use rotating forward/reverse order and CUDA event medians.

* [64 rows](measurements/m5-2026-12-21/codex-i16-half/micro.txt), 128 threads, two minimum blocks, vector weight scales. All 168 checks passed. 12 samples per setting. K at 7168 regressed 5.81%. The narrow decay/beta product improved at all four lengths, 76.59 to 49.44 us at 7168. Do not switch all shapes.
* [Register caps](measurements/m5-2026-12-21/codex-i16-cap/micro.txt), cases 1/2/3 replace launch bounds with maxnreg 160/192/224. All 504 checks passed. 24 samples per setting. The first two spilled 92/88 bytes each way and lost every timing. 224 and the 255-register reference had no spills. 224 won 24/24 timings, reducing the sum of medians 1.10%. K at 7168 went from 1730.86 to 1705.98 us. Test adjacent spill-free caps before paired HTTP. No production changes or end-to-end speed claim.

### I16 spill threshold and paired 32k HTTP

[Five caps](measurements/m5-2026-12-21/codex-i16-nearcap/micro.txt) against the fixed reference. Cases 1 through 5 use the previous experimental kernel with 208, 216, 224, 232 and 240 registers. 840 bit and guard checks passed. 36 timing samples per case. Spill loads and stores each measured 80, 12, 0, 0 and 0 bytes per compiler report. 224 and 240 both won 24/24 timings, with sums of medians down 0.91% and 1.13%.

[Paired HTTP](measurements/m5-2026-12-21/codex-i16-nearcap/paired.txt) uses m5_vram.settings with the same server switching only the fixed I16 kernel per request. Case 0 is the reference, 1 uses maxnreg 240. One process per profile, 32368 L32 tokens and 64 generated tokens, adaptive MTP, no prompt cache hits. Full sequence 0101101001, restricted 1010010110. Exclude first two requests per process from averages. All 20 matched on request, text channels, output IDs, initial logits, length and finish. First and wall are milliseconds, speed is generated tokens per second. Peaks cover both arms in each process. The candidate won 2/4 first-data pairs in each profile. Retain the reference. Investigate four 8192-position pieces in the restricted profile and measure repeated expert transfers.
