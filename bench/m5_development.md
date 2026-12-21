# Slipstream development log, 2026-12-21

All figures below are local HTTP measurements. Defaults stay unchanged. Compare identical inputs and sampling settings within a model. First streamed text can be reasoning. Record first visible answer separately. Use the GPU lock, a private fixed copy of the expert usage table, and the live log. Reserve the machine for interactive chat while its flag or lock is present. Start below 2,500 MiB and stop the test above 31,300 MiB.

## Single-stream Mistral

1. Drafting. With --spec, --mtp-adaptive-cost selects the window using measured time per token. In codex-online (96 responses, ABBA), gains were about 2% for three long inputs and dialogue. Prose lost 1.37%. Keep this opt-in pending more workloads and longer outputs.
2. Expert transfers. M5_PREFETCH_EXPERTS=12 predicts expert demand from past routes. Test against zero with M5_ROUTE_EARLY=1, M5_SINGLE_BUFFER=1, M5_SELECT_MAX=4096. In codex-prefetch (132 matching requests), 8,025 of 8,918 predicted transfers per arm were used. Mean first stream time on selective prompts fell from 468.1 to 458.8 ms, with 0.61% more experts moved. The long control group regressed by 0.98%. Keep opt-in and test a threshold for small JSON inputs.
3. Prompt ingestion. codex-read21 varied --expert-cache-gb from 20 to 21, holding one draft fixed. Among selective prompts, mean time to first streamed text after warmup fell from 485.0 to 465.7 ms. The two orders both improved. All 132 response checks passed. At 4,037 and 8,338 input tokens, median client times were 517.0 and 692.2 ms respectively (about 7,810 and 12,050 prompt tokens/s including HTTP and the first model step). Validate the combination with adaptive decoding before changing defaults.
4. Context. See [cache instructions](m5_cache.md). Two checkpoints recovered 128 tokens on each of nine edits of a 290-token prompt. A second 135-request run on the paired-capable executable (codex-final-cache) agreed on emitted token IDs, initial logits, draft checks, text, lengths and stop reasons. Cold vs two checkpoints measured 839.8 vs 456.1 ms median to first stream data on the repeated edits. Measure hit rates across different edit positions and context lengths.
5. Empty replies. Set M5_UI_DIR to the absolute ui folder to serve updated assets. At a reasoning-only length limit, Continue explicitly submits another request. On one story prompt 1,024 tokens followed by 4,401 more produced 2,464 visible characters. An uninterrupted run reached 8,192 with none. Resubmission can change the token sequence. No automatic retry.

## Concurrency and measurement

6. --slots 2 --no-long-read interleaves two plain decodes in eight-token slices. --batch-slots additionally runs two active decode rows together. Use ENGINE_CTX=2048 or less. No speculative decoding or cross-request cache in this mode. Compare total completion tokens per wall second and per-stream latency. The codex-pair test passed overlap, exact output, cancellation and queue refill. Its 256-token suite measured 130.35 vs 157.01 total tok/s, but 6 of 8 responses in each arm had no visible text. Gate wider parallelism on exact output, cancellation, queue refill and a repeatable 1.5x throughput gain.
7. Window experiment. In the HTTP server --spec --spec-fixed N selects 0 to 3 drafts. M5_LOGIT_CHECK=1 enables diagnostic checksums. In codex-width3 the 48 results agreed on text, emitted token IDs, initial logits, length and finish. One draft won all six measured repeats. At 32,368 prompt tokens, speeds for 0/1/2/3 drafts were 94.8/115.3/106.6/96.4 tok/s. This screen used one measured repeat per case. Avoid promoting a policy from this alone.
8. Regression. Run python -I bench/stream_suite.py --model NAME --streams 1 --runs 2 --out SERIAL.json against the matching local server on port 8298. Repeat with --streams 2 --baseline SERIAL.json --out PAIR.json. The suite compares content, reasoning, finish and token counts. Use separate files per model. The short output cap measures generation throughput and can truncate before visible text. Qwen4 also has the inherited tools/same_check.py vectors. codex-qwen matched all three serial and all eight concurrent historic answer digests. The four short streaming cases used a different tokenization and drafter from Mistral. Do not rank the models by raw tokens per second.

All result directory names refer to bench/results. Per-case checks are evidence for the tested inputs only.

## Completed-answer comparison

codex-pair-long ran one, two, two, one streams with a 48-token warmup suite per launch, a 1,536-token limit and 2,048 context. Each arm completed the same four tasks with 4,318 output tokens. All 16 answers finished naturally and matched the reference for their task. No drafter was active in either mode.

| Metric | Serial | Paired |
|---|---:|---:|
| Total generated tokens per second | 145.17 | 163.90 |
| Visible characters per second | 297.94 | 336.38 |
| Median first visible text per request | 3.93 s | 6.97 s |
| Median request duration | 7.93 s | 12.29 s |

The two speed ratios were 1.137 and 1.121, pooled 1.129. Keep one slot for interactive chat. Before testing more slots, profile attention and recurrent kernels that still run once per lane. Compare against a draft-enabled single stream as well. Report total throughput and time to first visible text separately.

From the worktree root, reproduce the comparison with

    python -I bench/stream_abba.py bench/results/codex-pair-long/one-a.json bench/results/codex-pair-long/two-a.json bench/results/codex-pair-long/two-b.json bench/results/codex-pair-long/one-b.json
