# Mistral 5 Nano single-stream prompt experiments

All switches below are opt-in. Use the default single slot for these tests.
Use a private server for a single trusted user. The experimental cache
retains a token sequence and state across requests, with no user or
session partition. Cache hit counts and timing can reveal prompt reuse.

## Candidate configuration

Use the usual packed model, `--spec`, default adaptive draft policy, and
the default wide threshold of 384. For the experiments here, both arms
used the same fixed expert usage file, `--use-fixed --expert-cache-gb 20`,
5,974 expert slots, and a context of 32,800. Set the following variables
in the candidate server process only.

| Variable | Value | Effect |
|---|---:|---|
| M5_ROUTE_EARLY | 1 | Start exact routed transfers before the mixer on selective pieces. |
| M5_SELECT_MAX | 4096 | Fetch only routed nonresident experts for wide pieces up to this size. |
| M5_REPEAT_CACHE | 1 | Save the last prefill state and reuse it on an exact token sequence match. |
| M5_APPEND_CACHE | 1 | Also accept a strict extension that preserves every previous short-prefill batch boundary. Requires repeat. |
| M5_PREFIX_ANCHOR | 1 | If the batch schedule changes, try one earlier compatible boundary. Requires append and repeat. |

The wide reader rounds down to groups of eight, so 4,097 tokens can
use a 4,096-position piece and a one-token tail. Leave `M5_SELECT_FETCH`
unset. Setting it to 1 forces selective transfers even on large pieces
where losing the overlap between copies and computation can cost time.

The snapshot is taken before generation. The single live KV prefix stays
in the engine. Each snapshot stores about 30.2 MiB of recurrent and
drafter state on the GPU. Repeat also keeps 1 MiB of logits on the host.
The extra checkpoint is at the last complete multiple of 128, or the end
of the first batch for shorter prompts. Both extension paths require the
entire old token sequence to match the start of the new one. They replay
the suffix from the saved boundary, including the drafter join. Wide
prompts support exact repeats only. The client can read the reused length
in `usage.prompt_tokens_details.cached_tokens`. A changed history or an
incompatible schedule falls back to normal prefill.

## Optional reuse after an edit

Set `M5_BRANCH_CACHE=1` together with repeat, append and prefix anchor.
This changes only the anchor fallback. A shorter or edited prompt may
reuse the saved checkpoint when every token up to it matches and a cold
read would use the same batch widths to that point. At least one new
token must follow the checkpoint. The engine recomputes the final
drafter row of the prefix using the first token of the new suffix.
No new GPU snapshot is allocated. This mode does not reuse generated
assistant states or extend wide reads. It is off by default.

## Correctness check

Run `python -I bench/m5_cache_check.py selftest` without a server.
The live test uses a running local server on port 8298. With cache flags
unset, record to a fresh file using the following command.

    python -I bench/m5_cache_check.py record baseline.json

Restart the server with the candidate cache flags, keeping the other
settings the same. Use the same model and executable for both runs.

    python -I bench/m5_cache_check.py check baseline.json

For the optional edit mode, record with all cache switches off, then
restart with all four cache switches and run

    python -I bench/m5_cache_check.py check baseline.json --mode branch

The client compares generated text hashes, counts, finish reasons and
cache behavior for 35 streamed requests. It also checks the stream
terminator. The optional server variable `M5_LOGIT_CHECK=1` logs a
checksum over the raw first-token logits for separate comparison.
Disable this diagnostic for timings.

## Edited prompt results, 2026-12-21

On the RTX 5090, three fixed-width runs (no cache, branch, anchor)
each ran 30 stream checks and 10 synthetic chat requests. Generated
text, counts, finish reasons, first-token logits checksums and draft
token/confidence checksums agreed across all three runs. See
`bench/results/codex-branch`. The branch mode uses the existing anchor.

A separate single-stream HTTP test used adaptive drafting, no diagnostic
hashing, 20 GB expert cache, context 32800 and M5_SINGLE_BUFFER=1.
The only switch varied was M5_BRANCH_CACHE, off/on/on/off. Each run
included four fresh prompts and nine edits of the last number in
repetitive synthetic prompts of 143, 198 and 282 tokens. Sampling used
seed 1729, temperature 0.7, top_k 40, top_p 0.95 and low effort.
All 52 responses matched their counterparts including reasoning text
and token counts. All finished naturally.

| Mean per edit (18 per arm) | Anchor | Branch |
|---|---:|---:|
| First streamed text including reasoning | 658.2 ms | 117.8 ms |
| First nonblank answer content | 1040.7 ms | 428.5 ms |
| Completed response | 1051.2 ms | 437.9 ms |

Time to answer content fell by 613.9 ms and 610.5 ms in the two orders.
Fresh prompts averaged 922.2 vs 919.8 ms, with mixed signs by order.
Results apply to late edits that keep a checkpoint intact. They do
not establish a general chat or decode speedup. Test inputs, logs and
analysis are in `bench/results/codex-edit-speed`.

## Reference comparison, 2026-12-21

The reference was built from `9d55d0d` with one server option added to
pass the same 20 GB expert cache cap to the existing engine setting.
Both binaries used 5,974 slots. The candidate used the settings above.
Four fresh servers ran in reference, candidate, candidate, reference order.
Each replayed the same 35 inputs with automatic speculative window selection.
Six inputs covered new tables and tokenizer source. The previously truncated
question had a larger response budget. All 140 replies finished naturally.
The streamed text, token counts and finish reasons matched for each input.

| Metric | Reference | Candidate |
|---|---:|---:|
| Mean time to first streamed text | 464.67 ms | 343.74 ms |
| Mean time to visible answer | 1,138.33 ms | 1,032.36 ms |
| Mean time to completion | 1,317.33 ms | 1,214.40 ms |
| Aggregate decode throughput after the first token | 159.19 tokens/s | 156.00 tokens/s |

Time to visible content improved on 22 of 35 inputs. All 12 prefix hits
improved, with a mean gain of 21.7%. Among the other 23 inputs, ten
improved and the median change was 5.6 ms slower. Aggregate decode
throughput fell by 2.0%. The results apply to this workload and hardware.
See `bench/results/codex-refcompare` for the local data, build commands,
reference change and verification scripts.

## Earlier test with M5_SELECT_MAX=1024 and early routing disabled, 2026-12-21

One client replayed 29 inputs in the same order on four fresh servers,
baseline, candidate, candidate, baseline. The inputs included four short
chats with previously generated responses, two scripted five-turn chats,
and three code or document requests. All 116 responses matched per input
on streamed text, finish reason and token counts. One input hit its
512-token limit in every run. Twelve of 20 follow-ups per candidate run
reused a prefix.

| Metric across 58 requests per arm | Baseline | Candidate |
|---|---:|---:|
| Total time to first streamed text, including reasoning | 24.430 s | 16.762 s |
| Total time to first nonblank answer content | 64.597 s | 55.767 s |
| Total time to completed response | 74.715 s | 65.533 s |
| Aggregate decode throughput after the first token | 159.47 tokens/s | 164.37 tokens/s |

First visible content improved on 26 of 29 inputs after averaging the
two runs per arm. Excluding the length-limited input, total completion
time fell by 12.2%. These are local development results on a small
workload. The combined comparison cannot isolate individual switches.
The test logs and inputs are under `bench/results/codex-combined-auto`
in the development worktree.

## First draft cost experiment, 2026-12-21

On the historical streaming workload, two runs in opposite orders
against the capped reference gave 220.86 versus 218.08 tokens/s.
For structured text the candidate used 2228 rounds on average versus
2085, despite identical output. See codex-reverse/pooled.py and cost.py.

M5_PRICE_FIRST_DRAFT=1 charges one draft step to each choice when
deciding whether to propose two more tokens. This opt-in heuristic
changes only window selection. A separate off/on/on/off run used the
same binary, 8400 context, fixed 22 GB cache, adaptive drafting and
one structured warmup per server. All 16 outputs matched archived
bytes. Excluding warmup, aggregate throughput changed by +0.35% and
+3.99% in the two orders (+2.16% pooled). Structured +3.13%, dialogue
+1.38%, prose -0.84%. The comparator here is the same candidate with
this switch off. Do not extrapolate to the release. Test a gate based
on recent acceptance on held-out text before considering a default.
Results are in bench/results/codex-price-first.

## Second checkpoint for earlier edits

Enable M5_TWO_ANCHORS=1 in addition to M5_BRANCH_CACHE=1,
M5_PREFIX_ANCHOR=1, M5_APPEND_CACHE=1 and M5_REPEAT_CACHE=1 with --spec.
This adds about 30.2 MiB of recurrent state. Check against a fresh cold
baseline using python -I bench/m5_cache_check.py check baseline.json --mode two.
The codex-two test used 35 serial requests and ten edits per arm. The
first request seeded the cache. The remaining nine reused 128 tokens
each where the single checkpoint missed. Median time to first streamed
text including reasoning fell from 829.9 to 457.6 ms on that workload.
This was a diagnostic sequence, without reversal of test order.
