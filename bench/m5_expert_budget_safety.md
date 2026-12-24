# Automatic expert-budget warmup and physical residency follow-up

This isolated follow-up to 46a9e57 addresses the source observations in perf23 ac28f1d and actual ab001 capture behavior. The original implementation and runtime guard snapshots remain unchanged. No GPU execution or compilation was performed in this worktree.

## Physical 16 GiB counterfactual

The byte model uses each device's own measured NVML total and decimal `ENGINE_MEMFLOOR` default 2600 MB as one independent bound, plus 1200 MiB internal late reserve, CUDA `cuda_free−2 GB`, any explicit cache cap, and 81 groups of 29 row2 slots. Example with actual device total 16,376 MiB, existing allocations 7,942 MiB, CUDA total 16,376 MiB and free 8,434 MiB:

| Bound | Available |
|---|---:|
| NVML physical limit minus late reserve | 7,234 MiB |
| NVML total minus default 2,600,000,000 byte floor | 5,954.45 MiB |
| CUDA free minus 2,000,000,000 bytes | 6,526.65 MiB |
| Selected 67 × 29 row2 slots | 1943 slots, 5,935.2578 MiB |

The default driver floor is binding. Total predicted occupancy with measured 719 MiB late growth is 14,596.2578 MiB. The exact before-cache driver-floor limit for 67 groups is 7,961.18896484375 MiB; adding one byte beyond it selects 66 groups. In contrast, the simulated 5090 (32,607 MiB, explicit 18,220 MB floor) retains 2349 slots at 7942 MiB before the cache and sufficient CUDA free. This is a CPU model, not measurement on a physical 16 GiB card. The 2600 MB floor is preserved, rather than automatically reducing it to fit more experts. The strict decimal-MB reader rejects malformed, negative, nonfinite or overflowed values under automatic mode. Default/fixed mode retains existing parsing.

## Lazy residency

Actual ab001 B log: before allocation 8,323,047,424 bytes; 2349 row2 places require 7,524,016,128 bytes. The immediate NVML `used_after` equals the before value. The next 0.3-second watchdog sample shows 15,114 MiB, consistent with the allocated slab. This delayed WDDM/NVML visibility is why immediate `cudaMalloc` telemetry alone is insufficient. The previous planner already charged the entire predicted slab via the before-query budget.

The follow-up touches every slab byte with cudaMemset before slot pointers are published, including any slots that have no initial expert in the use record. It synchronizes then samples NVML for at most 250 ms, charging the greater of predicted before+cache and actual observed used. This avoids undercounting when NVML lags or external memory was released during allocation. The existing bounded retry reduces the ceiling by a whole layer group on allocation/touch OOM or physical pressure. Non-recoverable CUDA errors still terminate startup. A new measured resident check after initial cache fills and before the screened head/warm graph work allows at most 48 MiB of loader/metadata overhead out of the selected 1200 MiB reserve, requiring 1152 MiB remaining. The resulting condition exceeds 719 MiB measured late growth plus the existing ready margin 384 MiB. A failed post-publication check aborts startup; it does not move graph-bound or expert-table pointers.

New diagnostics `expert-budget-resident-probe predicted=... observed=... charged=... wait_ms=...` and `expert-budget-resident total=... used=... charged=... cap=... margin=... ok=...` distinguish predicted and actual physical occupancy. Existing `expert-budget-plan`, `expert-budget-selected` and `expert-budget-check phase=ready` remain. No guarantee is made about unrelated processes allocating during an active request; use the existing external watchdog.

## Warm and low-slot path

The auto flag now explicitly rejects `--cold-graphs` or disabled token graphs and validates that warmup captured at least one graph. Supported configurations continue to require compact row2 single-slot speculative text serving, no configured vision or debug pool, context≤32768 and normal batch128. The new warm status includes the actual graph count. This ensures known lazy checkpoint tables are warmed before the service listens. Direct debug `M5_TRACE_DECODE_PATH` CUDA allocation now uses the same guarded `card_own` helper (16 MiB buffer), preserving its fixed-mode allocation size.

A small decode pool may have only522 slots; normal synchronous wide prefill requires at least one lendable slot above the two-layer floor1024. The extended AS_NEEDED floor896 may permit other loans but does not permit the normal restoring `warm()` flow. Auto mode therefore uses the normal floor to decide whether to prepare the wide reader. It skips preparing unused tables entirely when the longest HTTP prompt is below the long-reader threshold, or when slots≤normal floor. With normal lendable capacity it attempts a representative warm length (1024, or at short contexts the largest valid group of eight rows below the server context). `LongRead::warm(rows)` now returns whether `open` and the complete read succeeded. If preparation succeeds but normal warm fit fails, check that resident slot and loan counts were restored, synchronize, destroy the joined weights, tasks, feeder and host tables, and serve using the warmed token path. This conservatively forgoes potentially viable cold extended loans at sub-1024 slot counts. Non-auto mode keeps the original fixed 1024 warm semantics and its normal log path. Actual auto wide readiness/fallback reasons are logged as `expert-budget-long-reader enabled=1 reason=warm-fit` or `enabled=0 reason=configured-off|short-context|loan-floor|format|no-warm-fit`. The original wide reader startup informational line appears for successful auto warmups only.

CPU regression source and Python model verify the actual-card counterfactual, byte boundaries, delayed residency accounting, ready/resident margins and warm choices at 522/896/1024/1025/1943/2349 slots and short/disabled contexts. Python tests pass offline. The C++ regression source includes strict decimal floor parser checks and static/ordinary arithmetic assertions; it has not been compiled by this agent per instruction. Existing ab001 and CPU guard snapshots have not been changed. A new build's extra runtime markers can be captured with a separately generated audit when needed.
