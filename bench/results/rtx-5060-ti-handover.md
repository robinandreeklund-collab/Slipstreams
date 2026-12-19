# Handover: Slipstream v2 on the RTX 5060 Ti (2026-12-14)

Short version for the main agent. The full measurement record is in `bench/results/rtx-5060-ti.txt`. This file says
what was done, what came out, and what is still open.

## What changed in the repo

| file | what it is |
|---|---|
| `bench/results/rtx-5060-ti.txt` | the result file the guide asks for: card, checks, times, profile, sweeps, bandwidth fraction |
| `bench/results/rtx-5060-ti-handover.md` | this file |
| `bench/results/serve/rtx5060ti_c{1,8,32,64}.json` | loadgen output from `serve-bench.ps1` at `b6fb3ac` |
| `bench/results/serve/rtx5060ti-cc6a00c_c{1,8,32,64}.json` | the same at `cc6a00c` |
| `bench/results/serve/rtx5060ti-65a6a03_c{1,8,32,64}.json` | the same at `65a6a03` |
| `bench/ab-interleave.sh` | the round-robin A/B script every keep/drop decision was taken with (`STREAMS=n` for many streams; flags token-line changes) |
| `bench/pair-interleave.sh` | the same for pass mode (`V2_PAIR...`): tok/s, us/pass, tokens/pass, "tokens equal" |

The engine code is unchanged. The measurements came in fourteen rounds:
1. `b6fb3ac`: sweeps, profile, the tables further down.
2. `cc6a00c`: everything re-run against `b6fb3ac` binaries, run interleaved.
3. `65a6a03`: the open items of the first two rounds.
4. `dfb7ad0`: the list in `next-on-the-second-card.txt`.
5. `711a833`: the conveyor as a curve over its block count.
6. `085ff02`: the conveyor across batch sizes.
7. `9e2344e`: the coarse output layer and the norm threads.
8. `3f49cb5`: the coarse head across batch sizes.
9. `bdba78b`: what a graph node costs, and `V2_FUSE1`.
10. `74a05f9`: what a grid-wide barrier costs.
11. `6df337e`: the 9B on an 8 GB card.
12. `384f288`: the conveyor's L2 rule.
13. `8296c5e`: the free-memory check.
14. **`e37043e`, the latest `main`** (merged into this branch): the warning, and when a spill becomes visible.

Each round is a section of `rtx-5060-ti.txt`. The short version follows, newest first.

## Round 14 at `e37043e`: a spill is visible before the first step

- **The warning works**: 9B at 4,096 x 16 warns and serves, and `V2_STRICT_MEM=1` stops it with status 3.
- **The spill happens during setup.** The process's system-memory use at the check is already the final value, within
  42 MiB in 24 of 24 runs. A check there needs no warm-up steps.
- **Suggested threshold: 256 MiB.** Runs up to 138 MiB stay under 37 ms a step; every run of 122 ms or more has at
  least 760 MiB.
- The line moves: 2,048 x 32 and 1,024 x 48 spilled hard in round 13 and not here.
- Left to do: read the number from inside the engine (DXGI `QueryVideoMemoryInfo`, non-local). Untested.

## Round 13 at `8296c5e`: the free-memory check refuses too much

- **It refuses all four spilling 9B configurations, and also four that run at full speed**: 8,192 x 8, 4,096 x 16,
  2,048 x 24 and 1,024 x 32.
- **No `V2_FREE_MB` fixes it**: `cudaMemGetInfo` says 0 MB free in both groups. `V2_FREE_MB=0` (check off) is the
  workaround for those four.
- **What separates them** is the process's own system-memory use in Windows' counters: 74-138 MiB when it fits,
  836 MiB or more when it spills. Whether that shows already at the end of setup is untested.
- 2,048 x 32 is on the line: it spilled in two runs and not in two others.
- The `[memory]` line reads about 1 GiB too high here (5.50 against 4.52 GiB at 1,024 x 8).
- **My bracket was wrong**: it left out 4,096 x 16, which fitted at 7,701 MiB in use, above the lowest spill.

## Round 12 at `384f288`: the conveyor's L2 rule

- **The L2 rule works here with no knob set.** The 9B prints the `[pf1] ... conveyor is off` line and steps at
  9,853 us (conveyor forced off: 9,855, forced on: 16,475). The 2B keeps the conveyor (2,145 against 2,490 off).
  Both checks unchanged.

## Round 11 at `6df337e`: the 9B on an 8 GB card

- **The 9B check reproduces exactly on a second card**: `338DE218…15790C5`, 0 rows off, token line equal.
- **Turn the conveyor off for the 9B on this card: -40 %.** One stream: 17.4 ms on, 9.9-10.0 ms off. That is
  352 GB/s, 79 % of peak. 8 streams: 14.9 against 10.8 ms. No width helps (8-36 blocks), and the thread knobs
  stay within the spread. Likely cause (inference): one 9B product is ~44 MB against a 32 MB L2.
- **Memory**: 4.84 GB at 1,024 tokens and 6.72 at 8,192 (one stream). Past ~7.0 GB WDDM spills to system
  memory and the step slows 4-60x, with no error. At most: 8,192 tokens x 8 streams, 4,096 x 16, 2,048 x 24,
  1,024 x 32.
- 427 nodes a step for the 9B, 297 for the 2B, on both cards: the node count follows the model.

## Round 10 at `74a05f9`: what a grid-wide barrier costs

- **A grid barrier costs 0.74 us** (`barrier-cost.cu`; 0.69 at one block). The cost is the same from 4 to 72 blocks.
- **That is dearer than the graph node it would replace.** A node that does the same one add costs 0.63 us,
  and an empty node 0.40. A megakernel built on barriers would lose ~33 us a step here, not gain.
- On Windows `barrier-cost.cu` needs `-std=c++17 -Xcompiler /Zc:preprocessor` to build.

## Round 9 at `bdba78b`: what a graph node costs, and V2_FUSE1

- **Correctness**: the hash is unchanged, and the token line is equal.
- **A graph node costs 0.40 us here, against 1.2 us on the 5090.** `graph-node-cost.cu`: 297 empty nodes take
  119 us, or 187 us when each node writes. The cost per node is flat from 32 to 1,024 nodes, with no step at 128.
- **Launches are 5.5-8.6 % of a one-stream step here** (2,170 us), against ~39 % on the 5090. Fusion pays on
  the fast machine. Whether the difference is the card or the host cannot be told from two machines.
- My round-1 fit assumed the same ~460 us of fixed time on both cards. Here at most ~190 us of it is launches,
  and the rest is the latency-bound stages.
- **`V2_FUSE1=7`: no gain** (297 -> 249 nodes; equal, then +41 us). Keep it off.

## Round 8 at `3f49cb5`: the coarse head across batch sizes

- **Correctness**: the hash is unchanged, and the token line is equal.
- **The coarse head needs a batch cut-off: on up to 16 streams, exact from 24 on this card.**
  - Two bits against the exact head: 1 stream -10.6 %, 8 streams -4.7 %, 16 streams -0.9 %, then 24 streams
    +3.1 %, 32 streams +4.9 %, 64 streams +8.7 %.
  - One bit: -16.4 %, -9.9 %, -4.1 %, then the same as two bits from 24 up.
  - The bytes saved are per step, but the coarse pass and the exact sets are per column, so the cost overtakes
    the saving as the batch grows.
  - No token line changed at any batch size.
- Whether the cut-off scales with the SM count is unmeasured: the 5090 needs its own sweep.

## Round 7 at `9e2344e`: the coarse output layer and the norm threads

- **Correctness**: the hash is unchanged, and the token line is equal.
- **The coarse head is a clean win.** One stream, 8 interleaved rounds: exact 2,441 us, `V2_CHEAD=4` (two bits)
  2,179 (-10.7 %), `V2_CHEAD=2` (one bit) 2,042 (-16.4 %). The time saved is ~2.5-2.8 us per MB, close to
  the card's bandwidth, so the saving is almost all bytes.
- **Same tokens**: 1,000 tokens each from four prompts at 1 and 8 streams. Both coarse heads match the exact head
  in all eight cases.
- **`V2_NORM_TH`: keep 512.** 256 is +229 us and 128 is +261 us, also on top of the coarse head (+275).
  `head-and-norm.ps1` pairs the coarse head with 128 threads, which is the worst choice on this card.

## Round 6 at `085ff02`: the conveyor across batch sizes

- **Correctness**: the hash is unchanged, and the token line is equal.
- **On this card the conveyor should switch off from 16 streams, not 32 (`V2_PF1_MAXB=8`).**
  - Conveyor off, against the default 36 blocks: 16 streams -3.8 %, 24 streams -12.4 %, 32 streams -13.7 %
    (5,534 -> 4,778 us).
  - At 8 streams it still wins: off costs +216 us. 24-36 blocks is a plateau there, so 36 stays.
  - At 64 streams, turning it on costs +11.6 %, so the present switch-off there is right.
  - `V2_PF1_MAXB=8` alone: 16 streams -3.6 %, 8 streams unchanged.
- **The optimum moves with batch size.** More streams means more compute per byte read, so the conveyor's SMs
  cost more than its prefetch saves. That happens between 8 and 16 streams on 36 SMs, and at 32+ on 170.
- Suggest `MAXB = 32 x SMs / 170`, rounded to octets (8 here). Untested on a third card.

## Round 5 at `711a833`: the conveyor as a curve

- **Correctness**: the hash is still `FBA0FC30…4BBA5D`, and the token line is equal.
- **The conveyor wants about one block an SM on this card.** One stream, 10 interleaved rounds: 48 blocks (default)
  2,464 us, 36 blocks 2,389, 40 blocks 2,386 (-3 %, min and median). On the tuned layout the gain is 18-34 us. Both
  together give 2,370 against 2,464 (-3.8 %).
- **The curve, -1 and 1-170 blocks, with Nsight per kernel:**
  - The pull falls as 1/blocks until ~36-64 blocks (1,789 us at 36).
  - The products get faster with it, from the L2 prefetch: 1,213 us at 4 blocks, 757 at 36.
  - The stages get slower as the conveyor takes their SMs. Norm: 129 at 4 blocks, 213 at 36, 258 at 48, 437
    at 170. Activation: 62, 92, 95, 287.
  - Below ~24 blocks the step waits on the pull. Above ~40 it waits on the stages.
  - Past ~64 blocks the summed kernel time falls while the step rises, so the main stream is waiting to be
    scheduled.
- Suggest `blocks = min(48, multiProcessorCount)`: it keeps the 5090 default and fits this card. Untested
  elsewhere.

## Round 4 at `dfb7ad0`: the list from `next-on-the-second-card.txt`

- **Correctness**: the logits hash is still `FBA0FC30…4BBA5D`, the token line equal, with both layouts.
- **The HTTP regression is gone, and 65,536 rows should be the default.** HTTP c=1, three alternating rounds:
  98,304 gives 577-595 tok/s, 65,536 gives 597-619 (+3.5 to +4.0 % every round). In pass mode over the four
  texts, 65,536 is higher on every one (+1.4 to +3.0 %), +2.1 % summed (2,173 against 2,129).
- **`V2_MTP_ROWS2=4096` cuts the third column's cost but not its verdict.**
  - The cost over two columns falls to ~280 us a pass (8 %), from ~435.
  - But 4,096 rows loses chained drafts on the loadgen prompts. France: 2.18 tokens a pass, against 2.42 at
    32,768. Japan: 1.90 against 1.98.
  - Summed over four texts, every three-column configuration (2,105-2,142) is below two columns at 65,536
    (2,173).
  - It wins only France with `V2_MTP_ROWS2=32768`: 652 tok/s, +7.6 %. It loses 6-9 % on the chat text whatever
    it reads.
  - 4,096 was judged on one text, the same trap as 32,768 was.
- **`mm_bar`**: no shape opened.
  - It is only reached at `V2_BAR=1`, and the new limit is stricter here (36 blocks, not 170).
  - `V2_BAR=1` loses 280-350 us at every layout tried, and changes the tokens (joined activation scales, by
    design).
  - The default one-stream layout sweep is unaffected, so it was not repeated.

## Round 3 at `65a6a03`: the open items, measured

- **Correctness**: still bit-identical (`FBA0FC30…4BBA5D`, token line equal). Plain decode and HTTP are unchanged
  against `cc6a00c`: 555-556 tok/s at c=1 for both servers, alternating.
- **The third column (`V2_PAIR3`) does not pay as a default on this card.** The chained head costs ~260 us a pass
  (8 %) and the third column ~180 us more: a three-column pass is 12-16 % longer. It adds 0.05-0.55 tokens a pass,
  depending on the text:

  | text | best two-column | three columns, best | |
  |---|---|---|---|
  | t1 chat, 300 tokens | 524 tok/s (32,768 rows) | 475 | -9 % |
  | t2 free run, 300 | 516 | 517 | tie |
  | loadgen "The capital of France is", 256 | 600 (65,536) | **651 (98,304), 2.53 tok/pass** | +8.5 % |
  | loadgen "…dish from Japan is", 256 | 524 (98,304) | 500 | -5 % |

  It wins only on predictable text. Suggest a rule that turns the third column on only while recent chained drafts
  are held. The "smaller row count for the chained call alone" from `draft-width.txt` has no knob
  (`V2_MTP_ROWS` sets both calls), so it was not tested.
- **`V2_MTP_ROWS` over four texts, two columns, summed tok/s: 32,768 2,008, 65,536 2,114, 98,304 2,121.**
  32,768 wins 2-3 % on t1/t2 (a shorter pass) and loses 13-15 % on both loadgen prompts. 65,536 and 98,304
  are a tie overall; either is a better default than 32,768.
- **The conveyor hypothesis is confirmed.** With `V2_PF1=-1` the stages fall to 5090 times: norm 244 → 127 us
  (5090: 143), gdn 153 → 99 (87), activation 92 → 60. The products then lose the L2 prefetch (678 → 1,164 us), so
  the conveyor still wins net (237 us). The prize is ~200 us a step (8 %): keep the conveyor off the SMs while a
  stage runs. That is a code change; no block count does it.
- **Many-stream layouts win 3-5 %.** No token line changes. `V2_NO` defaults stay.

  | streams | default → best | `V2_LAYOUT` |
  |---|---|---|
  | 8 | 2,975 → 2,893 us (-2.7 %) | `4,8,4,8,2,8,2,4,2,6,8,1` (the one-stream layout) |
  | 32 | 5,572 → 5,270 us (-5.4 %) | `16,1,4,8,2,8,4,2,4,3,8,2` |
  | 64 | 7,787 → 7,429 us (-4.6 %) | `2,2,4,4,8,2,8,1,4,3,4,1` |

  `V2_LAYOUT` is one layout for all batch sizes, so the server cannot use these as they are. That would take a
  table by batch size (and SM count) in `configure()`.

## Round 2 at `cc6a00c`: one regression, with its cause

- **Correctness**: still bit-identical (`FBA0FC30…4BBA5D`, token line equal), with the default and the tuned layout.
- **Plain decode**: unchanged. Old against new binary, interleaved: 1 stream 2,493 / 2,494 us, 64 streams
  7,771 / 7,795 us. The tuned layout still wins: 2,386 against 2,478 us.
- **HTTP c=1: -8.6 %.** In three alternating rounds `b6fb3ac` gives 602-607 tok/s and `cc6a00c` gives 554-555.
- **The cause is the new `V2_MTP_ROWS` default of 32,768.** The pass is 5 % shorter (3,055 against 3,220 us), but
  yields 1.69 tokens instead of 1.95. With the row count set by hand on the new server:

  | `V2_MTP_ROWS` | c=1 tok/s | us/pass | tokens/pass |
  |---|---|---|---|
  | 32,768 (new default) | 552-554 | 3,054 | 1.69 |
  | 98,304 (old default) | 605-606 | 3,220 | 1.95 |
  | **65,536** | **619-621** | 3,140 | 1.95 |

- **This is not about the card.** The engine is bit-identical across cards, so which drafts are held is the same on
  the 5090. `draft-width.txt` judged 32,768 on 300 tokens of one text. The loadgen c=1 request ("The capital of
  France is", 256 tokens, `ignore_eos`) puts the knee above 32,768. **Suggest 65,536 as the default**, or judge the
  row count over several texts, the loadgen one included.
- c=8/32/64 over HTTP: unchanged within noise (2,572 / 5,503 / 7,893 tok/s).

## The card is a 5060 **Ti**, not a 5060 or a 3060

- The brief said RTX 3060. The machine has a **GeForce RTX 5060 Ti**: sm_120, **36 SMs** (checked with
  `cudaGetDeviceProperties`), 32 MB L2, 8 GB, 128-bit, 448 GB/s. Driver 616.92 (WDDM, the card also drives the
  desktop), CUDA 13.5.1, VS 2022 Build Tools 17.14.
- The updated guide (`cab082f`) gives the 5060 as 30 SMs. Same bandwidth, 6 more SMs here.
- Bandwidth-scaled target: **3.84 ms / ~260 tok/s** (the same as the guide's 5060 line).
- The toolchain was not on the machine: CUDA 13.5.1 and VS Build Tools were installed with winget. The weights came
  from `raess1/Slipstream-Qwen3.5-2B` with curl (Python/hf was not installed) and were checked against the Hub's LFS
  SHA-256s: all OK.

## Correctness: passed, bit-identical

- `--logits` over `bench/portable-check.txt` with `V2_Q=s3p5h`: SHA-256
  `FBA0FC301283F65516A712893784F23C2EB357487EAA5DFDB0C84CC5034BBA5D`. Matches; 0 rows where the argmax differs from
  the pick.
- Token line: `248068 271 248069 271 332 7734 1206 332 369 264 2716 11 19760 88 1857 421`. Matches.
- Both are also identical with the tuned layout below.

## The numbers

| | us/step | tok/s | GB/s (827.5 MB a step) | of 448 peak | of 427 measured read |
|---|---|---|---|---|---|
| defaults, 1 stream | 2,471 | 405 | 335 | 74.8 % | 78.4 % |
| tuned `V2_LAYOUT`, 1 stream | 2,386 | 419 | 347 | 77.4 % | 81.2 % |
| 5090 (guide) | 960 | - | 862 | 48.1 % of 1,792 | |

- **1.55x faster than bandwidth scaling predicts** (2.47 ms against 3.84).
- Fitting `step = fixed + bytes / bandwidth` through the 5090 and this card: **~460 us fixed per step, plus the
  weight stream at ~92 % of peak.** On the 5090 the fixed part is about half the step, which is why its fraction
  is 48 %. The fraction does not carry across cards. This is a fit through two points.
  **Corrected in round 9:** the fit assumes the same fixed time on both machines, and that does not hold. At most
  ~120-190 us of this card's fixed time is launches (0.40 us a node), and the rest is latency-bound stages that
  differ by card. Do not quote the 460 us or the 92 % as properties of the engine.
- Achievable read on this card: 427 GB/s (95 % of peak), from `bench/membw.cu` with the buffers cut to 2 GB.
- Many streams (defaults, min of 3): 8 = 2,988 us / 2,678 tok/s; 32 = 5,568 us / 5,747; 64 = 7,772 us / 8,235.
- HTTP (`serve-bench.ps1`, 256 tokens, median of 3): c1 603 tok/s (draft-head passes, 3,235 us/pass), c8 2,569,
  c32 5,510, c64 7,844; TTFT 5.2 / 11.8 / 26.5 / 46.2 ms.

## Where the time goes (Nsight Systems in the graph, defaults, per step)

- The products are not the problem. The output layer reads 222.5 MB in 552 us = 403 GB/s, **94 % of the measured
  read**. The other products show >500 GB/s because the conveyor has already pulled them into L2.
- The deviation is in the **latency-bound stages**:
  - `k_prep_norm`: 244 us here, 143 us on the 5090.
  - `k_gdn7`: 160 us here, 87 us on the 5090.
  - `k_prep_act_g` + attention: 94 + 56 us.
  - Together ~550 us, about the fixed term above. They are 1.7-1.8x slower than on the 5090 at nearly the same
    SM clock (2,812 MHz).
  - Hypothesis, not proven: the conveyor (`k_pf1`, 48 blocks, 1,703 us concurrent) holds a larger share of 36 SMs
    than of 170, and slows them.
- `ENGINE_PROFILE=1` gives the same picture. Under WDDM its syncs inflate the total to ~4.8 ms against the
  2.48 ms of the real graph step, so only its proportions mean anything.

## The sweeps, one knob at a time, one stream

Noise: 8 us within one sweep, up to ~30 us between sweeps. Rule: keep only a win of more than 15 us in an
interleaved run that holds on a re-run.

| knob | result |
|---|---|
| `V2_LAYOUT` | **Keep `4,8,4,8,2,8,2,4,2,6,8,1`**: -93 us min / -59 us median (-3.8 %). down 2,6 (-43) and gate+up 2,4 (-25) are clear; head 8,1 is at the edge (min only). in, in(attn), out: default best. |
| `V2_NO` | Cannot be swept at one stream: B is padded to 8, so 1 is the only legal value. |
| `V2_QT` | Keep 512. 128/256 are noise; 768+ loses ~50 us. |
| `V2_ACT_TH` | Keep 512. 256/128 cost 360-390 us. |
| `V2_NORM_TH` | Keep 512. 256/128 cost 220-250 us. |
| `V2_PF1` (extra) | Keep the default. 36-48 blocks is a plateau. 12-24 blocks or 72+ fall off a cliff (up to 4,058 us). Off costs +237 us. |

## Findings about the engine (not about the card)

1. **`V2_LAYOUT` on down can change the tokens.** With K = 6144: KT = 12 and ACT_GR = 3. `dn_groups()` keeps a
   scale per rotation group only when the slices are a multiple of 3. Slices 2 or 4 (layouts 2,4 / 4,4 / 4,2 /
   8,2) fall back to a shared scale, a different int8 activation quantization, and the 200-token line changes.
   This is by design, not a bug, but a layout sweep can silently change the numerics. A sweep should check the
   tokens, as `rtx-5060-ti.txt` did.
2. **`mm_bar()` refuses grids over 170 blocks ("every block resident")**, a 5090 count. It is only reached at
   `V2_BAR=1` (default 4), so it did not matter here. For small cards the limit should come from SM count x
   resident blocks.
3. **`bench/membw.cu` allocates 6 + 6 GB** and cannot run on 8 GB.
4. `serve-bench.ps1` runs under Windows PowerShell 5.1 (`pwsh` 7 was not installed). `bench/loadgen.exe` has to be
   built first (`cl /O2 /EHsc /std:c++17`).

## Open: decisions and code, no measurement left on this card

Everything left open has been measured (rounds 3-14). What remains needs a decision or code:
- **`V2_MTP_ROWS` default**: 65,536 (round 4: ahead of 98,304 on HTTP c=1 and on all four texts).
- **`V2_MTP_ROWS2` default**: 4,096 loses chained drafts on both loadgen prompts. Judge it over more than one
  text before keeping it; 32,768 was the better value on this card's four.
- **The third column**: off as a default. Gate it on the recent hit rate of the chained drafts if it is kept.
- **The conveyor**: width min(48, SMs) is in (085ff02). MAXB should scale too: 8 on this card (round 6, up to
  -13.7 % at 32 streams). As code, ~200 us a step (8 %) if it can stay
  off the SMs while the latency-bound stages run.
- **Layouts by batch size and SM count** in `configure()`: 1/8 streams `4,8,4,8,2,8,2,4,2,6,8,1`, 32
  `16,1,4,8,2,8,4,2,4,3,8,2`, 64 `2,2,4,4,8,2,8,1,4,3,4,1` on 36 SMs (-2.7 to -5.4 %). Today one `V2_LAYOUT`
  applies to every batch size, so the server cannot use them.
