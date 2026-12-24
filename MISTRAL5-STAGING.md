# Mistral 5 Nano RC3 staging on Windows

This is the internal staging guide for RC3 `12c8df8f30ebfcb1433fdd3ad6e4d4df02644f77`. It combines the RC2 text-stop server, Mistral tool-choice validation and optional startup pack trimming. Automatic expert capacity, SSE2 loading, host-load overlap and pack trimming are opt-in.

## Build from a clean checkout

Use an x64 Visual Studio 2022 Developer PowerShell with the C++ Build Tools, Windows SDK and CUDA 13.5 from the central build. Start at the repository root. Choose an output directory outside the source checkout when preserving a clean tree. Set `$BuildDir` to that directory before running these commands.

```powershell
git diff --exit-code 12c8df8f30ebfcb1433fdd3ad6e4d4df02644f77 -- engine tools/build-m5-stage.ps1
git status --short -- engine tools/build-m5-stage.ps1
& .\tools\build-m5-stage.ps1 -OutDir $BuildDir -PlanOnly
& .\tools\build-m5-stage.ps1 -OutDir $BuildDir
```

The preview prints the three NVCC argument arrays without creating files or invoking the toolchain. The build recompiles `engine/vision_native.cu` for `sm_120` and `engine/serve_m5.cu` with `compute_120a`/`sm_120a`, `-fmad=false`, the released model dimensions, row2, lifted weights, reuse history, float sums and native vision defines. It links the two fresh objects with cuBLAS, OLE32, Windows Imaging Component and Winsock. The generated `serve-m5-stage.exe` and its SHA-256 belong to the selected output directory. Record the source revision, compiler versions and generated hash for each staged binary. Comparisons requiring the same binary should reuse that exact file and digest.

## Text launch profiles

Use the released Mistral 5 Nano pack and keep its original checkpoint shards available as described in [MISTRAL5.md](MISTRAL5.md). Set `$PackedModel` to the packed directory, `$ExpertUse` to the expert-use seed file and `$BuildDir` to the build output directory. The central comparisons used seed SHA-256 `077d757ed9a7c8e6e25b6667615a5eb77fd1529399eac85dae69f7346aed8974`. Use a fresh PowerShell process to avoid inherited tuning flags. The example uses loopback port 8298. Use one test server at a time.

Configure the common text settings first. Use a single slot and select the profile values from the table before launch.

```powershell
$env:ENGINE_CTX = '32768'
$on = @(
    'M5_ROW2_RESIDENT', 'M5_ROW2_PREPARE_PAR', 'M5_TOPC_WARP',
    'M5_PACKED_KV', 'M5_PACKED_MTP_KV', 'M5_COMPACT_SCORES',
    'M5_COMPACT_STATE_SNAP', 'M5_COMPACT_HISTORY_SNAP', 'M5_COMPACT_SCRATCH',
    'M5_SINGLE_BUFFER', 'M5_ROUTE_EARLY', 'M5_STATIC_WALK', 'M5_SHARED_REDUCE', 'M5_I16_REG',
    'M5_PREFILL_FIT_AUTO', 'M5_PREFILL_FIT_RESCUE', 'M5_PREFILL_FIT_QWIDE',
    'M5_PERIODIC_DRAFT', 'M5_PERIODIC_EIGHT', 'M5_PERIODIC_CACHE', 'M5_PERIODIC_SIXTEEN',
    'M5_PERIODIC_BRAKE'
)
foreach ($flag in $on) { Set-Item -Path "Env:$flag" -Value '1' }
$env:M5_EXPERT_BUDGET_AUTO = '0'
$env:M5_GQ_FIT = '0'
$env:M5_I16_FIXED = '2'
$env:M5_SELECT_MAX = '32768'
$env:M5_FORK_FETCH_BLOCKS = '128'

# 16 GiB qualification profile on the 32 GiB test card
$env:ENGINE_MEMFLOOR = '18220'
$env:M5_DECODE_BONUS = '232'
$env:M5_FIT_PIECES = '2'
$CacheGB = '7.525158913'
$env:M5_ROW2_SIMD_BOUNDS = '0'
$env:M5_ROW2_OVERLAP_LOAD = '0'
$env:M5_PACK_TRIM_UPLOADS = '0'
```

| Qualification profile | `ENGINE_MEMFLOOR` (decimal MB) | `M5_DECODE_BONUS` | `M5_FIT_PIECES` | `$CacheGB` (decimal GB) |
|---|---:|---:|---:|---:|
| 16 GiB budget on the 32 GiB test card (2,349 fixed expert slots) | 18220 | 232 | 2 | 7.525158913 |
| Full fixed-budget test card (6,815 expert slots) | 2579 | 0 | 1 | 21.830078465 |
| Physical 16 GiB settings for automatic sizing | 2600 | 232 | 2 | 7.525158913 |

Use the third row with `M5_EXPERT_BUDGET_AUTO=1` for the physical 16 GiB auto scenario. For a same-capacity fixed/auto replay on the test card, alternate `0` and `1` under the first row. Keep the third row's cache value as a ceiling. Device occupancy, the driver floor and CUDA reserve can select fewer slots. The 2600 MB scenario was simulated on the larger card in prior qualification and its matched profile selected 1,943 slots. Treat 2,349 and 6,815 as measured fixed-profile counts for the test card. Enable only the requested startup options below and keep automatic sizing off for the fixed profiles.

For synthetic A/B qualification, set `M5_LOGIT_CHECK=1`, `M5_TRACE_LOANS=1`, `M5_ROW2_PREPARE_TRACE=1` and `M5_KV_LAYOUT_TRACE=1` in every arm. The expert-use file is frozen by `--use-fixed`. The native vision code is linked for build parity. Auto requires a text-only launch with `SLIP_VISION_WEIGHTS` unset, one slot, working warm graphs, default batch maximum 128, speculative decode and compact checkpoints. Use the same device, pack and seed in each arm.

```powershell
& (Join-Path $BuildDir 'serve-m5-stage.exe') $PackedModel 8298 `
    --expert-use $ExpertUse --use-fixed --spec --expert-cache-gb $CacheGB --soft-bits --mix-group --slots 1
```

For prompt-reuse qualification, set `M5_REPEAT_CACHE=1`, `M5_APPEND_CACHE=1` and `M5_PREFIX_ANCHOR=1` with `--spec`. Use a separate cold arm with these flags at `0`.

See [text stops](MISTRAL5-STOP-API.md) and [tool choice](MISTRAL5-TOOLS-API.md) for request examples and response semantics.

## Qualification

Before a guarded run, verify the binary and seed hashes and check the loopback port and available GPU memory. Preserve the existing GPU/service locks and physical watchdog when reproducing the measured profiles. The benchmark watchdog cuts off the 16 GiB qualification at 16,128 MiB and the full qualification at 31,300 MiB of total card use.

For every launch, confirm the listener on port 8298, the row2 plan and ready markers and the actual expert slot count. Auto additionally reports `expert-budget-plan`, `expert-budget-resident-probe`, `expert-budget-selected`, `expert-budget-resident`, graph warmup, long-reader decision and a successful ready check. The normal reserve is 1024 slots. At 986 selected slots the verified fallback used the token reader and returned the same output as an explicit token-reader control.

Compare prefill-logits and output-ID digests, completion count, finish reason and output channels against the fixed reference. Use the normal short requests, mixed reasoning, a long retrieval and a near-context-limit request. The central bs001 suite verified fixed/auto 2349, explicit 1827, floor-limited 1914, simulated physical 1943 and 986-slot fallback. The central fn002 suite matched all 40 signatures across the 16 GiB and full profiles against its older reference. These are prior staging comparison records. Qualify the exact selected RC3 binary and preset before drawing conclusions about the combined candidate.

The combined RC3 binary with SHA-256 `6b2433d666f2a07f1694a6cfa109c10769488998b28dcdc2701359d5c95abfd2` passed the internal 2,349-slot HTTP checks with SIMD, overlap, and trim enabled. That covered 14 tool-policy requests and 124 stop, W8, and prompt-reuse requests. Both SSE and JSON stopped on the second token in the W8 case with six extra verified rows. The warm follow-up reused the 248-token input prefix. Startup reported 184 trim ranges, 7,273,832,448 requested bytes, zero trim errors, and 29 overlapped layers. This qualification covers the fixed 16 GiB test profile.

## Optional SSE2 scale bounds

On an x64 build, set `M5_ROW2_SIMD_BOUNDS=1` to opt in to SSE2 for the 24-byte and 128-byte row2 scale bounds. Leaving it unset uses the scalar loader. The staged engine retains the existing pack validation and byte-for-byte reconstruction checks.

In the 6815-slot sl001 ABBA on the instrumented build, prefix prepare plus mapped host fill were 204 ms faster on average. The wall-to-listener difference was 722 ms, including 389 ms from the unchanged model-loading phase. Use the RC3 binary to measure the combined startup profile.

## Optional overlapped host loading

Set `M5_ROW2_OVERLAP_LOAD=1` to allocate a mapped expert layer on the startup thread while CPU workers fill the previous one. Leaving it unset uses serial allocation and fill. The loader keeps at most one prepared layer ahead, authenticates the shard views before dispatch, and publishes expert tables only after all layers have passed byte verification and joined. Its activation marker is `m5: row2-host-overlap layers=29`.

The profiled ol002 comparison at 6815 fixed places with SSE2 enabled shortened host allocation and fill from 9.79 s to 6.92 s, and process-to-listener from 14.92 s to 11.89 s. Every short and mixed response matched. The clean port contains the loader change without the profiler. Qualify its own binary and measure holdout startup before using it as a production profile. The `page-locked` timing in the overlap path covers allocation and fill together.

## Optional pack-page trimming

Set `M5_PACK_TRIM_UPLOADS=1` to trim pages for model components already uploaded from the pack, before row2 host expert loading. RC3 uses this path on Windows with 4,096-byte pages and a row2 build. The startup receipt is `m5: pack-trim ranges=... bytes=... errors=... ms=...`. For an enabled qualification, verify positive ranges and bytes and zero errors before the overlap or row2-ready marker. A `pack-trim skipped page_size=...` line identifies a page-size fallback. The counters describe requested pack ranges. Measure process memory and startup independently of these counters.

To qualify the combined path, set all three startup options before launching:

```powershell
$env:M5_ROW2_SIMD_BOUNDS = '1'
$env:M5_ROW2_OVERLAP_LOAD = '1'
$env:M5_PACK_TRIM_UPLOADS = '1'
```

Check for `row2-simd-bounds mode=sse2`, `row2-host-overlap layers=29`, 14,848 published and page-locked experts, and the selected resident slot count. RC3 also reports `m5: HTTP visible-text stop enabled` and `m5: HTTP tool-choice policy enabled`. Record the exact source SHA, executable SHA-256, seed and flags with the captured result.

## Return to RC2

Stop the RC3 process through the same staging supervisor or GPU lease. Use a fresh launcher environment with the chosen 16 GiB or full RC2 profile, the same pack and seed, and a known RC2 binary from `30034cdb60342d6802732bef768165b2e5fa90df`. The central RC2 binary had SHA-256 `8dbedbf4721e70de00f83d5fda2d156fae878000a732a9874c8b2d6a601c2c80`. Omit the pack-trim flag. SIMD and host overlap are available as RC2 opt-ins. After relaunch, verify the expected RC2 profile and text-stop marker on the configured listener before resuming requests.

RC2 supports the [text-stop API](MISTRAL5-STOP-API.md). Its ordinary chat endpoint ignores `tool_choice` and `parallel_tool_calls`, including `tool_choice: "none"`, while still accepting `tools` declarations. Applications that rely on RC3's tool-policy enforcement must handle that difference before switching binaries.
