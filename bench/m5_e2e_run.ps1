[CmdletBinding()]
param(
    [ValidateSet('combined','combinedcache','longcache','softbits','prefix','holdout','revisit','width','capacity','overhead','browser')][string]$Mode='capacity',
    [string]$Binary='bench/results/codex-e2e1/serve.exe',
    [string]$Reference='bench/results/codex-e2e1'
)
$ErrorActionPreference='Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ((Get-Location).Path -ne (Join-Path $HOME 'Documents/slipstream-codex')) {throw 'Use the isolated development worktree'}
    $bash='C:/Program Files/Git/bin/bash.exe'
    $lock='../slipstream-handoff/engine/tools/gpu-lock.sh'
    $live='bench/results/codex-policy/live.log'
    $id="codex-e2e-$Mode-$(Get-Date -Format yyyyMMdd-HHmmss)"
    $dir="bench/results/$id"
    if (!(Test-Path -LiteralPath $Binary -PathType Leaf)) {throw 'Missing profiling build'}
    if ($Mode -eq 'prefix' -and (!(Test-Path "$Reference/21base-a.jsonl") -or !(Test-Path "$Reference/21base-a.stderr"))) {throw 'Prefix test needs -Reference pointing to the holdout results'}
    if ($Mode -eq 'browser' -and !(Test-Path "$Reference/21a.jsonl")) {throw 'Missing reference'}
    if (Test-Path 'bench/results/codex-chat/interactive.flag') {throw 'Reserved for chat'}
    if (Get-Process nvcc,cl -ErrorAction SilentlyContinue) {throw 'Build in progress'}
    $vram=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $vram -le 0 -or $vram -ge 2500) {throw 'VRAM preflight'}
    & $bash $lock take $id "M5 E2E $Mode, one local server"
    if ($LASTEXITCODE) {throw 'GPU lock unavailable'}
    try {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Add-Content $live "$(Get-Date -Format T) Starting $id"
        python -I -u bench/m5_e2e_run.py $Mode $dir $Binary $Reference $id 2>&1 |
            Tee-Object "$dir.log" | ForEach-Object {Add-Content $live "$_"; Write-Output $_}
        if ($LASTEXITCODE) {throw "Test failed: $id"}
        Add-Content "bench/results/queue-day-$(Get-Date -Format yyyy-MM-dd).txt" "$id passed, see $dir.log"
    } finally {
        & $bash $lock free $id
        Add-Content $live "$(Get-Date -Format T) Released $id"
    }
} finally { Pop-Location }
