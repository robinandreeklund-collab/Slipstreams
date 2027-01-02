# Everything that needs a quiet machine, in one go, with the machine checked before and after.
#
# Written because a launch-cost measurement taken while the host packed a 35B model and uploaded 8 GB did not
# reproduce, and was published before that was noticed. A graph launch has a host side, so a busy processor shows up
# as a slower card. This script refuses to measure a busy machine rather than producing a number that looks fine.
#
#   pwsh bench\quiet-machine.ps1                  the lot
#   pwsh bench\quiet-machine.ps1 -Only launches   just one part
param(
    [string]$Dir = "$env:USERPROFILE\.cache\inferensmotor\packad-v0",
    [string]$Q = "s3p5h",
    [string]$Only = "all",
    [int]$Rounds = 5,
    [double]$MaxCpu = 12.0                                    # per cent of the processors, above which nothing is measured
)
$ErrorActionPreference = "Stop"
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:PATH"
$env:V2_Q = $Q

function Get-MachineLoad {
    $cpu = (Get-Counter '\Processor(_Total)\% Processor Time' -ErrorAction SilentlyContinue).CounterSamples.CookedValue
    $gpu = (nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) -as [int]
    $busy = Get-Process | Where-Object { $_.WorkingSet64 -gt 4GB } | Select-Object -ExpandProperty ProcessName -Unique
    [pscustomobject]@{ Cpu = [double]$cpu; Gpu = $gpu; Big = ($busy -join ", ") }
}

function Assert-Quiet([string]$what) {
    $l = Get-MachineLoad
    "  machine: processors {0:N0} %, card {1} %{2}" -f $l.Cpu, $l.Gpu, $(if ($l.Big) { ", large processes: " + $l.Big } else { "" })
    if ($l.Cpu -gt $MaxCpu -or $l.Gpu -gt 5) {
        "  REFUSING to measure $what on a busy machine - a number from here is not about the card."
        return $false
    }
    return $true
}

"=== before ==="
if (-not (Assert-Quiet "anything")) { exit 1 }

if ($Only -in @("all", "launches")) {
    "`n=== what a graph node costs ==="
    & ".\bench\graph-node-cost.exe" 297
    "`n=== what a barrier costs ==="
    & ".\bench\barrier-cost.exe" 297
}

if ($Only -in @("all", "step")) {
    "`n=== the engine, one stream ==="
    $ids = @(248045, 846, 198, 7734, 1206, 4838, 264, 2716, 6160, 13, 248046, 198, 248045, 74455, 198)
    $best = [double]::MaxValue
    foreach ($r in 1..$Rounds) {
        $o = @(& ".\engine\v2c.exe" $Dir 200 1 @ids 2>&1 | Select-String 'us/step')
        if ($o.Count) {
            $v = [double](($o[0].ToString() -replace '.*= ', '' -replace ' us/step.*', '') -replace ',', '.')
            if ($v -lt $best) { $best = $v }
        }
    }
    "  best of {0}: {1:N0} us a step = {2:N0} tok/s without drafts" -f $Rounds, $best, (1e6 / $best)
    "  the launches are {0:N0} us of that at 0.55 us a node, {1:N1} %" -f (297 * 0.55), (100 * 297 * 0.55 / $best)
}

if ($Only -in @("all", "http")) {
    "`n=== one request over HTTP, which is the measurement that counts ==="
    pwsh bench\serve-bench.ps1 -Exe engine\serve.exe -Dir $Dir -Q $Q -Slots 8 -Levels 1 -Tag quiet -MaxTokens 256 -Runs $Rounds 2>&1 |
        Select-Object -Last 3
}

"`n=== after, so a run that went bad while measuring is visible ==="
Assert-Quiet "anything" | Out-Null
