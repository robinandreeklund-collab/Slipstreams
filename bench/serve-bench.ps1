# Start the Slipstream server on a packed model, measure it with bench\loadgen.exe, stop it again.
#   pwsh bench\serve-bench.ps1 -Exe engine\serve.exe -Dir <packed dir> -Q <own-format tag or ""> -Slots 64 -Levels 1,8,32,64 -Tag <name>
# Results: bench\results\serve\<Tag>_c<N>.json and one summary line per level on stdout.
param([string]$Exe = "engine\serve.exe", [string]$Dir, [string]$Q = "", [int]$Slots = 64, [string]$Levels = "1,8,32,64",
      [string]$Tag = "slipstream", [int]$Port = 8212, [int]$MaxTokens = 256, [int]$Runs = 3, [string]$Ctx = "1024")
$ErrorActionPreference = "Stop"
if ($Port -eq 1234) { throw "port 1234 is reserved on this machine" }
$env:PATH = "$env:CUDA_PATH\bin\x64;" + $env:PATH
$out = "bench\results\serve"; New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $env:TEMP "serve-$Tag.log"
# The context is pinned, not inherited: the server's own default is 4,096 so that a chat can answer, and every
# published figure in README.md was taken at 1,024. A benchmark that reads a default measures whatever the default
# happened to be on the day, which is how a figure and the thing it describes come apart.
$env:V2_Q = if ($Q) { $Q } else { $null }; $env:ENGINE_CTX = if ($Ctx) { $Ctx } else { $null }
$p = Start-Process $Exe -ArgumentList "`"$Dir`"", $Slots, $Port -RedirectStandardError $log -RedirectStandardOutput "$log.out" -WindowStyle Hidden -PassThru
$env:V2_Q = $null; $env:ENGINE_CTX = $null
try {
    $n = 0
    while (-not (Select-String -Path $log -Pattern 'listening' -Quiet -ErrorAction SilentlyContinue)) {
        if ($p.HasExited -or $n++ -gt 300) { Get-Content $log -Tail 5; throw "the server did not start" }
        Start-Sleep 1
    }
    & bench\loadgen.exe 127.0.0.1 $Port slipstream $Levels $MaxTokens $Runs $out $Tag
    # What the engine itself saw: the best busy period per batch size.
    Get-Content $log | Select-String 'busy' | ForEach-Object { if ($_.Line -match '(\d+) tokens, (\d+) tok/s, (\d+) us/step') { [pscustomobject]@{ tokens = [int]$Matches[1]; tps = [int]$Matches[2]; us = [int]$Matches[3] } } } |
        Group-Object tokens | ForEach-Object { "  engine side, batches of {0,6} tokens: best {1,6} tok/s, {2,5} us/step" -f $_.Name, ($_.Group | Measure-Object tps -Maximum).Maximum, ($_.Group | Measure-Object us -Minimum).Minimum }
} finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
