# Starts the stock TensorFold 1.4.2 build with a model (default Qwen3.5-2B) on port 8090, runs the benchmark, and stops the server.
# Only processes started from the stock build directory are ever stopped; anything else on the GPU is left alone.
param(
    [int]$Parallel = 1,
    [string]$Streams = "1",
    [string]$Tag = "p1",
    [string[]]$Extra = @(),
    [int]$Repeats = 5,
    [string]$ModelDir = "",          # MLX model directory; default: the 2B model in the cache
    [string]$Name = "qwen2b",        # served model name, also used in the result label and file name
    [int]$StartWait = 60             # seconds to wait for the server to answer (large models load slowly)
)
$ErrorActionPreference = "Stop"
# TENSORFOLD_EXE: full path of the stock tensorfold-native.exe to benchmark against.
if (-not $env:TENSORFOLD_EXE) { throw "Set TENSORFOLD_EXE to the path of the stock tensorfold-native.exe" }
$exe = $env:TENSORFOLD_EXE
$c = "$env:USERPROFILE\.cache\inferensmotor"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ModelDir) { $ModelDir = "$c\Qwen3.5-2B-MLX-4bit" }
$file = if ($Name -eq "qwen2b") { "tf142-stock-$Tag" } else { "tf142-stock-$Name-$Tag" }

function Stop-BenchServer {
    $own = Get-Process tensorfold-native -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe }
    if ($own) { $own | Stop-Process -Force -Confirm:$false; $own | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue }
}

Stop-BenchServer
$env:TENSORFOLD_MEMORY_RESERVE_GIB = "1"
$env:CUDA_CACHE_PATH = "$c\nv"
$env:XDG_CACHE_HOME = "$c\xdg"
$env:PATH = "$env:CUDA_PATH\bin\x64;" + $env:PATH
$log = "$here\results\server-$Name-$Tag.log"
$srvArgs = @("serve", $ModelDir, "--name", $Name, "--host", "127.0.0.1", "--port", "8090",
    "--context", "8192", "--parallel", "$Parallel", "--max-tokens", "1024", "--no-thinking",
    "--temperature", "0", "--spill-gib", "0", "--no-update-check") + $Extra
$p = Start-Process -FilePath $exe -ArgumentList $srvArgs -RedirectStandardError $log -RedirectStandardOutput "$log.out" -PassThru -WindowStyle Hidden
try {
    $ok = $false
    foreach ($i in 1..$StartWait) {
        if ($p.HasExited) { break }
        try { Invoke-WebRequest "http://127.0.0.1:8090/v1/models" -TimeoutSec 2 -UseBasicParsing | Out-Null; $ok = $true; break }
        catch { Start-Sleep -Milliseconds 1000 }
    }
    if (-not $ok) { "SERVER DID NOT START:"; Get-Content $log -Tail 15; return }
    Get-Content $log | Select-String "CUDA sm_|serving" | ForEach-Object { $_.Line }
    python "$here\bench.py" --port 8090 --model $Name --streams $Streams --repeats $Repeats `
        --label "tensorfold-1.4.2-stock $Name mlx4 parallel=$Parallel $($Extra -join ' ')" `
        --out "$here\results\$file.json"
}
finally { Stop-BenchServer }
