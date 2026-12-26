# The two measurements that need a quiet card: the two-stage output layer against the exact head, and the thread
# count of the norm stage. Run when the night's packing is done ("night run ENDED" in gpu-log.md).
# On another card, give -Dir the packed 2B directory (the published weights unpack as packed-2b); the coarse head
# needs chead-4.bin and chead-2.bin, which are part of that download.
#   pwsh bench\head-and-norm.ps1 [-Dir packed-2b] [-Exe engine\v2c.exe] [-Serve engine\serve.exe] [-Runs 4]
param([string]$Dir = "$env:USERPROFILE\.cache\inferensmotor\packad-v0", [string]$Exe = "engine\v2c.exe",
      [string]$Serve = "engine\serve.exe", [int]$Runs = 4, [int]$Steps = 200)
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:PATH"
$env:V2_Q = "s3p5h"
$ids = @(248045,846,198,7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198)
function Step([hashtable]$envs) {
    foreach ($k in $envs.Keys) { if ($null -eq $envs[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } else { Set-Item "Env:$k" $envs[$k] } }
    $best = [double]::MaxValue
    foreach ($r in 1..$Runs) {
        $o = @(& $Exe $Dir $Steps 1 @ids 2>&1 | Select-String 'us/step')
        if ($o.Count) { $v = [double](($o[0].ToString() -replace '.*= ', '' -replace ' us/step.*', '') -replace ',', '.'); if ($v -lt $best) { $best = $v } }
    }
    return $best
}
"-- the output layer, one stream (minimum of $Runs runs of $Steps steps)"
"  exact head           {0,7:N0} us/step" -f (Step @{V2_CHEAD = "0"})
"  two bits a weight    {0,7:N0} us/step" -f (Step @{V2_CHEAD = "4"})
"  one bit a weight     {0,7:N0} us/step" -f (Step @{V2_CHEAD = "2"})
"-- the norm stage, with the exact head"
$bestTh = 512; $bestV = [double]::MaxValue
foreach ($th in 512, 256, 128) { $v = Step @{V2_CHEAD = "0"; V2_NORM_TH = "$th"}
    "  {0,3} threads          {1,7:N0} us/step" -f $th, $v
    if ($v -lt $bestV) { $bestV = $v; $bestTh = $th } }
Remove-Item Env:V2_NORM_TH -ErrorAction SilentlyContinue
"-- and both together"
"  two bits + $bestTh threads {0,7:N0} us/step" -f (Step @{V2_CHEAD = "4"; V2_NORM_TH = "$bestTh"})
Remove-Item Env:V2_CHEAD, Env:V2_NORM_TH -ErrorAction SilentlyContinue
"-- over HTTP, one request (the server has to be built from the same source)"
"  run: pwsh bench\serve-bench.ps1 -Exe $Serve -Dir $Dir -Q s3p5h -Slots 8 -Levels 1 -Tag head2 -MaxTokens 256 -Runs 3"
