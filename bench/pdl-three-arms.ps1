# The three arms of bench/results/pdl-on-v2.txt, floor first.
#
#   A  default       the macro present, the launch attribute never attached - what every build has shipped
#   B  ENGINE_PDL=1  the same binary, the attribute attached
#   C  -DNO_PDL      a build with the intrinsics removed
#
# Arm A runs against itself before anything is compared, and that spread is the floor: a difference between arms
# counts only if it clears it. "Inside the noise" is not a measurement unless the noise was one, and on this machine
# a neighbour taking the card has moved the same figure by better than two to one inside a minute.
#
# Run it on a quiet card. It builds nothing: pass the two binaries.
#   .\bench\pdl-three-arms.ps1 -ExeA engine\v2.exe -ExeC engine\v2_nopdl.exe -Dir $env:USERPROFILE\.cache\inferensmotor\packad-v0
param([string]$ExeA = "engine\v2.exe", [string]$ExeC = "engine\v2_nopdl.exe",
      [string]$Dir  = (Join-Path $env:USERPROFILE '.cache\inferensmotor\packad-v0'),
      [int]$Steps = 120, [int]$Streams = 1, [int]$Floor = 6, [int]$Rounds = 4, [string]$Q = "s3p5h")

$ids = '248045 846 198 7734 1206 4838 264 2716 6160 13 248046 198 248045 74455 198'
$env:PATH = "$env:CUDA_PATH\bin\x64;$env:PATH"; $env:V2_Q = $Q
foreach ($e in @($ExeA, $ExeC)) { if (!(Test-Path $e)) { "missing: $e"; exit 1 } }

function Take([string]$exe, [bool]$pdl) {
  if ($pdl) { $env:ENGINE_PDL = '1' } else { Remove-Item Env:ENGINE_PDL -ErrorAction SilentlyContinue }
  $o = & ".\$exe" $Dir $Steps $Streams $ids.Split(' ') 2>&1
  $t = ($o | Select-String 'us/step'); $k = ($o | Select-String '^TOKENS 0:')
  if ("$t" -match '= ([\d.]+) us/step') { [pscustomobject]@{ us = [double]$matches[1]; tok = "$k" } } else { $null }
}
# The verdict needs the arm's own spread, not only the floor. The 9B run that exposed this reported arm C as
# clearing a 1.4 % floor by -1.8 % at the minima while C's own samples spanned 8.9 % - six times the floor - so the
# floor measured on arm A did not describe C's rounds at all, and one lucky run became a win. Minima are the right
# statistic for a quiet card and the wrong one the moment an arm is noisier than the baseline. So: compare medians,
# and require the difference to clear the larger of the floor and the arm's own spread. A noisy arm now says so
# instead of winning.
function Verdict([string]$name, [double]$armMed, [double]$baseMed, [double]$armSpread, [double]$floorPct) {
  $d = 100.0 * ($armMed - $baseMed) / $baseMed
  $bar = [math]::Max($floorPct, $armSpread)
  $why = if ($armSpread -gt $floorPct) { "its own spread, {0:N1} %" -f $armSpread } else { "the floor, {0:N1} %" -f $floorPct }
  Write-Host ("{0,-14} {1,6:N1} % at the medians   {2}   (bar: {3})" -f `
    $name, $d, $(if ([math]::Abs($d) -lt $bar) { "not resolvable" } else { "CLEARS THE BAR" }), $why)
}

function Say([string]$name, $v) {
  $u = @($v | ForEach-Object { $_.us })
  $mn = ($u | Measure-Object -Minimum).Minimum; $mx = ($u | Measure-Object -Maximum).Maximum
  # Write-Host, not the pipeline: a function returns everything written to it, so printing the line here and
  # returning $mn would hand the caller an array, and 100.0 * ($array - $min) throws op_Subtraction. It did, and
  # the script still printed "clears the floor" beside the empty number - a wrong answer that looked like an answer.
  # The median, computed rather than indexed at Count/2. [int] in PowerShell rounds half to even, so [int](3/2) is
  # 2 and a three-sample "median" was the sorted array's last element - the maximum. The interface session caught it
  # from the output alone: median and max equal to the tenth of a microsecond, four runs running, which timing data
  # does not do. They suspected a duplicated sample; it was an index. Both would have inflated the floor, and an
  # inflated floor calls every arm "not resolvable", which is the safe direction and therefore the unexamined one.
  $s = @($u | Sort-Object); $n = $s.Count
  $med = if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2.0 }
  Write-Host ("{0,-22} min {1,9:N1}  median {2,9:N1}  max {3,9:N1}   spread {4,5:N1} %" -f `
    $name, $mn, $med, $mx, (100.0 * ($mx - $mn) / $mn))
  # The samples themselves, because three statistics of a distribution are not the distribution, and the floor is
  # now what every arm is judged against: a reader should see whether it came from a plateau or from one outlier.
  Write-Host ("  samples: " + (($u | ForEach-Object { "{0:N1}" -f $_ }) -join "  "))
  [pscustomobject]@{ min = $mn; median = $med; spread = (100.0 * ($mx - $mn) / $mn) }
}

"THE FLOOR: arm A against itself, $Floor times, nothing changed between runs"
$f = @(); foreach ($i in 1..$Floor) { $r = Take $ExeA $false; if ($r) { $f += $r } }
$floorStat = Say "A (floor run)" $f
$floorPct = $floorStat.spread
"-> the floor is {0:N1} %: a difference smaller than this is not resolvable on this card today" -f $floorPct
""
"THE ARMS, interleaved so drift hits all three alike"
$a = @(); $b = @(); $c = @()
foreach ($i in 1..$Rounds) {
  $r = Take $ExeA $false; if ($r) { $a += $r }
  $r = Take $ExeA $true;  if ($r) { $b += $r }
  $r = Take $ExeC $false; if ($r) { $c += $r }
}
$sa = Say "A  default" $a
$sb = Say "B  ENGINE_PDL=1" $b
$sc = Say "C  -DNO_PDL" $c
""
Verdict "B against A" $sb.median $sa.median $sb.spread $floorPct
Verdict "C against A" $sc.median $sa.median $sc.spread $floorPct
""
$tok = @($a + $b + $c | ForEach-Object { $_.tok } | Sort-Object -Unique)
"tokens: {0} distinct line(s) across all three arms{1}" -f $tok.Count, $(if ($tok.Count -eq 1) { " - identical, as they must be" } else { " - DIFFERENT, which is a bug, not a result" })
Remove-Item Env:ENGINE_PDL, Env:V2_Q -ErrorAction SilentlyContinue
