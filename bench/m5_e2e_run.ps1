[CmdletBinding()]
param(
    [ValidateSet('vram','tailvisible','tailfixed','tailadaptive','tailwidth','taildecode','tailedge','tailvalidate','tailswitch','tailswitchauto','tailchat75','tail512','tailmedium','tailstage','tailpause','tailpauserev','tailcost','tailcostrev','tailfork','taillayers','tailreplay','tailbonuscheck','tailbonus','tailbonusrev','shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto','anchorchat','anchorchatrev','anchordeep','anchordeeprev','wideturn','wideturnrev','widelimit','widelimitrev','editchat','editchatrev','branchchat','branchchatrev','bonusmix','bonusmixrev','bonusfixed','bonusfixedrev','combined','combinedcache','longcache','softbits','prefix','holdout','revisit','width','capacity','overhead','browser')][string]$Mode='capacity',
    [string]$Binary='bench/results/codex-e2e1/serve.exe',
    [string]$Reference='bench/results/codex-e2e1',
    [ValidateSet('standard','matchedOne','matchedOneReverse','matchedOne384','matchedOne384Reverse','matchedPause384','matchedPause384Reverse','matchedSlot384Fixed','matchedSlot384FixedReverse','matchedSlot384','matchedSlot384Reverse','matchedSlot384Release','matchedSlot384ReleaseReverse','matchedSlot384History','matchedSlot384HistoryReverse','half','halfReverse','matched','matchedReverse','matchedLoan','matchedLoanReverse','matchedLoan384','matchedLoan384Reverse','matchedLoan384Fixed','matchedLoan384FixedReverse','extraLoan','matchedExtraLoan','matchedChat','matchedSlotChat','matchedVisible','matchedFork','matchedForkSlot','matchedForkDepth','matchedForkGate','matchedForkFp8','matchedForkHistory','matchedDepth13','matchedDepth12','matchedGate','matchedFp8Three','matchedHistoryChat','matchedBlocks','matchedBlocksFixed')][string]$VramVariant='standard'
)
$ErrorActionPreference='Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if ((Get-Location).Path -ne (Join-Path $HOME 'Documents/slipstream-codex')) {throw 'Use the isolated development worktree'}
    $bash='C:/Program Files/Git/bin/bash.exe'
    $lock='../slipstream-handoff/engine/tools/gpu-lock.sh'
    $live='bench/results/codex-policy/live.log'
    function Write-SlipstreamProgress([string]$line) {
        for ($i=0; $i -lt 12; ++$i) {
            try { Add-Content -LiteralPath $live -Value $line -ErrorAction Stop; return }
            catch [System.IO.IOException] { Start-Sleep -Milliseconds 100 }
        }
        Add-Content -LiteralPath "$dir/progress-fallback.log" -Value $line
    }
    $id="codex-e2e-$Mode-$(Get-Date -Format yyyyMMdd-HHmmss)"
    $dir="bench/results/$id"
    if ($Mode -in @('vram','tailvisible','tailfixed','tailadaptive','tailwidth','taildecode','tailedge','tailvalidate','tailswitch','tailswitchauto','tailchat75','tail512','tailmedium','tailstage','tailpause','tailpauserev','tailcost','tailcostrev','tailfork','taillayers','tailreplay','tailbonuscheck','tailbonus','tailbonusrev','shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto','anchorchat','anchorchatrev','anchordeep','anchordeeprev','wideturn','wideturnrev','widelimit','widelimitrev','editchat','editchatrev','branchchat','branchchatrev','bonusmix','bonusmixrev','bonusfixed','bonusfixedrev') -and !$PSBoundParameters.ContainsKey('Binary')) {throw 'Pass -Binary with the current Mistral server build'}
    if (!(Test-Path -LiteralPath $Binary -PathType Leaf)) {throw 'Missing profiling build'}
    if ($Mode -in @('bonusmix','bonusmixrev','bonusfixed','bonusfixedrev') -and !(Test-Path -LiteralPath $Reference -PathType Leaf)) {throw 'Use -Reference with the standard server executable'}
    if ($Mode -eq 'tailadaptive' -and !(Test-Path "$Reference/verified.json")) {throw 'Use -Reference with a verified tailfixed directory'}
    if ($Mode -eq 'prefix' -and (!(Test-Path "$Reference/21base-a.jsonl") -or !(Test-Path "$Reference/21base-a.stderr"))) {throw 'Prefix test needs -Reference pointing to the holdout results'}
    if ($Mode -eq 'browser' -and !(Test-Path "$Reference/21a.jsonl")) {throw 'Missing reference'}
    if (Test-Path 'bench/results/codex-chat/interactive.flag') {throw 'Reserved for chat'}
    if (Get-Process nvcc,cl -ErrorAction SilentlyContinue) {throw 'Build in progress'}
    $vram=[int](nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $vram -le 0 -or $vram -ge 2700) {
        $failure = "$(Get-Date -Format T) VRAM preflight blocked $id (used $vram MiB, required below 2700 MiB)"
        Write-SlipstreamProgress $failure
        throw $failure
    }
    & $bash $lock take $id "M5 E2E $Mode, one local server"
    if ($LASTEXITCODE) {throw 'GPU lock unavailable'}
    try {
        New-Item -ItemType Directory -Path $dir | Out-Null
        Write-SlipstreamProgress "$(Get-Date -Format T) Starting $id"
        # Windows PowerShell can terminate a redirected native stderr pipeline on
        # its first line under Stop. Send Python tracebacks through stdout instead.
        $launch = "import sys,runpy; sys.stdout.reconfigure(encoding='$([Console]::OutputEncoding.WebName)',errors='replace'); sys.stderr=sys.stdout; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        python -I -u -c $launch bench/m5_e2e_run.py $Mode $dir $Binary $Reference $id $VramVariant 2>&1 |
            Tee-Object "$dir.log" | ForEach-Object {Write-SlipstreamProgress "$_"; Write-Output $_}
        if ($LASTEXITCODE) {
            $failure = "$(Get-Date -Format T) FAILED $id (exit $LASTEXITCODE), see $dir.log"
            Write-SlipstreamProgress $failure
            throw $failure
        }
        Add-Content "bench/results/queue-day-$(Get-Date -Format yyyy-MM-dd).txt" "$id passed, see $dir.log"
    } finally {
        & $bash $lock free $id
        Write-SlipstreamProgress "$(Get-Date -Format T) Released $id"
    }
} finally { Pop-Location }
