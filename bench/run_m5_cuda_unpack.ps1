param([ValidateSet('unpack','experts','moments','sweep','mixed','gemv','direct','panel','answers','ablate','gain','gainpanel','extend','groupgain','groupgainpanel','tritgain','tritgainpanel','groupanswers','layeranswers','jointgain','jointgainpanel','calwide','widegain','widegainpanel','fastresident','layerpack','layerpanel','rotate','layerprotect','protectedpanel','momentpack','momentpanel','offload')][string]$Mode='unpack',[string[]]$Cases=@())
$ErrorActionPreference='Stop'
$bash='C:/Program Files/Git/bin/bash.exe'
$lock='../slipstream-handoff/engine/tools/gpu-lock.sh'
$id="stream-$Mode-$PID"
if(Test-Path "bench/m5_stream_cuda_$Mode.json"){throw 'duplicate'}
if((Test-Path ../slipstream-handoff/engine/tools/gpu.lock) -or (Test-Path .stream-lab/pause.flag)){throw 'reserved'}
if(Get-Process nvcc,cl,serve-q4,serve-m5,serve -ErrorAction SilentlyContinue){throw 'busy'}
$minutes=[Math]::Max(1,$Cases.Count)
if($Mode -in 'answers','groupanswers','layeranswers'){$minutes*=10}
if($Mode -eq 'ablate'){$minutes=6}
if($Mode -in 'gain','groupgain','tritgain','jointgain','widegain'){$minutes=3}
if($Mode -in 'gainpanel','groupgainpanel','tritgainpanel','jointgainpanel','widegainpanel'){$minutes=39}
if($Mode -in 'rotate','offload'){$minutes=3}
if($Mode -eq 'layerprotect'){$minutes=3}
if($Mode -in 'layerpanel','protectedpanel','momentpanel'){$minutes=39}
if($Mode -in 'layerpack','momentpack'){$minutes=5}
if($Mode -eq 'calwide'){$minutes=6}
if($Mode -eq 'extend'){$minutes=30}
& $bash $lock take $id "M5 CUDA $Mode correctness, up to $minutes min estimated"
if($LASTEXITCODE){throw 'GPU lock'}
try {
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='2'
    $env:CUDA_VISIBLE_DEVICES='0'
    $scriptName=$Mode
    $extra=@()
    if($Mode -eq 'momentpanel'){$scriptName='layerpanel';$extra=@('moment')}
    if($Mode -eq 'momentpack'){$scriptName='layerpack';$extra=@('moment')}
    if($Mode -eq 'protectedpanel'){$scriptName='layerpanel';$extra=@('protected')}
    if($Mode -eq 'fastresident'){$scriptName='resident'}
    if($Mode -eq 'widegainpanel'){$scriptName='gainpanel';$extra=@('wide')}
    if($Mode -eq 'widegain'){$scriptName='gain';$extra=@('wide')}
    if($Mode -eq 'jointgainpanel'){$scriptName='gainpanel';$extra=@('joint')}
    if($Mode -eq 'jointgain'){$scriptName='gain';$extra=@('joint')}
    if($Mode -eq 'tritgainpanel'){$scriptName='gainpanel';$extra=@('ternary')}
    if($Mode -eq 'tritgain'){$scriptName='gain';$extra=@('ternary')}
    if($Mode -eq 'groupgainpanel'){$scriptName='gainpanel';$extra=@('groups')}
    if($Mode -eq 'groupgain'){$scriptName='gain';$extra=@('groups')}
    if($Mode -in 'panel','answers','groupanswers','layeranswers'){
        if(!$Cases.Count -or ($Cases | Where-Object {$_ -notmatch '^[a-z_]+$'})){throw 'invalid panel'}
        $extra=$Cases
    }
    if($Mode -eq 'sweep'){$scriptName='moments';$extra=@('--mode','sweep')}
    & "$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe" -B -u "bench/check_m5_cuda_$scriptName.py" $id @extra
    if($LASTEXITCODE){throw "GPU verification stopped $LASTEXITCODE"}
} finally {
    & $bash $lock free $id
}
