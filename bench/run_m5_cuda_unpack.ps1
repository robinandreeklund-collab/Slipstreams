$ErrorActionPreference='Stop'
$bash='C:/Program Files/Git/bin/bash.exe'
$lock='../slipstream-handoff/engine/tools/gpu-lock.sh'
$id="stream-unpack-$PID"
if(Test-Path bench/m5_stream_cuda_unpack.json){throw 'duplicate'}
if((Test-Path ../slipstream-handoff/engine/tools/gpu.lock) -or (Test-Path .stream-lab/pause.flag)){throw 'reserved'}
if(Get-Process nvcc,cl,serve-q4,serve-m5,serve -ErrorAction SilentlyContinue){throw 'busy'}
& $bash $lock take $id 'M5 CUDA unpack correctness, <1min'
if($LASTEXITCODE){throw 'GPU lock'}
try {
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='2'
    $env:CUDA_VISIBLE_DEVICES='0'
    & "$HOME/.cache/inferensmotor/venv-train/Scripts/python.exe" -B -u bench/check_m5_cuda_unpack.py $id
    if($LASTEXITCODE){throw "GPU verification stopped $LASTEXITCODE"}
} finally {
    & $bash $lock free $id
}
