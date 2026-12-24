#requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutDir,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutDir)
$vision = Join-Path $output 'vision_native.obj'
$server = Join-Path $output 'serve_m5.obj'
$exe = Join-Path $output 'serve-m5-stage.exe'

$dims = @(
    '-DM5_DIM=3072', '-DM5_V=262144', '-DM5_SUBLAYERS=72', '-DM5_BLOCKS=40',
    '-DM5_GDP=32', '-DM5_SPARSE=8', '-DM5_DENSE=4', '-DM5_MOE=28', '-DM5_STREAMS=3',
    '-DM5_GH=24', '-DM5_GK=128', '-DM5_GV=64', '-DM5_GHH=3', '-DM5_CONV=4',
    '-DM5_QH=16', '-DM5_HD=256', '-DM5_IH=4', '-DM5_ID=128', '-DM5_TOPK=2048',
    '-DM5_FF=12288', '-DM5_E=512', '-DM5_EK=10', '-DM5_EH=4096', '-DM5_EL=768',
    '-DM5_SH=4096', '-DM5_MTP=1', '-DM5_EPS=1e-05', '-DM5_IEPS=1e-06',
    '-DM5_ESCALE=3.16', '-DM5_CLAMP=16.0', '-DM5_FORGET=0.1'
)
$steps = @(
    [pscustomobject]@{
        Name = 'Compile native vision'
        Args = @('-std=c++17', '-arch=sm_120', '-O3', '-c', 'engine/vision_native.cu', '-o', $vision)
    }
    [pscustomobject]@{
        Name = 'Compile Mistral server'
        Args = @('-O3', '-std=c++17', '-gencode', 'arch=compute_120a,code=sm_120a', '-fmad=false',
            '-DM5_ROW2_RESIDENT', '-DM5_LIFT_WEIGHTS', '-DM5_REUSE_EXPERIMENT', '-DM5_FLOAT_SUMS') +
            $dims + @('-I', 'engine', '-DSLIPSTREAM_VISION', '-DSLIPSTREAM_NATIVE_VISION',
            '-c', '-o', $server, 'engine/serve_m5.cu')
    }
    [pscustomobject]@{
        Name = 'Link Mistral server'
        Args = @($server, $vision, '-lcublas', '-lole32', '-lwindowscodecs', '-lws2_32', '-o', $exe)
    }
)

if ($PlanOnly) {
    [pscustomobject]@{ SourceRoot = $root; Compiler = 'nvcc.exe'; Steps = $steps; Executable = $exe } |
        ConvertTo-Json -Depth 5
    return
}

$compiler = (Get-Command nvcc.exe -CommandType Application).Source
$null = Get-Command cl.exe -CommandType Application
if ($env:NVCC_PREPEND_FLAGS -or $env:NVCC_APPEND_FLAGS -or $env:CL -or $env:_CL_) {
    throw 'Clear compiler flag environment overrides before reproducing the staging build.'
}
$null = New-Item -ItemType Directory -Force -Path $output
Push-Location -LiteralPath $root
try {
    foreach ($step in $steps) {
        Write-Host $step.Name
        $arguments = $step.Args
        & $compiler @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "$($step.Name) failed with exit code $LASTEXITCODE."
        }
    }
} finally {
    Pop-Location
}
Get-FileHash -LiteralPath $exe -Algorithm SHA256
