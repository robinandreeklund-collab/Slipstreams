# Builds vk\vk-probe.exe (the measuring program) and vk\q4vk.exe (the engine). Needs the MSVC 2022 build tools, glslang and the Vulkan headers (both from Khronos on GitHub):
#   .\vk\build.ps1 [-Glslang <glslang.exe>] [-Headers <folder that holds vulkan\vulkan_core.h>]
# The program itself needs nothing but the graphics driver.
param([string]$Glslang = $env:GLSLANG, [string]$Headers = $env:VULKAN_HEADERS)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot; $out = Join-Path $here 'build'; New-Item -ItemType Directory -Force $out | Out-Null
$all = @('#pragma once', '#include <cstdint>')
foreach ($f in Get-ChildItem (Join-Path $here 'shaders') -Filter *.comp) {
    $h = Join-Path $out "$($f.BaseName).h"
    & $Glslang -V --target-env vulkan1.3 --quiet --vn "spv_$($f.BaseName)" -o $h $f.FullName
    if ($LASTEXITCODE) { throw "$($f.Name) does not compile" }
    $all += "#include `"$($f.BaseName).h`""
}
Set-Content (Join-Path $out 'kernels.h') $all
$vc = Get-ChildItem 'C:\Program Files*\Microsoft Visual Studio\2022\*\VC\Auxiliary\Build\vcvars64.bat' | Select-Object -First 1
$opt = "/nologo /O2 /std:c++17 /EHsc /MT /W3 /D_CRT_SECURE_NO_WARNINGS /I`"$Headers`" /I`"$out`" /Fobuild\"
$cl = "cl $opt /Fevk-probe.exe probe.cpp && cl $opt /Feq4vk.exe q4vk.cpp"
Push-Location $here                                          # relative names: the program must not carry the folder it was built in
try { cmd /c "`"$($vc.FullName)`" >nul && $cl" } finally { Pop-Location }
if ($LASTEXITCODE) { throw 'the build failed' }
