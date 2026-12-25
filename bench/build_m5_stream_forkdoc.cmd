@echo off
setlocal
cd /d "%~dp0.."
set /p dims=<"%USERPROFILE%\.cache\inferensmotor\mistral5-nano-packed\m5-dims.txt"
if not defined dims exit /b 1
if not exist ".stream-lab" mkdir ".stream-lab"
pushd ".stream-lab"
nvcc -O3 -std=c++17 -arch=sm_120a -fmad=false -DM5_FLOAT_SUMS %dims% -I ..\engine -o m5_resident_forkdocbase.exe m5_resident_forkdocbase.cu || exit /b 1
nvcc -O3 -std=c++17 -arch=sm_120a -fmad=false -DM5_FLOAT_SUMS %dims% -I ..\engine -o m5_resident_forkdoccombo.exe m5_resident_forkdoccombo.cu
