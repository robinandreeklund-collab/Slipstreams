@echo off
setlocal
cd /d "%~dp0.."
set /p dims=<"%USERPROFILE%\.cache\inferensmotor\mistral5-nano-packed\m5-dims.txt"
if not defined dims exit /b 1
if not exist ".stream-lab" mkdir ".stream-lab"
py -3.13 -B bench\m5_stream_widescratch.py --single || exit /b 1
pushd ".stream-lab"
nvcc -O3 -std=c++17 -arch=sm_120a -fmad=false -DM5_FLOAT_SUMS %dims% -I ..\engine -o m5_singleprefix.exe m5_singleprefix.cu
