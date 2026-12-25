@echo off
setlocal
cd /d "%~dp0..\.stream-lab"
nvcc -shared -O3 -fmad=false -std=c++17 -arch=sm_120a -o w2project.dll ..\bench\m5_stream_w2project.cu
