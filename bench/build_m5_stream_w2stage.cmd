@echo off
setlocal
cd /d "%~dp0..\.stream-lab"
nvcc -shared -O3 -std=c++17 -arch=sm_120a -o w2stage.dll ..\bench\m5_stream_w2stage.cu
