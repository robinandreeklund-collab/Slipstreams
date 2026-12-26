@echo off
setlocal
cd /d "%~dp0.."
if not exist ".stream-lab" mkdir ".stream-lab"
pushd ".stream-lab"
nvcc -O3 -std=c++17 -arch=sm_120a --shared -o m5_stream_rowfetch.dll ..\bench\m5_stream_rowfetch.cu
