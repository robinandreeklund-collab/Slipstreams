@echo off
setlocal
cd /d "%~dp0.."
if not exist ".stream-lab" mkdir ".stream-lab"
pushd ".stream-lab"
nvcc -O3 -std=c++17 -arch=sm_120a --shared -DROWFETCH_EARLY -DROWFETCH_LIST -o m5_stream_rowlist.dll ..\bench\m5_stream_rowfetch.cu
