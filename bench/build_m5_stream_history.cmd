@echo off
setlocal
cd /d "%~dp0.."
if not exist ".stream-lab" mkdir ".stream-lab"
pushd ".stream-lab"
nvcc -std=c++17 -arch=sm_120 --shared --cudart static -O3 -DM5_HISTORY -DM5_REUSE -DM5_DELAYED -DM5_TRACE_MTP ..\tools\m5_stream_batch.cu -o m5_stream_history.dll
