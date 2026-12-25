@echo off
setlocal
cd /d "%~dp0.."
if not exist ".stream-lab" mkdir ".stream-lab"
py -3.13 -B bench\build_m5_stream_wideplace.py || exit /b 1
pushd ".stream-lab"
set "opts=-std=c++17 -arch=sm_120 --shared --cudart static -O3 -Xptxas=-v"
for %%M in (place traffic fastplace fasttraffic abtraffic wideplace widetraffic mtptraffic) do (
    nvcc %opts% m5_stream_%%M.cu -o m5_stream_%%M.dll || exit /b 1
)
for %%M in (cache batch) do (
    nvcc %opts% ..\tools\m5_stream_%%M.cu -o m5_stream_%%M.dll || exit /b 1
)
nvcc %opts% -DM5_ORDERED_SEED ..\tools\m5_stream_batch.cu -o m5_stream_seed.dll || exit /b 1
nvcc %opts% -DM5_DELAYED ..\tools\m5_stream_batch.cu -o m5_stream_delayed.dll || exit /b 1
nvcc %opts% -DM5_DELAYED -DM5_TRACE_MTP ..\tools\m5_stream_batch.cu -o m5_stream_mtp.dll || exit /b 1
popd
