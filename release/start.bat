@echo off
rem Starts Slipstream and opens its chat page. Put the packed weight directory beside this file as "weights",
rem or pass one: start.bat D:\somewhere\packed-2b
setlocal
cd /d "%~dp0"

set "W=%~1"
if "%W%"=="" set "W=weights"
if not exist "%W%\manifest.txt" (
  echo.
  echo No packed weights found at "%W%".
  echo.
  echo Download the 2B model into a folder called "weights" beside this file:
  echo.
  echo     hf download raess1/Slipstream-Qwen3.5-2B --local-dir weights
  echo.
  echo Or pass the folder you already have:  start.bat ^<folder^>
  echo.
  pause
  exit /b 1
)

rem The engine reads its own 3.5-bit format only when this is set; without it it falls back to the 4-bit
rem matrices and runs slower than it should.
set V2_Q=s3p5h

rem The engine's own default context is 1,024 tokens, which is not enough for this model: it reasons before it
rem answers, and a single question can spend more than a thousand tokens thinking. At 1,024 the reply limit is
rem reached while it is still thinking and no answer is produced at all. 4,096 holds a full exchange with room
rem to spare. Lower it if your card is short of memory; each 1,024 tokens costs roughly 0.2 GB across 8 slots.
set ENGINE_CTX=4096

rem Open the page a few seconds in. If the model is still loading the page says so and keeps trying.
start "" /b cmd /c "timeout /t 6 >nul & start "" http://127.0.0.1:8212/"

serve.exe "%W%" 8 8212
echo.
echo The engine has stopped.
pause
