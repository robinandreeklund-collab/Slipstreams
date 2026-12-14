@echo off
rem Builds the Windows beta and lays it out as a folder ready to zip.
rem
rem     release\make-release.bat [output folder]
rem
rem Produces: <out>\slipstream-2b-beta\{serve.exe, ui\, start.bat, README.txt}
rem
rem The binary carries cubins for sm_86, sm_89 and sm_120 and PTX for compute_120, with the CUDA runtime and the
rem C runtime linked in, so it needs no toolkit and no redistributable on the machine that runs it: WS2_32 and
rem KERNEL32 are its only imports. Check that with  dumpbin /dependents serve.exe  if you change these flags.
setlocal
cd /d "%~dp0\.."

where cl >nul 2>nul
if errorlevel 1 (
  for %%V in ("%ProgramFiles%\Microsoft Visual Studio\2022" "%ProgramFiles(x86)%\Microsoft Visual Studio\2022") do (
    for %%E in (BuildTools Community Professional Enterprise) do (
      if exist "%%~V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
        call "%%~V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
        goto :compiler
      )
    )
  )
  echo No MSVC found. Install the Visual Studio Build Tools, or open an x64 Native Tools prompt.
  exit /b 1
)
:compiler

set "OUT=%~1"
if "%OUT%"=="" set "OUT=%TEMP%\slipstream-release"
set "DIR=%OUT%\slipstream-2b-beta"

if exist "%DIR%" rmdir /s /q "%DIR%"
mkdir "%DIR%\ui" 2>nul

echo Building for sm_86, sm_89 and sm_120. This takes a few minutes.
nvcc -O3 -std=c++17 -cudart static -Xcompiler /MT ^
 -gencode arch=compute_86,code=sm_86 ^
 -gencode arch=compute_89,code=sm_89 ^
 -gencode arch=compute_120,code=sm_120 ^
 -gencode arch=compute_120,code=compute_120 ^
 -I engine -o "%DIR%\serve.exe" engine\serve.cu
if errorlevel 1 exit /b 1

copy /y ui\index.html "%DIR%\ui\" >nul
copy /y ui\app.css    "%DIR%\ui\" >nul
copy /y ui\app.js     "%DIR%\ui\" >nul
copy /y release\start.bat  "%DIR%\" >nul
copy /y release\README.txt "%DIR%\" >nul

echo.
echo Laid out in %DIR%
echo Zip that folder. Do not publish it until it has served a request on a machine other than the one that built it.
