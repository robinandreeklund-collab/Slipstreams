@echo off
rem Builds slipstream-chat-demo.exe: the interface with a stand-in behind it, in one file that needs nothing
rem installed. Run from anywhere; it works in its own directory.
setlocal
cd /d "%~dp0"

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

where python >nul 2>nul
if errorlevel 1 (
  echo No Python. embed.py turns the three files of the interface into demo-assets.h, which demo.cpp needs.
  exit /b 1
)
python embed.py || exit /b 1

cl /nologo /O2 /EHsc /std:c++17 /W3 demo.cpp /Fe:slipstream-chat-demo.exe /Fo:demo.obj /link /SUBSYSTEM:CONSOLE
if errorlevel 1 exit /b 1
del demo.obj >nul 2>nul
echo.
echo Built slipstream-chat-demo.exe
