@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=2"
if not exist "%~dp0python\python.exe" (
  echo Extract the entire ZIP to a short path first.
  pause
  exit /b 1
)
set "ask="
if "%~1"=="" set "ask=--interactive"
if "%~2"=="" if exist "%~1" set "ask=--interactive"
"%~dp0python\python.exe" -I -B -u -X utf8 "%~dp0start.py" --gpu %ask% %*
set "rc=%errorlevel%"
if defined ask pause
exit /b %rc%
