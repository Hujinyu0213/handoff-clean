@echo off
setlocal

cd /d "%~dp0"

set MODE=%1
if "%MODE%"=="" set MODE=train
set EXTRA=
if not "%~2"=="" set EXTRA=%2 %3 %4 %5 %6 %7 %8 %9

if /I "%MODE%"=="eval" (
  powershell -ExecutionPolicy Bypass -File ".\run_joint_unified_flip_v1.ps1" -Mode eval %EXTRA%
) else (
  powershell -ExecutionPolicy Bypass -File ".\run_joint_unified_flip_v1.ps1" -Mode train %EXTRA%
)

exit /b %ERRORLEVEL%
