@echo off
setlocal

cd /d "%~dp0"

set MODE=%1
if "%MODE%"=="" set MODE=train

if /I "%MODE%"=="eval" (
  powershell -ExecutionPolicy Bypass -File ".\run_joint_unified_flip_v1.ps1" -Mode eval
) else (
  powershell -ExecutionPolicy Bypass -File ".\run_joint_unified_flip_v1.ps1" -Mode train
)

exit /b %ERRORLEVEL%
