@echo off
rem Double-click to run everything that is left. Output: results\finish.log
cd /d "%~dp0.."
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0finish.ps1"
echo.
pause
