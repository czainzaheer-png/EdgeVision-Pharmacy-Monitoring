@echo off
setlocal
cd /d "%~dp0"
echo Calibrating EdgeVision CPU-optimized inference. This one-time run compares real local CCTV outputs with the original model.
echo Original V1 model and tuned head are preserved.
".venv\Scripts\python.exe" -u optimize_cpu.py --force
pause
