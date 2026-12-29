@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo The existing EdgeVision virtual environment was not found.
 pause
 exit /b 1
)
echo Real model verification and CCTV inference - this can take several minutes on CPU.
echo For best results, close other EdgeVision sessions before starting.
".venv\Scripts\python.exe" -u smoke_model.py %*
echo Test exit code: %errorlevel%
pause
