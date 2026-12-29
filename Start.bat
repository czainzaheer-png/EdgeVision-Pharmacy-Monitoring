@echo off
setlocal
cd /d "%~dp0"
call Setup.bat
if errorlevel 1 goto fail
.venv\Scripts\python.exe bootstrap.py serve
if not errorlevel 1 exit /b 0
:fail
echo Unable to start EdgeVision. See runtime\setup.log.
pause
exit /b 1
