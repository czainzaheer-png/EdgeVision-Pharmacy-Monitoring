@echo off
setlocal
cd /d "%~dp0"
call Setup.bat
if errorlevel 1 goto fail
.venv\Scripts\python.exe import_v1.py
if errorlevel 1 goto fail
if not exist "models\VideoMAE\model.safetensors" (
 echo Download the original model.safetensors into Downloads and retry.
 goto fail
)
if not exist reports mkdir reports
.venv\Scripts\python.exe -u incident_validation.py "%USERPROFILE%\Downloads"
if errorlevel 1 goto fail
echo Results in reports\incident_validation.csv
call Start.bat
exit /b
:fail
echo Validation incomplete. See output above.
pause
exit /b 1
