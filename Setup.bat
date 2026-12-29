@echo off
setlocal
cd /d "%~dp0"
if not exist runtime mkdir runtime
echo EdgeVision - checking 64-bit Python 3.12 and dependencies...
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -c "import sys;assert sys.maxsize>2**32" >nul 2>&1
if not errorlevel 1 (
 py -3.12 -m venv .venv >>runtime\setup.log 2>&1
 goto install
)
for %%P in ("%APPDATA%\uv\python\cpython-3.12-windows-x86_64-none\python.exe" "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" "%ProgramFiles%\Python312\python.exe" "python.exe") do (
 "%%~P" -c "import sys;assert sys.version_info[:2]==(3,12) and sys.maxsize>2**32" >nul 2>&1
 if not errorlevel 1 (
  "%%~P" -m venv .venv >>runtime\setup.log 2>&1
  goto install
 )
)
echo Install 64-bit Python 3.12 from python.org and run Start.bat again.
exit /b 1
:install
if not exist ".venv\Scripts\python.exe" goto fail
.venv\Scripts\python.exe bootstrap.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe make_sample.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m src.activity_model
if errorlevel 1 echo Activity checkpoint unavailable. Person monitoring remains available.
exit /b 0
:fail
echo Setup failed. Check runtime\setup.log, available disk space and Internet access.
exit /b 1
