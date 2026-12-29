@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo The existing EdgeVision virtual environment was not found.
 pause
 exit /b 1
)
echo Starting EdgeVision AI on http://127.0.0.1:8502
echo Close this console with Ctrl+C when finished.
".venv\Scripts\python.exe" -m streamlit run app.py --global.developmentMode=false --server.address 127.0.0.1 --server.port 8502 --browser.gatherUsageStats false
pause
