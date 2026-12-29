@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\Pharmacy-Monitoring\.venv\Scripts\python.exe"
"%PY%" -B -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
