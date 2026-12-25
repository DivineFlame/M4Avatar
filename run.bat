@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Setting up. This happens once and takes a few minutes.
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if not exist .venv\Scripts\python.exe (
    echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/ and run this file again.
    pause
    exit /b 1
  )
)
if not exist .venv\installed.txt (
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo The setup did not finish. Check the internet connection and run this file again.
    pause
    exit /b 1
  )
  echo ok> .venv\installed.txt
)
start "" /b cmd /c "timeout /t 6 >nul & start http://localhost:8090"
.venv\Scripts\python -m m4avatar.server
pause
