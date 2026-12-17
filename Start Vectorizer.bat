@echo off
cd /d "%~dp0"
if not exist .venv (
  echo First start: installing, this takes a few minutes...
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt || (rmdir /s /q .venv & pause & exit /b 1)
)
start "" .venv\Scripts\pythonw app.py %*
