@echo off
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt || (rmdir /s /q .venv & pause & exit /b 1)
)
.venv\Scripts\python -m pip install pyinstaller || (pause & exit /b 1)
.venv\Scripts\python build.py && echo Done: dist\Vectorizer\Vectorizer.exe
pause
