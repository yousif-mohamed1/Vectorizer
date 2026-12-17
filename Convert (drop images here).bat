@echo off
rem Drop image files or a folder onto this file. SVGs are saved next to the images.
if "%~1"=="" goto help
if not exist "%~dp0.venv" goto setup
"%~dp0.venv\Scripts\python" "%~dp0vectorize.py" %*
pause
exit /b
:help
echo Drop images or a folder onto this file.
pause
exit /b
:setup
echo Run "Start Vectorizer.bat" once first.
pause
