@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0handwriting_lab"
if errorlevel 1 goto failed
if not exist ".venv\Scripts\python.exe" (
    echo The handwriting environment was not found.
    goto failed
)
".venv\Scripts\python.exe" -X utf8 stop.py
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
