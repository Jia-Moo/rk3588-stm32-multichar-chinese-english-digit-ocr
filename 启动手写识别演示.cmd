@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0handwriting_lab"
if errorlevel 1 goto failed
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -X utf8 bootstrap.py
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -X utf8 launch.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo Startup failed. Please check the messages above.
pause
exit /b 1
