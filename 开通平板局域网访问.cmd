@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0handwriting_lab"
if errorlevel 1 goto failed
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".irewall.ps1" %*
if errorlevel 1 goto failed
echo Local network access is enabled. Connect both devices to the same network.
pause
exit /b 0
:failed
echo Failed. If administrator access is required, right-click this file and run as administrator.
pause
exit /b 1
