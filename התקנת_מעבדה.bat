@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\install_lab.ps1"
if errorlevel 1 echo Lab setup failed. Check logs\install_lab.log
pause
