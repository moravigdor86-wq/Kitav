@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\install_kraken_wsl.ps1"
if errorlevel 1 echo Installation failed. See the PowerShell message above.
pause
