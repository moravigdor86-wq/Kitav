@echo off
chcp 65001 >nul
title KITAV - Build Offline Python Bundle
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0BUILD_KITAV_OFFLINE_BUNDLE.ps1"
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo Bundle build failed. See the BUILD_LOG.txt in the KITAV_BUNDLE_BUILD_* folder.
if "%RC%"=="0" echo Bundle ZIP was created on your Desktop.
pause
exit /b %RC%
