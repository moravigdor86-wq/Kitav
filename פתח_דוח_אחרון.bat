@echo off
setlocal
cd /d "%~dp0"
if not exist "results\latest.txt" (
 echo No report yet. Run the full lab test first.
 pause
 exit /b 1
)
set /p REPORT=<"results\latest.txt"
start "" "%~dp0%REPORT%"
