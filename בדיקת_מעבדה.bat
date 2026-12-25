@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-lab\Scripts\python.exe" (
  echo Lab environment is not installed. Run setup first.
  pause
  exit /b 1
)
".venv-lab\Scripts\python.exe" lab.py doctor
pause
