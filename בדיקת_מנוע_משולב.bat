@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-lab\Scripts\python.exe" (
  echo Lab environment is not installed. Run התקנת_מעבדה.bat first.
  pause
  exit /b 1
)
".venv-lab\Scripts\python.exe" test_hybrid_engine.py
if errorlevel 1 echo Hybrid engine tests failed.
pause
