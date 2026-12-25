@echo off
cd /d "%~dp0"
if exist ".venv-lab\Scripts\python.exe" (
  ".venv-lab\Scripts\python.exe" model_integrity.py
) else (
  python model_integrity.py
)
if errorlevel 1 pause
