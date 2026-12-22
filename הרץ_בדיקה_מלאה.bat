@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv-lab\Scripts\python.exe" (
  echo Lab environment is not installed. Run setup first.
  pause
  exit /b 1
)
set "IMAGE_PATH=%~1"
if "%IMAGE_PATH%"=="" set /p IMAGE_PATH=Enter local image path to test: 
if not exist "%IMAGE_PATH%" (
  echo Image file was not found: "%IMAGE_PATH%"
  pause
  exit /b 2
)
".venv-lab\Scripts\python.exe" lab.py run --image "%IMAGE_PATH%"
if errorlevel 1 echo Run ended with an error. Check results and logs.
pause
