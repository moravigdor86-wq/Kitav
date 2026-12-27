@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv-heocr\Scripts\python.exe"
if not exist "%PY%" (
  echo HeOCR is not installed in its isolated environment.
  echo Run התקנת_מנועים.bat first.
  pause
  exit /b 2
)
if not exist "results" mkdir "results"
"%PY%" "engines\heocr_environment_check.py" --root "%CD%" --output "results\heocr_environment_check.json"
set "RC=%ERRORLEVEL%"
echo.
if "%RC%"=="0" (
  echo HeOCR environment is ready. This check verifies package and model integrity, not OCR accuracy.
) else (
  echo HeOCR environment is incomplete. Read results\heocr_environment_check.json and logs\install_engines.log.
)
pause
exit /b %RC%
