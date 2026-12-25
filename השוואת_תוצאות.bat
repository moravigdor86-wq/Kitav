@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv-lab\Scripts\python.exe" (
  echo Kitav's local Python environment is missing.
  echo Run התקנת_מעבדה.bat first.
  pause
  exit /b 1
)

set "REFERENCE=%~1"
set "PREDICTION=%~2"
if "%REFERENCE%"=="" (
  echo Enter the path without surrounding quotation marks.
  set /p REFERENCE=Private human-reference JSON path: 
)
if "%PREDICTION%"=="" (
  echo Enter the path without surrounding quotation marks.
  set /p PREDICTION=KITAV results.json path: 
)

if not exist "%REFERENCE%" (
  echo Reference file was not found: "%REFERENCE%"
  pause
  exit /b 2
)
if not exist "%PREDICTION%" (
  echo Prediction file was not found: "%PREDICTION%"
  pause
  exit /b 3
)

for %%I in ("%PREDICTION%") do set "OUTPUT=%%~dpIevaluation.json"
for %%I in ("%PREDICTION%") do set "HTML=%%~dpIevaluation.html"

".venv-lab\Scripts\python.exe" -m kitav_engine.evaluation.compare "%REFERENCE%" "%PREDICTION%" --output "%OUTPUT%"
if errorlevel 1 (
  echo.
  echo Evaluation failed. Review the message above.
  pause
  exit /b 4
)

if exist "%HTML%" start "" "%HTML%"
echo.
echo Evaluation completed. Files saved beside the source run:
echo "%OUTPUT%"
echo "%HTML%"
pause
