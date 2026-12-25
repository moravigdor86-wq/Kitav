@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv-lab\Scripts\python.exe" (
  echo Kitav's local Python environment is missing.
  echo Run התקנת_מעבדה.bat first.
  pause
  exit /b 1
)

set "REPORTS=%*"
if "%REPORTS%"=="" (
  echo Enter one or more evaluation JSON paths.
  echo Put quotation marks around every path that contains spaces.
  set /p REPORTS=Evaluation JSON files: 
)
if "%REPORTS%"=="" (
  echo No evaluation files were supplied.
  pause
  exit /b 2
)

".venv-lab\Scripts\python.exe" -m kitav_engine.evaluation.aggregate %REPORTS% --output "results\aggregate.json"
if errorlevel 1 (
  echo.
  echo Aggregation failed. Review the message above.
  pause
  exit /b 3
)

if exist "results\aggregate.html" start "" "results\aggregate.html"
echo.
echo Aggregate report saved:
echo "%~dp0results\aggregate.json"
echo "%~dp0results\aggregate.html"
pause
