@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set "PY=.venv-heocr\Scripts\python.exe"
if not exist "%PY%" (
  echo HeOCR is not installed in its isolated environment.
  echo Run התקנת_מנועים.bat first.
  pause
  exit /b 2
)

if not exist "results\hebrew_handwriting_benchmark" mkdir "results\hebrew_handwriting_benchmark"
set "BENCHMARK_ARGS=%*"
if not defined BENCHMARK_ARGS set "BENCHMARK_ARGS=--config lines --split test"

echo.
echo Running the Hebrew handwriting benchmark locally.
echo The gated dataset must already be accepted in your Hugging Face account.
echo Images and transcripts stay in the local dataset cache; the report contains metrics only.
echo.

"%PY%" -m kitav_engine.evaluation.run_hebrew_handwriting_benchmark %BENCHMARK_ARGS% --open-report
set "RUN_EXIT=%ERRORLEVEL%"

if "%RUN_EXIT%"=="0" (
  echo Benchmark completed successfully. The generated report was opened.
) else (
  echo Benchmark run failed with exit code %RUN_EXIT%. No report was opened.
)

pause
exit /b %RUN_EXIT%
