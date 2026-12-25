@echo off
setlocal
set "TOOL=%~dp0kitav_engine\evaluation\annotate.html"
if not exist "%TOOL%" (
  echo Cannot find the Kitav reference annotator:
  echo "%TOOL%"
  echo.
  echo Make sure this batch file is next to the kitav_engine folder.
  pause
  exit /b 1
)
start "" "%TOOL%"
exit /b 0
