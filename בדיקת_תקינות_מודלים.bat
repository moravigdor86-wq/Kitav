@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv-lab\Scripts\python.exe" (
  ".venv-lab\Scripts\python.exe" "בדיקת_תקינות_מודלים.py"
) else (
  python "בדיקת_תקינות_מודלים.py"
)
echo.
echo הדוח נשמר בתיקייה results\model_integrity
pause
