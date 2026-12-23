@echo off
setlocal
cd /d "%~dp0"
if not "%~1"=="" (
  set "IMAGE=%~1"
) else (
  echo KITAV - שלב 1: בדיקת HeOCR על מסמך אמיתי
  echo גרור לכאן את קובץ התמונה או הדבק נתיב מלא, ואז לחץ Enter.
  set /p IMAGE=נתיב התמונה: 
)
if "%IMAGE%"=="" (
  echo לא נבחר קובץ.
  pause
  exit /b 2
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "scripts\run_heocr_stage1.ps1" -Image "%IMAGE%"
if errorlevel 1 (
  echo.
  echo ההרצה נכשלה. בדוק את הודעת השגיאה ואת תיקיית results.
) else (
  echo.
  echo ההרצה הסתיימה. התוצאות נשמרו בתיקיית results.
)
pause
