@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv-lab\Scripts\python.exe" (
  echo סביבת המעבדה אינה מותקנת.
  echo הפעל תחילה את התקנת_מעבדה.bat
  pause
  exit /b 1
)

set "IMAGE_PATH=%~1"
if not defined IMAGE_PATH (
  echo גרור לכאן קובץ תמונה והקש Enter, או גרור תמונה על קובץ ההפעלה.
  set /p "IMAGE_PATH=נתיב מלא לתמונה (ללא מרכאות): "
)
if not defined IMAGE_PATH (
  echo לא נבחר קובץ תמונה.
  pause
  exit /b 2
)
if not exist "%IMAGE_PATH%" (
  echo קובץ התמונה לא נמצא: "%IMAGE_PATH%"
  pause
  exit /b 2
)

echo.
echo מריץ את KITAV על המסמך שנבחר...
".venv-lab\Scripts\python.exe" lab.py run --image "%IMAGE_PATH%"
set "RUN_EXIT=%ERRORLEVEL%"

if "%RUN_EXIT%"=="0" (
  echo.
  echo ההרצה הסתיימה. הדוח האחרון ייפתח כעת.
) else (
  echo.
  echo ההרצה הסתיימה עם שגיאה. נפתח הדוח שנוצר לצורך אבחון, אם קיים.
)

set "REPORT_PATH="
if exist "results\latest.txt" set /p "REPORT_PATH="<"results\latest.txt"
if defined REPORT_PATH (
  if exist "%~dp0%REPORT_PATH%" (
    start "" "%~dp0%REPORT_PATH%"
  ) else (
    echo לא נמצא קובץ הדוח: "%REPORT_PATH%"
  )
) else (
  echo לא נוצר דוח אחרון. בדוק את יומני ההרצה בתיקיית results.
)

pause
exit /b %RUN_EXIT%
