מעבדת Kitav — תשתית בדיקות ציבורית
===================================

מטרת המאגר
----------
מאגר זה מכיל את מנועי חלוקת השורות, מתאמי OCR, סכמות הנתונים ובדיקות אוטומטיות של Kitav.
המאגר הציבורי אינו מכיל מסמכים אישיים, תמלולי OCR פרטיים, פלטי הרצות או משקולות מודל.

הרצת בדיקות מקומית
------------------
דרישות: Python 3.13 64-bit.

1. python -m venv .venv
2. Windows: .venv\\Scripts\\activate
   Linux/macOS: source .venv/bin/activate
3. python -m pip install --upgrade pip
4. python -m pip install -r requirements-ci.txt
5. python -m pytest -q

בדיקת תחביר נוספת:
- python -m compileall -q .
- Linux: bash -n scripts/*.sh

GitHub Actions מריץ את בדיקות המקור בכל push ובכל Pull Request, בשתי סביבות:
Ubuntu ו-Windows. הבדיקות אינן מורידות מודלי OCR גדולים ואינן זקוקות למסמכים פרטיים.

הרצת המעבדה על מסמך מקומי
-------------------------
לאחר התקנת requirements-lab.txt וסביבת המנועים הדרושה:

python lab.py doctor
python lab.py run --image "נתיב\\לקובץ.png"

המסמך מועתק למאגר העבודה המקומי בלבד. אין להעלות מסמכים אישיים, תוצאות OCR או תמונות פרטיות למאגר GitHub הציבורי.

מנועים וסביבות
--------------
- מנוע חלוקה מקומי ומשולב נמצא תחת kitav_engine/segmentation_lab.
- HeOCR מותקן בנפרד, לפי requirements-heocr-lab.txt, בסביבה ייעודית.
- Kraken פועל בסביבת Linux/WSL2 ייעודית, לפי requirements-r4d-lab.txt.
- משקולות R4d/A1/R3h מסומנות במניפסט כלא מפורסמות/אחסון פרטי. הסקריפטים אינם מנסים להוריד אותן מהפניות DOI ארכיוניות.
- BLLA ו-BiblIA_01 מתועדים כחלופות ציבוריות במניפסט. אין משקולות מודל בתוך המאגר; יש לאמת רישיון ו-SHA-256 לפני התקנה.

איחוד מדדים של כמה עמודים
--------------------------
לאחר יצירת evaluation.json לכל עמוד מאומת אפשר לקבל דוח מאוחד:

python -m kitav_engine.evaluation.aggregate results\page1\evaluation.json results\page2\evaluation.json --output results\aggregate.json

הפקודה יוצרת aggregate.json ו-aggregate.html. CER/WER מחושבים לפי סך השגיאות וסך יחידות האמת, ו-Line F1 מחושב מסכומי TP/FP/FN. רק עמודים שסומנו human_verified=true משתתפים במדדים. מנוע שחסר באחד העמודים המאומתים לא יקבל דירוג כולל. הדוח המאוחד אינו מכיל את התמלולים.

הערכת OCR על מסמך אמיתי
-----------------------
1. הרץ: python lab.py run --image "C:\Documents\page.png"
2. פתח בלחיצה כפולה את open_reference_annotator.bat.
3. בחר את אותה תמונה, הדבק את sample.sha256 מתוך results.json, סמן כל שורה בתיבה נפרדת והזן תמלול ידני. ניתן להגדיל עד פי 4 ולגלול בתוך התמונה כדי לסמן שורות צפופות; ברשימת השורות אפשר למחוק שורה בודדת או לשנות את סדר הקריאה.
4. סמן את אישור הבדיקה ושמור קובץ reference JSON מקומי. למדדים לכל שורה, כתוב כל שורה פיזית בשורה נפרדת בתיבת התמלול ובאותו סדר של התיבות.
5. הרץ: python -m kitav_engine.evaluation.compare reference.json results\RUN_ID\results.json --output results\RUN_ID\evaluation.json
6. פתח את evaluation.html שנוצר לצד קובץ ה-JSON.

כלי הסימון עובד מקומית בדפדפן ואינו מעלה את התמונה או את התמלול. ברירת המחדל של Tesseract היא לבדוק את כל השורות. קבצי התמונה, הייחוס והתוצאות נשארים פרטיים ואין להעלותם למאגר הציבורי.
הדוח משווה CER/WER לעמוד ולכל שורה, וכן F1 של חלוקת שורות. F1 הוא IoU של תיבות מלבניות ולא מדד מסכות פיקסלים. ריצת OCR מוגבלת תסומן ככיסוי חלקי ולא תדורג מול ריצות מלאות.

בדיקות ואמינות
--------------
בדיקות HeOCR ו-R4d ביחידה משתמשות במנועי דמה כדי לבדוק חוזי API, העברת קואורדינטות, טיפול במודל חסר ואימות קבצים. הן אינן מהוות OCR אמיתי.
בדיקת חלוקת השורות משתמשת בדפי בדיקה סינתטיים שנוצרים בזמן הרצה.
CER/WER/F1 אינם מוצגים ללא תמלול אמת וסימון שורות שאומתו אנושית.
ציון מבני פנימי או confidence של Tesseract אינם אחוזי דיוק.

פרטיות
------
המסמכים שהמשתמש בודק נשארים במחשב שלו. אין להוסיף תמונות, תמלולים, קובצי results או lab_workspace למאגר ציבורי.
השתמשו ב-.gitignore המצורף. אם נדרשת בדיקה של מסמך פרטי ב-GitHub Actions, יש להשתמש במאגר פרטי ובאישור מפורש; ברירת המחדל היא בדיקות סינתטיות בלבד.

גרסה
----
Kitav Lab 0.4.5 — public CI baseline and local evaluation toolkit.
