# KITAV Line Segmentation Lab 0.3.6
מעבדת בדיקה משולבת של כל שלבי החלוקה. מכילה דף סינתטי אחד עם שתי עמודות, ארבע שורות, רווחי מילים, סימנים, קווים וגשר בין-שורות.
הדף המלא עובר בינאריזציה וחלוקה; לא משתמשים בשכבת טקסט נקייה מוסתרת.
הרצה:
`python -m pip install -r requirements.txt`
`PYTHONPATH="$PWD/baseline_0_6_5:$PWD" python run_integrated_lab.py`
`PYTHONPATH="$PWD/baseline_0_6_5:$PWD" python -m unittest discover -v`
ב-Windows PowerShell: `$env:PYTHONPATH = "$PWD\baseline_0_6_5;$PWD"`.
47/47 tests pass after clean archive extraction.
כל התוצאות סינתטיות. אין OCR/CER/WER או שינוי בקוד המוצר.
