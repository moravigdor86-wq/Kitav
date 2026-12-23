param(
  [Parameter(Mandatory = $true)]
  [string]$Image
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

try {
  $Image = $Image.Trim().Trim('"')
  $ImagePath = (Resolve-Path -LiteralPath $Image -ErrorAction Stop).Path
  if (-not (Test-Path -LiteralPath $ImagePath -PathType Leaf)) {
    throw "קובץ התמונה לא נמצא: $ImagePath"
  }

  # This known file is a KITAV overlay with red segmentation boxes, not the clean source.
  $InputHash = (Get-FileHash -LiteralPath $ImagePath -Algorithm SHA256).Hash.ToLowerInvariant()
  $KnownOverlayHash = 'c49835ad4ba381237b12f8169dcef66ba4bcd8331e1411cb9081ba93ee62569c'
  if ($InputHash -eq $KnownOverlayHash) {
    throw 'נבחרה תמונת Overlay עם קווי חלוקה אדומים, ולא תמונת המקור הנקייה. בחר את letter_1964_original.webp או את הסריקה המקורית ללא סימונים.'
  }

  $HeocrPython = Join-Path $Root '.venv-heocr\Scripts\python.exe'
  $Worker = Join-Path $Root 'engines\heocr_worker.py'
  $EngineRoot = Join-Path $Root 'kitav_engine'
  if (-not (Test-Path $HeocrPython)) {
    throw 'סביבת HeOCR חסרה. הפעל תחילה התקנת_מנועים.bat.'
  }
  if (-not (Test-Path $Worker)) { throw 'קובץ HeOCR worker חסר.' }

  $PythonInfo = @(& $HeocrPython -c 'import sys,struct; print(f"{sys.version_info.major}.{sys.version_info.minor}"); print(struct.calcsize("P") * 8)' 2>$null)
  $PythonVersion = if ($PythonInfo.Count -ge 1) { $PythonInfo[0].Trim() } else { '' }
  $PythonBits = if ($PythonInfo.Count -ge 2) { $PythonInfo[1].Trim() } else { '' }
  if ($LASTEXITCODE -ne 0 -or $PythonVersion -ne '3.13' -or $PythonBits -ne '64') {
    throw "שלב 1 דורש Python 3.13 64-bit; נמצאה גרסה $PythonVersion ($PythonBits-bit). הפעל את התקנת_מנועים.bat."
  }

  $Version = (& $HeocrPython -c 'import importlib.metadata; print(importlib.metadata.version("heocr"))' 2>&1 | Select-Object -Last 1).ToString().Trim()
  if ($LASTEXITCODE -ne 0 -or $Version -ne '0.4.23') {
    throw "נדרשת HeOCR 0.4.23 בסביבה המבודדת; נמצאה גרסה: $Version"
  }

  $Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
  $Output = Join-Path $Root "results\heocr_stage1\$Stamp"
  New-Item -ItemType Directory -Force -Path $Output | Out-Null

  $env:HEOCR_MODELS = Join-Path $Root 'models\heocr-cache'
  $env:HEOCR_NO_UPDATE_CHECK = '1'
  $env:HF_HUB_DISABLE_TELEMETRY = '1'
  $env:HF_HUB_OFFLINE = '1'

  $Tesseract = Get-Command 'tesseract.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  $Arguments = @(
    $Worker, '--image', $ImagePath, '--output', $Output,
    '--engine-root', $EngineRoot, '--root', $Root, '--max-lines', '0'
  )
  if ($Tesseract) {
    $Arguments += @('--tesseract', $Tesseract.Source)
    $env:HEOCR_TESSERACT = $Tesseract.Source
  }

  Write-Host ''
  Write-Host 'KITAV — שלב 1: בדיקת HeOCR על מסמך אמיתי' -ForegroundColor Cyan
  Write-Host "קובץ: $ImagePath"
  Write-Host "Python: $PythonVersion ($PythonBits-bit)"
  Write-Host "גרסת HeOCR: $Version"
  Write-Host 'מצב: מסמך מלא + כל חיתוכי השורות שזוהו (ללא הגבלת מספר שורות).'
  Write-Host 'ההרצה מקומית; התמונה והתוצאות אינן נשלחות ל-GitHub.'
  Write-Host ''

  & $HeocrPython @Arguments
  $WorkerExit = $LASTEXITCODE

  $ResultPath = Join-Path $Output 'worker_result.json'
  if (-not (Test-Path $ResultPath)) {
    throw "ה-worker לא יצר worker_result.json. קוד יציאה: $WorkerExit"
  }
  $Result = Get-Content -Raw -Encoding UTF8 $ResultPath | ConvertFrom-Json

  $Summary = [ordered]@{
    created = (Get-Date).ToString('o')
    image = $ImagePath
    heocr_version = $Version
    python_version = $PythonVersion
    python_bits = $PythonBits
    source_sha256 = $Result.source_sha256
    worker_exit_code = $WorkerExit
    worker_status = $Result.status
    total_runtime_seconds = $Result.run_duration_seconds
    whole_page_runtime_seconds = $Result.whole_page_runtime_seconds
    segmentation_runtime_seconds = $Result.segmentation_runtime_seconds
    line_ocr_total_runtime_seconds = $Result.line_ocr_total_runtime_seconds
    line_ocr_average_runtime_seconds = $Result.line_ocr_average_runtime_seconds
    whole_page_characters = $Result.whole_page.char_count
    detected_lines = $Result.line_count_detected
    supplied_lines = $Result.line_count_supplied
    successful_line_reads = $Result.line_read_success_count
    failed_or_skipped_line_reads = $Result.line_read_error_count
    blank_line_reads = $Result.blank_line_read_count
    successful_nonblank_line_reads = $Result.line_read_success_count - $Result.blank_line_read_count
    confidence_metadata_items = $Result.confidence_metadata_count
    confidence_note = 'Raw model metadata when available; not a calibrated probability or accuracy score.'
    line_evaluation_complete = $Result.line_evaluation_complete
    output_directory = $Output
    accuracy_note = 'No human-verified transcription was supplied; this run measures runtime/output only, not CER/WER accuracy.'
  }
  $SummaryPath = Join-Path $Output 'stage1_summary.json'
  $Summary | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 $SummaryPath

  Write-Host ''
  Write-Host 'סיכום הרצה:' -ForegroundColor Green
  $Summary | ConvertTo-Json -Depth 5
  Write-Host ''
  Write-Host "טקסט עמוד מלא: $(Join-Path $Output 'whole_page.txt')"
  Write-Host "טקסט שורות: $(Join-Path $Output 'line_text.txt')"
  Write-Host "תוצאות מפורטות: $ResultPath"
  Write-Host "סיכום: $SummaryPath"

  if ($WorkerExit -ne 0 -or $Result.status -notin @('success', 'no_reading')) {
    exit 1
  }
  exit 0
}
catch {
  Write-Host ("שגיאה: " + $_.Exception.Message) -ForegroundColor Red
  exit 1
}
finally {
  Remove-Item Env:HEOCR_MODELS -ErrorAction SilentlyContinue
  Remove-Item Env:HEOCR_NO_UPDATE_CHECK -ErrorAction SilentlyContinue
  Remove-Item Env:HF_HUB_DISABLE_TELEMETRY -ErrorAction SilentlyContinue
  Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
  Remove-Item Env:HEOCR_TESSERACT -ErrorAction SilentlyContinue
}
