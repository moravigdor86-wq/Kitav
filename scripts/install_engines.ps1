$ErrorActionPreference = 'Continue'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Log = Join-Path $Root 'logs\install_engines.log'
New-Item -ItemType Directory -Force -Path (Split-Path $Log) | Out-Null
function Log($m) { $line = "$(Get-Date -Format s) $m"; $line | Tee-Object -FilePath $Log -Append }
function Find-HeOCRPython313 {
  # Prefer the base lab interpreter when it is already Python 3.13 (64-bit).
  if ($PythonVersion -eq '3.13') {
    return @{Exe=$BasePy; Prefix=@(); Version='3.13'}
  }

  # Otherwise use the Windows Python launcher to select Python 3.13 explicitly.
  $Launcher = Get-Command 'py' -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($Launcher) {
    & $Launcher.Source -3.13 -c 'import sys,struct; raise SystemExit(0 if sys.version_info[:2] == (3,13) and struct.calcsize("P") == 8 else 2)' *> $null
    if ($LASTEXITCODE -eq 0) {
      return @{Exe=$Launcher.Source; Prefix=@('-3.13'); Version='3.13'}
    }
  }

  # Fallback for installations without the Python launcher.
  foreach ($cmd in @('python.exe','python3.exe')) {
    $candidate = Get-Command $cmd -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($candidate -and $candidate.Source -notmatch '\\WindowsApps\\') {
      $info = @(& $candidate.Source -c 'import sys,struct; print(f"{sys.version_info.major}.{sys.version_info.minor}"); print(struct.calcsize("P") * 8)' 2>$null)
      if ($LASTEXITCODE -eq 0 -and $info.Count -ge 2 -and $info[0].Trim() -eq '3.13' -and $info[1].Trim() -eq '64') {
        return @{Exe=$candidate.Source; Prefix=@(); Version='3.13'}
      }
    }
  }
  return $null
}

$BasePy = Join-Path $Root '.venv-lab\Scripts\python.exe'
if (-not (Test-Path $BasePy)) { Write-Host 'תחילה הפעל התקנת_מעבדה.bat'; exit 1 }
$PythonVersion = (& $BasePy -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>$null | Select-Object -Last 1).Trim()
if ($LASTEXITCODE -ne 0 -or $PythonVersion -notin @('3.11','3.12','3.13','3.14')) {
  Write-Host "גרסת Python של המעבדה אינה נתמכת ל-HeOCR: $PythonVersion. נדרשת Python 3.11–3.14 64-bit." -ForegroundColor Red
  exit 1
}

$HeocrStatus = 'not_attempted'
$PageModelStatus = 'not_attempted'
$ProbeData = $null
$TesseractPath = $null
$HeocrPy = Join-Path $Root '.venv-heocr\Scripts\python.exe'
$ModelCache = Join-Path $Root 'models\heocr-cache'
$ProbeScript = Join-Path $Root 'engines\heocr_environment_check.py'
$ProbeOutput = Join-Path $Root 'results\heocr_environment_check.json'

try {
  New-Item -ItemType Directory -Force -Path $ModelCache, (Split-Path $ProbeOutput) | Out-Null
  if (-not (Test-Path $HeocrPy)) {
    $HeocrBootstrap = Find-HeOCRPython313
    if (-not $HeocrBootstrap) {
      throw 'נדרש Python 3.13 64-bit עבור HeOCR. התקן Python 3.13 64-bit והפעל שוב; סביבת המעבדה הבסיסית יכולה להישאר בגרסה אחרת.'
    }
    Log 'Creating isolated HeOCR environment with Python 3.13 64-bit.'
    $VenvArgs = @($HeocrBootstrap.Prefix) + @('-m','venv',(Join-Path $Root '.venv-heocr'))
    & $HeocrBootstrap.Exe @VenvArgs
    if ($LASTEXITCODE -ne 0) { throw 'יצירת .venv-heocr עם Python 3.13 נכשלה' }
  }
  $HeocrInfo = @(& $HeocrPy -c 'import sys,struct; print(f"{sys.version_info.major}.{sys.version_info.minor}"); print(struct.calcsize("P") * 8)' 2>$null)
  $HeocrPythonVersion = if ($HeocrInfo.Count -ge 1) { $HeocrInfo[0].Trim() } else { '' }
  $HeocrPythonBits = if ($HeocrInfo.Count -ge 2) { $HeocrInfo[1].Trim() } else { '' }
  if ($LASTEXITCODE -ne 0 -or $HeocrPythonVersion -ne '3.13' -or $HeocrPythonBits -ne '64') {
    throw "סביבת HeOCR חייבת להיות Python 3.13 64-bit; נמצאה גרסה $HeocrPythonVersion ($HeocrPythonBits-bit). המתקין לא מחק או החליף סביבה קיימת. שנה את שם התיקייה .venv-heocr או הסר אותה ידנית, ואז הפעל שוב."
  }

  & $HeocrPy -m pip --version
  if ($LASTEXITCODE -ne 0) { throw 'pip אינו זמין בסביבת HeOCR' }

  $Wheel = Join-Path $Root 'downloads\heocr-0.4.23-py3-none-any.whl'
  New-Item -ItemType Directory -Force -Path (Split-Path $Wheel) | Out-Null
  & $BasePy 'kitav_engine\download_heocr.py' --url 'https://files.pythonhosted.org/packages/50/27/eac4a94f7df5a9108c1f09594eff0ee475b03f72724b9afb02010aa408f8/heocr-0.4.23-py3-none-any.whl' --output $Wheel --sha256 '8b904cd830576dd9b13540e0e820bd587fd2f42fc509483148a43578a02928ed' --attempts 6 --retry-delay 8
  if ($LASTEXITCODE -ne 0) { throw 'הורדת HeOCR נכשלה. קובץ חלקי נשמר, וניתן להפעיל שוב כדי להמשיך.' }

  # Install from the SHA-256-verified official wheel. OpenCV is required by
  # Kitav's local line-crop generator running inside this same isolated venv.
  & $HeocrPy -m pip install --prefer-binary --timeout 120 --retries 4 $Wheel 'opencv-python-headless>=4.10,<5'
  if ($LASTEXITCODE -ne 0) { throw 'התקנת HeOCR או OpenCV נכשלה. בדוק את יומן pip והפעל שוב.' }

  $env:HEOCR_MODELS = $ModelCache
  $env:HEOCR_NO_UPDATE_CHECK = '1'
  $env:HF_HUB_DISABLE_TELEMETRY = '1'

  # Find a real Windows Tesseract executable. Keep TESSDATA_PREFIX untouched:
  # a Hebrew-only folder without eng and configs/tsv would break HeOCR routing.
  $cmd = Get-Command 'tesseract.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($cmd) { $TesseractPath = $cmd.Source }
  if (-not $TesseractPath) {
    $ProgramFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    $candidateRoots = @($env:ProgramFiles, $ProgramFilesX86, $env:LOCALAPPDATA) | Where-Object { $_ }
    foreach ($base in $candidateRoots) {
      $suffix = if ($base -eq $env:LOCALAPPDATA) { 'Programs\Tesseract-OCR\tesseract.exe' } else { 'Tesseract-OCR\tesseract.exe' }
      $candidate = Join-Path $base $suffix
      if (Test-Path $candidate) { $TesseractPath = $candidate; break }
    }
  }
  if ($TesseractPath) { $env:HEOCR_TESSERACT = $TesseractPath }

  # The line reader is bundled in the 0.4.23 wheel. The whole-page manuscript
  # ONNX segmenter is a separate 5,078,708-byte model. Use the lab's resumable,
  # SHA-pinned downloader rather than a one-shot SDK download.
  Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
  Log 'Checking bundled HeOCR line reader and ONNX Runtime before page-model fetch.'
  $PreProbe = Join-Path $Root 'results\heocr_pre_download_probe.json'
  $PreArgs = @($ProbeScript, '--root', $Root, '--output', $PreProbe)
  if ($TesseractPath) { $PreArgs += @('--tesseract', $TesseractPath) }
  & $HeocrPy @PreArgs | Tee-Object -FilePath (Join-Path $Root 'logs\heocr_probe_before_download.json')
  if ($LASTEXITCODE -ne 0) { throw 'בדיקת חבילת HeOCR/קורא השורות נכשלה. לא ממשיכים להורדת מודל העמוד.' }

  # Run one real CPU inference with the bundled handwriting reader on a
  # synthetic line. This verifies ONNX Runtime and decoder assets locally
  # before the optional whole-page segmenter is downloaded.
  $RuntimeVerifier = Join-Path $Root 'engines\verify_heocr_runtime.py'
  Log 'Running HeOCR API and bundled handwriting inference smoke test.'
  $RuntimeText = & $HeocrPy $RuntimeVerifier 2>&1
  $RuntimeExit = $LASTEXITCODE
  $RuntimeText | Tee-Object -FilePath (Join-Path $Root 'logs\heocr_runtime_smoke.log')
  if ($RuntimeExit -ne 0) { throw 'בדיקת ההרצה של מודל כתב היד נכשלה. בדוק את logs\heocr_runtime_smoke.log.' }

  $PageModelPath = Join-Path $ModelCache 'heocr-seg-handwriting-onnx-v1.onnx'
  & $BasePy 'kitav_engine\download_heocr.py' --url 'https://huggingface.co/HeOCR/heocr-seg-handwriting/resolve/99ad4f5ccaf96cb28d7ade2f7b77a6d3d7cb6ca4/heocr-seg-handwriting-v1.onnx' --output $PageModelPath --sha256 'da590ab68fa879aef0c360c2f1427fe94dd7d10379d99123b235c0da037ce1bd' --min-bytes 5078708 --label 'HeOCR ONNX page segmenter' --attempts 6 --retry-delay 8
  if ($LASTEXITCODE -eq 0) {
    $PageModelStatus = 'downloaded_and_sha256_verified_pending_registry_probe'
    Log 'HeOCR page-segmentation model download completed and SHA-256 verified by the resumable downloader.'
  } else {
    $PageModelStatus = 'not_downloaded_network_or_model_error'
    Log 'WARNING: page-level ONNX segmenter was not downloaded. The bundled line reader remains available.'
  }

  $env:HF_HUB_OFFLINE = '1'
  $ProbeArgs = @($ProbeScript, '--root', $Root, '--output', $ProbeOutput)
  if ($TesseractPath) { $ProbeArgs += @('--tesseract', $TesseractPath) }
  $ProbeText = & $HeocrPy @ProbeArgs 2>&1
  $ProbeExit = $LASTEXITCODE
  $ProbeText | Tee-Object -FilePath (Join-Path $Root 'logs\heocr_environment_check.log')
  if (Test-Path $ProbeOutput) { $ProbeData = Get-Content -Raw -Encoding UTF8 $ProbeOutput | ConvertFrom-Json }
  if (-not $ProbeData) { throw 'דוח בדיקת HeOCR לא נוצר.' }

  if (-not $ProbeData.capabilities.handwriting_line_reader_ready -or -not $ProbeData.capabilities.kitav_line_crops_ready) {
    throw 'HeOCR הותקן אך קורא השורות או תלות חיתוכי השורות לא עברו אימות.'
  }
  if ($ProbeData.capabilities.whole_page_handwriting_route_ready) {
    $PageModelStatus = 'verified_local_onnx_segmenter'
  } elseif ($PageModelStatus -ne 'not_downloaded_network_or_model_error') {
    $PageModelStatus = 'missing_or_invalid_after_probe'
  }

  if ($ProbeData.capabilities.whole_page_hebrew_ocr_ready) {
    $HeocrStatus = 'ready: HeOCR 0.4.23, bundled handwriting line reader verified, OpenCV worker dependency verified, Tesseract heb available'
  } else {
    $HeocrStatus = 'partial: HeOCR line reader and Kitav crops ready; Tesseract Hebrew executable/data not fully verified'
  }
  if (-not $ProbeData.capabilities.whole_page_handwriting_route_ready) {
    $HeocrStatus += '; whole-page manuscript route unavailable until ONNX segmenter is downloaded and SHA-256 verified'
  }
  Log $HeocrStatus
} catch {
  $HeocrStatus = 'failed: ' + $_.Exception.Message
  Log $HeocrStatus
} finally {
  Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
  Remove-Item Env:HEOCR_MODELS -ErrorAction SilentlyContinue
  Remove-Item Env:HEOCR_NO_UPDATE_CHECK -ErrorAction SilentlyContinue
  Remove-Item Env:HEOCR_TESSERACT -ErrorAction SilentlyContinue
  Remove-Item Env:HF_HUB_DISABLE_TELEMETRY -ErrorAction SilentlyContinue
}

# Kraken/heocr-engine remain a separate WSL2 task; this script does not install them.
$WslStatus = 'not_configured'
try {
  $Wsl = Get-Command 'wsl.exe' -ErrorAction SilentlyContinue
  if ($Wsl) {
    $list = @(& wsl.exe --list --verbose 2>$null | ForEach-Object { ($_ -replace "`0",'').Trim() } | Where-Object { $_ })
    $hasV2 = $false
    foreach ($line in $list) { if ($line -match '\s2\s*$') { $hasV2 = $true; break } }
    if ($hasV2) { $WslStatus = 'WSL2 distro detected; Kraken setup remains a separate stage' }
    else { $WslStatus = 'WSL2 Ubuntu not detected. Optional later stage: wsl --install -d Ubuntu-24.04' }
  } else { $WslStatus = 'WSL is not installed. Kraken belongs to the later WSL2 stage.' }
} catch { $WslStatus = 'WSL check failed: ' + $_.Exception.Message }
Log $WslStatus

$Status = @{
  python=$PythonVersion
  heocr_python=if (Test-Path $HeocrPy) { $HeocrPythonVersion } else { $null }
  heocr=$HeocrStatus
  page_segmenter=$PageModelStatus
  heocr_probe=$ProbeData
  tesseract_path=$TesseractPath
  wsl=$WslStatus
  updated=(Get-Date).ToString('o')
}
$Status | ConvertTo-Json -Depth 12 | Set-Content -Encoding UTF8 (Join-Path $Root 'engine_install_status.json')
Write-Host "HeOCR: $HeocrStatus"
Write-Host "מודל חלוקת עמוד: $PageModelStatus"
Write-Host "Kraken: $WslStatus"
Write-Host 'HeOCR מותקן בסביבת Windows מבודדת. Kraken אינו מותקן בשלב זה.'
Write-Host 'אם HeOCR חלקי בגלל הורדת המודל, קורא השורות הבודד עדיין זמין; אפשר להפעיל שוב את מתקין המנועים לאחר פתיחת החיבור.'
if ($HeocrStatus -like 'failed:*') { exit 1 }
exit 0
