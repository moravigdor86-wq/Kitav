$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Log = Join-Path $Root 'logs\install_lab.log'
New-Item -ItemType Directory -Force -Path (Split-Path $Log) | Out-Null
function Log($m) { $line = "$(Get-Date -Format s) $m"; $line | Tee-Object -FilePath $Log -Append }
function Find-Python {
  foreach ($v in @('3.14','3.13','3.12','3.11')) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
      & py ("-"+$v) -c 'import sys,struct; print(sys.version.split()[0]); raise SystemExit(0 if struct.calcsize("P")==8 else 2)' *> $null
      if ($LASTEXITCODE -eq 0) { return @{Exe='py'; Prefix=@('-'+$v); Version=$v} }
    }
  }
  foreach ($cmd in @('python.exe','python3.exe')) {
    $c = Get-Command $cmd -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c -and $c.Source -notmatch '\\WindowsApps\\') {
      $v = & $c.Source -c 'import sys,struct; print(f"{sys.version_info.major}.{sys.version_info.minor}"); print("64" if struct.calcsize("P")==8 else "32")' 2>$null
      if ($LASTEXITCODE -eq 0 -and $v.Count -ge 2 -and $v[1] -eq '64' -and $v[0] -in @('3.14','3.13','3.12','3.11')) { return @{Exe=$c.Source; Prefix=@(); Version=$v[0]} }
    }
  }
  throw 'לא נמצא Python 64-bit בגרסה 3.11–3.14. התקן Python 3.14 או 3.13 64-bit מאתר python.org והפעל שוב.'
}
try {
  $py = Find-Python
  Log "Selected Python $($py.Version)"
  $VenvPy = Join-Path $Root '.venv-lab\Scripts\python.exe'
  if (-not (Test-Path $VenvPy)) {
    $VenvArgs = @($py.Prefix) + @('-m','venv','.venv-lab')
    & $py.Exe @VenvArgs
    if ($LASTEXITCODE -ne 0) { throw 'יצירת סביבת Python נכשלה.' }
  }
  & $VenvPy -m pip install --upgrade pip
  if ($LASTEXITCODE -ne 0) { throw 'עדכון pip נכשל.' }
  & $VenvPy -m pip install --prefer-binary --timeout 120 --retries 4 -r requirements-lab.txt
  if ($LASTEXITCODE -ne 0) { throw 'התקנת חבילות המעבדה נכשלה. בדוק את יומן ההתקנה.' }
  Log 'Base laboratory environment installed.'
  & $VenvPy lab.py doctor
  if ($LASTEXITCODE -ne 0) { throw 'בדיקת סביבת המעבדה נכשלה.' }
  Log 'ההתקנה הבסיסית הושלמה. מנועי HeOCR ו-R4d מותקנים בנפרד.'
  exit 0
} catch { Log ('ERROR: ' + $_.Exception.Message); Write-Host $_.Exception.Message -ForegroundColor Red; exit 1 }
