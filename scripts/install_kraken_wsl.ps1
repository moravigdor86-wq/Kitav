param([string]$Distro = '')
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$WslExe = Get-Command 'wsl.exe' -ErrorAction SilentlyContinue
if (-not $WslExe) { throw 'WSL אינו מותקן. התקן WSL2 עם Ubuntu 24.04 לפני הפעלת Kraken.' }
if (-not $Distro) {
  if (Test-Path (Join-Path $Root 'kraken_wsl_status.json')) {
    try { $Distro = (Get-Content (Join-Path $Root 'kraken_wsl_status.json') -Raw | ConvertFrom-Json).distro } catch {}
  }
}
if (-not $Distro) {
  $lines = @(& wsl.exe --list --verbose 2>$null | ForEach-Object { ($_ -replace "`0",'').Trim() } | Where-Object { $_ })
  foreach ($line in $lines) {
    if ($line -match '^\*?\s*([^\s]+).*\s2\s*$') { $Distro = $Matches[1]; break }
  }
}
if (-not $Distro) {
  throw 'לא נמצאה הפצת WSL2. פתח PowerShell כמנהל והריץ: wsl --install -d Ubuntu-24.04. לאחר ההתקנה והפעלה מחדש, הפעל שוב.'
}
$WslRoot = (& wsl.exe -d $Distro -- wslpath -a $Root).Trim()
if ($LASTEXITCODE -ne 0 -or -not $WslRoot) { throw "לא ניתן להמיר את נתיב המעבדה ל-WSL: $Root" }
Write-Host "מתקין Kraken 7.0.2 ב-WSL2 ($Distro), בסביבה נפרדת." -ForegroundColor Cyan
& wsl.exe -d $Distro -- bash "$WslRoot/scripts/install_kraken_wsl.sh" $WslRoot
if ($LASTEXITCODE -ne 0) { throw 'התקנת Kraken ב-WSL נכשלה. בדוק את ההודעה בטרמינל WSL.' }
$Status = & wsl.exe -d $Distro -- bash -lc "cat '$WslRoot/kraken_wsl_status.json'"
if ($LASTEXITCODE -eq 0 -and $Status) {
  $Obj = ($Status -join "`n") | ConvertFrom-Json
  $Obj | Add-Member -NotePropertyName distro -NotePropertyValue $Distro -Force
  $Obj | ConvertTo-Json -Depth 8 | Set-Content -Encoding UTF8 (Join-Path $Root 'kraken_wsl_status.json')
}
Write-Host 'התקנת סביבת Kraken הושלמה. משקולות R4d/A1/R3h אינן מופצות לציבור; אין שלב הורדה שלהן.' -ForegroundColor Green
