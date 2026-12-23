param([string]$Distro = '')
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$WslExe = Get-Command 'wsl.exe' -ErrorAction SilentlyContinue
if (-not $WslExe) { throw 'WSL אינו מותקן. התקן WSL2 עם Ubuntu 24.04 לפני הפעלת Kraken 7.3.' }
if (-not $Distro) {
  $lines = @(& wsl.exe --list --verbose 2>$null | ForEach-Object { ($_ -replace [char]0,'').Trim() } | Where-Object { $_ })
  foreach ($line in $lines) {
    if ($line -match '^\*?\s*([^\s]+).*\s2\s*$') { $Distro = $Matches[1]; break }
  }
}
if (-not $Distro) {
  throw 'לא נמצאה הפצת WSL2. פתח PowerShell כמנהל והריץ: wsl --install -d Ubuntu-24.04. לאחר ההתקנה והפעלה מחדש, הפעל שוב.'
}
$WslRoot = (& wsl.exe -d $Distro -- wslpath -a $Root).Trim()
if ($LASTEXITCODE -ne 0 -or -not $WslRoot) { throw "לא ניתן להמיר את נתיב המעבדה ל-WSL: $Root" }
Write-Host "מתקין Kraken 7.3 בסביבה נפרדת, ללא שינוי במסלול R4D הישן." -ForegroundColor Cyan
& wsl.exe -d $Distro -- bash "$WslRoot/scripts/install_kraken_7_3_wsl.sh" $WslRoot
if ($LASTEXITCODE -ne 0) { throw 'התקנת Kraken 7.3 או בדיקת המודלים נכשלה. בדוק את הודעת השגיאה בטרמינל WSL.' }
$StatusPath = Join-Path $Root 'kraken_7_3_status.json'
if (Test-Path $StatusPath) {
  $Obj = Get-Content $StatusPath -Raw | ConvertFrom-Json
  $Obj | Add-Member -NotePropertyName distro -NotePropertyValue $Distro -Force
  $Json = $Obj | ConvertTo-Json -Depth 8
  $Utf8NoBom = New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false
  [System.IO.File]::WriteAllText($StatusPath, $Json, $Utf8NoBom)
}
Write-Host 'Kraken 7.3 + BLLA + PP-OCRv6 נבדקו על תמונות סינתטיות בלבד.' -ForegroundColor Green
