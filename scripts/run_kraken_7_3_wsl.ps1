param(
  [Parameter(Mandatory=$true)][string]$Manifest,
  [Parameter(Mandatory=$true)][string]$Output,
  [string]$Distro = ''
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$StatusPath = Join-Path $Root 'kraken_7_3_status.json'
if (-not (Test-Path $StatusPath)) {
  throw 'Kraken 7.3 לא הותקן. הפעל תחילה scripts/install_kraken_7_3_wsl.ps1.'
}
$Status = Get-Content $StatusPath -Raw | ConvertFrom-Json
if ($Status.status -ne 'ready') { throw 'סטטוס סביבת Kraken 7.3 אינו ready.' }
if (-not $Distro) { $Distro = [string]$Status.distro }
if (-not $Distro) {
  $lines = @(& wsl.exe --list --verbose 2>$null | ForEach-Object { ($_ -replace [char]0,'').Trim() } | Where-Object { $_ })
  foreach ($line in $lines) {
    if ($line -match '^\*?\s*([^\s]+).*\s2\s*$') { $Distro = $Matches[1]; break }
  }
}
if (-not $Distro) { throw 'לא נמצאה הפצת WSL2 עם סביבת Kraken 7.3.' }
$WslRoot = (& wsl.exe -d $Distro -- wslpath -a $Root).Trim()
$WslManifest = (& wsl.exe -d $Distro -- wslpath -a (Resolve-Path -LiteralPath $Manifest).Path).Trim()
$OutputFull = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Force -Path $OutputFull | Out-Null
$WslOutput = (& wsl.exe -d $Distro -- wslpath -a $OutputFull).Trim()
if ($LASTEXITCODE -ne 0 -or -not $WslRoot -or -not $WslManifest -or -not $WslOutput) {
  throw 'לא ניתן להמיר את נתיבי קובצי ההרצה ל-WSL.'
}
$WslWorker = "$WslRoot/engines/kraken_73_worker.py"
$WslVenv = '$HOME/.venvs/kitav-kraken-7_3'
$Command = 'cd "' + $WslRoot + '" && source "' + $WslVenv + '/bin/activate" && python "' + $WslWorker + '" --manifest "' + $WslManifest + '" --output "' + $WslOutput + '" --root "' + $WslRoot + '"'
& wsl.exe -d $Distro -- bash -lc $Command
if ($LASTEXITCODE -ne 0) { throw "הרצת Kraken 7.3 נכשלה בקוד $LASTEXITCODE. בדוק את worker_result.json ואת stderr." }
