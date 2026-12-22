param([Parameter(Mandatory=$true)][string]$Image,[Parameter(Mandatory=$true)][string]$Output)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$StatusPath = Join-Path $Root 'kraken_wsl_status.json'
if (-not (Test-Path $StatusPath)) { throw 'סביבת Kraken ב-WSL עדיין לא הותקנה.' }
$Status = Get-Content $StatusPath -Raw | ConvertFrom-Json
if ($Status.status -ne 'ready' -or -not $Status.distro) { throw 'קובץ מצב WSL אינו מסמן סביבה מוכנה.' }
$Distro = [string]$Status.distro
$WslRoot = (& wsl.exe -d $Distro -- wslpath -a $Root).Trim()
$WslImage = (& wsl.exe -d $Distro -- wslpath -a $Image).Trim()
$WslOutput = (& wsl.exe -d $Distro -- wslpath -a $Output).Trim()
if ($LASTEXITCODE -ne 0) { throw 'המרת נתיבים ל-WSL נכשלה.' }
$WslModels = "$WslRoot/models/r4d"
$WslManifest = "$WslRoot/kitav_engine/archival_models.json"
& wsl.exe -d $Distro -- bash "$WslRoot/scripts/run_r4d_pipeline_wsl.sh" $WslImage $WslOutput $WslModels $WslManifest
if ($LASTEXITCODE -ne 0) { throw 'הרצת R4d ב-WSL נכשלה. בדוק stderr.log בתיקיית התוצאות.' }
