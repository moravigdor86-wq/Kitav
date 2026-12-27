# Compatibility wrapper for older launchers.
# Compatibility notice only: R4d/A1/R3h model weights are unpublished/private and cannot be downloaded publicly.
$ErrorActionPreference = 'Stop'
$Script = Join-Path $PSScriptRoot 'download_r4d_models_wsl.ps1'
if (-not (Test-Path -LiteralPath $Script)) {
    throw "WSL model downloader is missing: $Script"
}
& $Script
if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) {
    throw 'המודלים אינם זמינים להורדה ציבורית; לא בוצעה הורדה.'
}
