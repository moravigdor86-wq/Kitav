# KITAV Offline Bundle Builder
# Run once on the source PC that contains PYTHON_PACKAGES_COLLECTED_*.
# Downloads signed official CPython installers, repairs sdist packages into wheels,
# validates offline dependency resolution, and creates one ZIP bundle.
param([string]$CollectionRoot = "")
$ErrorActionPreference = "Stop"
$Desktop = [Environment]::GetFolderPath("Desktop")
if ([string]::IsNullOrWhiteSpace($CollectionRoot)) {
    $preferred = Join-Path $Desktop "PYTHON_PACKAGES_COLLECTED_20261224_091319"
    if (Test-Path $preferred) { $CollectionRoot = $preferred }
    else {
        $candidate = Get-ChildItem $Desktop -Directory -Filter "PYTHON_PACKAGES_COLLECTED_*" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
        if (-not $candidate) { throw "Could not find PYTHON_PACKAGES_COLLECTED_* on Desktop. Run with -CollectionRoot 'full path'." }
        $CollectionRoot = $candidate.FullName
    }
}
$CollectionRoot = (Resolve-Path -LiteralPath $CollectionRoot).Path
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Work = Join-Path $Desktop ("KITAV_BUNDLE_BUILD_" + $Stamp)
$Stage = Join-Path $Work "KITAV_PYTHON_OFFLINE_BUNDLE"
$Log = Join-Path $Work "BUILD_LOG.txt"
New-Item -ItemType Directory -Path $Stage -Force | Out-Null
Start-Transcript -Path $Log -Force | Out-Null
$ErrorActionPreference = "Stop"

function Get-SourcePython([string]$Version) {
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($py) {
        $p = & $py.Source "-$Version" -c "import sys;print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $p -and (Test-Path -LiteralPath "$p".Trim())) { return "$p".Trim() }
    }
    foreach ($cmdName in @("python.exe","python3.exe")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source) {
            $v = & $cmd.Source -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$v".Trim() -eq $Version) { return $cmd.Source }
        }
    }
    return $null
}
function Find-Wheelhouse([string]$Name) {
    $direct = Join-Path $CollectionRoot ("WHEELS_AND_ARCHIVES\" + $Name)
    if (Test-Path $direct -PathType Container) { return $direct }
    $hit = Get-ChildItem $CollectionRoot -Directory -Recurse -Filter $Name -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($hit) { return $hit.FullName }
    return $null
}
function Download-VerifiedInstaller([string]$Version,[string]$Url,[string]$OutDir) {
    $file = Join-Path $OutDir ("python-" + $Version + "-amd64.exe")
    if (-not (Test-Path $file)) {
        Write-Host "Downloading official Python $Version installer..."
        Invoke-WebRequest -Uri $Url -OutFile $file -UseBasicParsing
    }
    $sig = Get-AuthenticodeSignature -FilePath $file
    if ($sig.Status -ne "Valid") { throw "Authenticode signature invalid for $file : $($sig.Status)" }
    Write-Host "Verified signed installer: $file" -ForegroundColor Green
}
try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw "Only Windows x64 is supported." }
    $reqSource = Join-Path $CollectionRoot "REQUIREMENTS"
    if (-not (Test-Path $reqSource -PathType Container)) { throw "REQUIREMENTS folder not found under $CollectionRoot" }
    $wheelSource = Join-Path $CollectionRoot "WHEELS_AND_ARCHIVES"
    if (-not (Test-Path $wheelSource -PathType Container)) { throw "WHEELS_AND_ARCHIVES folder not found under $CollectionRoot" }

    foreach ($folder in @("INSTALLERS","REQUIREMENTS","WHEELS_AND_ARCHIVES\python313","WHEELS_AND_ARCHIVES\python314","WHEELS_AND_ARCHIVES\python315")) {
        New-Item -ItemType Directory -Path (Join-Path $Stage $folder) -Force | Out-Null
    }

    $installers = @(
        @{Version="3.13.17"; Url="https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe"},
        @{Version="3.14.11"; Url="https://www.python.org/ftp/python/3.14.11/python-3.14.11-amd64.exe"},
        @{Version="3.15.3"; Url="https://www.python.org/ftp/python/3.15.3/python-3.15.3-amd64.exe"}
    )
    foreach ($item in $installers) { Download-VerifiedInstaller $item.Version $item.Url (Join-Path $Stage "INSTALLERS") }

    $map = @(
        @{Version="3.13"; Req="requirements-python3.13.txt"; Wheel="python313"},
        @{Version="3.14"; Req="requirements-python3.14.txt"; Wheel="python314"},
        @{Version="3.15"; Req="requirements-python3.15.txt"; Wheel="python315"}
    )
    foreach ($item in $map) {
        $reqIn = Join-Path $reqSource $item.Req
        if (-not (Test-Path $reqIn)) { throw "Missing requirements file: $reqIn" }
        Copy-Item $reqIn (Join-Path $Stage ("REQUIREMENTS\" + $item.Req)) -Force
        $sourceWheel = Find-Wheelhouse $item.Wheel
        $destWheel = Join-Path $Stage ("WHEELS_AND_ARCHIVES\" + $item.Wheel)
        if ($sourceWheel) {
            Get-ChildItem $sourceWheel -File | ForEach-Object { Copy-Item $_.FullName $destWheel -Force }
        }
    }

    # Convert source archives into wheels on the source PC. This prevents target PCs
    # from needing compilers or build dependencies during offline installation.
    foreach ($item in $map) {
        $wheelDir = Join-Path $Stage ("WHEELS_AND_ARCHIVES\" + $item.Wheel)
        $archives = @(Get-ChildItem $wheelDir -File | Where-Object { $_.Name -match '\.(tar\.gz|tar\.bz2|zip)$' })
        if ($archives.Count -gt 0) {
            $python = Get-SourcePython $item.Version
            if (-not $python) { throw "Python $($item.Version) is needed to build source archives, but was not found on this PC." }
            foreach ($archive in $archives) {
                Write-Host "Building wheel from $($archive.Name) using Python $($item.Version)..."
                & $python -m pip wheel --disable-pip-version-check --no-deps --wheel-dir $wheelDir $archive.FullName
                if ($LASTEXITCODE -ne 0) { throw "Wheel build failed for $($archive.Name). See BUILD_LOG.txt." }
            }
        }
    }

    # Validate offline resolution against each source interpreter before packaging.
    foreach ($item in $map) {
        $req = Join-Path $Stage ("REQUIREMENTS\" + $item.Req)
        $active = @(Get-Content $req | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
        if ($active.Count -eq 0) { Write-Host "Python $($item.Version): requirements empty; no packages to resolve."; continue }
        $python = Get-SourcePython $item.Version
        if (-not $python) { throw "Source Python $($item.Version) not found for offline validation." }
        $wheel = Join-Path $Stage ("WHEELS_AND_ARCHIVES\" + $item.Wheel)
        $report = Join-Path $Work ("offline-preflight-" + ($item.Version -replace '\.','') + ".json")
        Write-Host "Validating Python $($item.Version) dependencies with no internet..."
        & $python -m pip install --disable-pip-version-check --dry-run --report $report --no-index --find-links $wheel -r $req
        if ($LASTEXITCODE -ne 0) { throw "Offline dependency validation failed for Python $($item.Version). Bundle was not finalized." }
    }

    $manifest = @{
        product="KITAV Python Offline Setup"
        architecture="Windows x64"
        created=(Get-Date).ToString("o")
        versions=@(
            @{version="3.13";installer="INSTALLERS\python-3.13.17-amd64.exe";requirements="REQUIREMENTS\requirements-python3.13.txt";wheelhouse="WHEELS_AND_ARCHIVES\python313"},
            @{version="3.14";installer="INSTALLERS\python-3.14.11-amd64.exe";requirements="REQUIREMENTS\requirements-python3.14.txt";wheelhouse="WHEELS_AND_ARCHIVES\python314"},
            @{version="3.15";installer="INSTALLERS\python-3.15.3-amd64.exe";requirements="REQUIREMENTS\requirements-python3.15.txt";wheelhouse="WHEELS_AND_ARCHIVES\python315"}
        )
    } | ConvertTo-Json -Depth 6
    Set-Content (Join-Path $Stage "BUNDLE_MANIFEST.json") $manifest -Encoding UTF8

    $start = '@echo off
chcp 65001 >nul
title KITAV Python Offline Setup
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0INSTALL_KITAV_OFFLINE.ps1"
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo Setup finished with errors. See INSTALL_LOG_* folders.
if "%RC%"=="0" echo Setup completed. See INSTALL_LOG_* for the report.
pause
exit /b %RC%
'
    Set-Content (Join-Path $Stage "START_HERE.cmd") $start -Encoding ASCII
    $readme = @'
KITAV PYTHON OFFLINE SETUP
=========================
For Windows 10/11 x64.

On the target computer:
1. Extract this ZIP to a normal folder.
2. Double-click START_HERE.cmd.
3. Wait for the final report in INSTALL_LOG_*.

The installer:
- Detects Python 3.13, 3.14 and 3.15 separately.
- Installs only a missing version, using a locally included signed Python installer.
- Never uninstalls or upgrades an existing Python installation.
- Creates isolated virtual environments under ENVIRONMENTS.
- Does not change global packages in existing Python installations.
- Installs packages only from the included local wheelhouses; no internet is used.
- Checks dependencies before installing them.
- Can be rerun; existing virtual environments are reused.

Applications should use the matching interpreter under:
ENVIRONMENTS\Python313\Scripts\python.exe
ENVIRONMENTS\Python314\Scripts\python.exe
ENVIRONMENTS\Python315\Scripts\python.exe

If a version reports FAILED, send the complete INSTALL_LOG_* folder.
'@
    Set-Content (Join-Path $Stage "README_HE.txt") $readme -Encoding UTF8

    $hashes = Get-ChildItem $Stage -File -Recurse | Get-FileHash -Algorithm SHA256
    $hashes | ForEach-Object { "{0}  {1}" -f $_.Hash,($_.Path.Substring($Stage.Length+1)) } |
        Set-Content (Join-Path $Stage "SHA256SUMS.txt") -Encoding UTF8

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = Join-Path $Desktop ("KITAV_PYTHON_OFFLINE_BUNDLE_" + $Stamp + ".zip")
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Write-Host "Creating final ZIP. This may take a while for large wheelhouses..."
    [System.IO.Compression.ZipFile]::CreateFromDirectory($Stage,$zip,[System.IO.Compression.CompressionLevel]::Optimal,$false)
    $zipInfo = Get-Item $zip
    Write-Host ""
    Write-Host "BUNDLE CREATED: $($zipInfo.FullName)" -ForegroundColor Green
    Write-Host ("ZIP SIZE: {0:N1} MB" -f ($zipInfo.Length/1MB))
    Write-Host "Next: transfer this single ZIP to the target PC and run START_HERE.cmd."
} catch {
    Write-Host "BUILD FAILED: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Log: $Log"
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
