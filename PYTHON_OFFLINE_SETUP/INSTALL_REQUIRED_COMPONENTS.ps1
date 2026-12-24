# Python Setup - Stage 2
# Installs only items explicitly configured in SETUP_MANIFEST.json.
# Offline-first. Does not uninstall or upgrade existing packages automatically.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$manifestPath = Join-Path $root "SETUP_MANIFEST.json"
$logDir = Join-Path $root ("INSTALL_LOG_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$log = Join-Path $logDir "install.log"
Start-Transcript -Path $log -Force | Out-Null

function Write-Step([string]$Message) { Write-Host ""; Write-Host "=== $Message ===" -ForegroundColor Cyan }
function Find-Python([string]$VersionPrefix) {
    $candidates = @()
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $minor = ($VersionPrefix -split '\.')[0..1] -join '.'
        $exe = & $launcher.Source "-$minor" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) {
            $exePath = "$exe".Trim()
            if (Test-Path -LiteralPath $exePath) { $candidates += $exePath }
        }
    }
    foreach ($cmdName in @("python.exe","python3.exe")) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source) { $candidates += $cmd.Source }
    }
    # Also inspect standard PythonCore registry entries to avoid reinstalling an
    # interpreter that exists but is not registered with the launcher or PATH.
    $registryRoots = @("HKCU:\Software\Python\PythonCore","HKLM:\Software\Python\PythonCore","HKLM:\Software\WOW6432Node\Python\PythonCore")
    foreach ($regRoot in $registryRoots) {
        if (Test-Path $regRoot) {
            Get-ChildItem $regRoot -ErrorAction SilentlyContinue | ForEach-Object {
                $installKey = Join-Path $_.PSPath "InstallPath"
                if (Test-Path $installKey) {
                    $props = Get-ItemProperty $installKey -ErrorAction SilentlyContinue
                    if ($props.ExecutablePath) { $candidates += $props.ExecutablePath }
                    elseif ($props.'(default)') { $candidates += (Join-Path $props.'(default)' "python.exe") }
                }
            }
        }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        try {
            $v = & $candidate -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$v".Trim() -eq $VersionPrefix) { return $candidate }
        } catch {}
    }
    return $null
}

try {
    if (-not (Test-Path -LiteralPath $manifestPath)) {
        throw "SETUP_MANIFEST.json is missing. Copy SETUP_MANIFEST.example.json and configure it first."
    }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if (-not $manifest.python -or -not $manifest.python.version) {
        throw "Manifest must specify python.version, for example 3.13."
    }
    $version = [string]$manifest.python.version
    if ($version -notmatch '^\d+\.\d+$') { throw "Use a major.minor Python version such as 3.13." }

    Write-Step "Checking Python $version"
    $pythonExe = Find-Python $version
    if (-not $pythonExe) {
        $pattern = [string]$manifest.python.installer_pattern
        if ([string]::IsNullOrWhiteSpace($pattern)) {
            throw "Python $version is missing and no installer_pattern is configured. No changes made."
        }
        $installer = Get-ChildItem -Path (Join-Path $root $pattern) -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $installer) {
            throw "Python $version is missing. No matching offline installer found: $pattern. No changes made."
        }
        $sig = Get-AuthenticodeSignature -FilePath $installer.FullName
        if ($sig.Status -ne "Valid") {
            throw "Installer signature is not Valid ($($sig.Status)). Refusing to run: $($installer.Name)"
        }
        Write-Host "Found signed installer: $($installer.FullName)"
        $answer = Read-Host "Install Python $version for this Windows user now? Type YES"
        if ($answer -cne "YES") { throw "Cancelled by user. No installation performed." }
        $args = @("/quiet","InstallAllUsers=0","PrependPath=0","Include_launcher=1","Include_test=0")
        $proc = Start-Process -FilePath $installer.FullName -ArgumentList $args -Wait -PassThru
        if ($proc.ExitCode -notin @(0,3010)) { throw "Python installer exited with code $($proc.ExitCode)." }
        $pythonExe = Find-Python $version
        if (-not $pythonExe) { throw "Installer finished, but Python $version was not detected afterward." }
        Write-Host "Python installed and verified: $pythonExe" -ForegroundColor Green
    } else {
        Write-Host "Python already present: $pythonExe (will not reinstall)" -ForegroundColor Green
    }

    Write-Step "Checking pip"
    & $pythonExe -m pip --version
    if ($LASTEXITCODE -ne 0) {
        & $pythonExe -m ensurepip --upgrade
        if ($LASTEXITCODE -ne 0) { throw "Could not initialize pip for $pythonExe" }
    }

    $requirements = [string]$manifest.python.requirements_file
    if ([string]::IsNullOrWhiteSpace($requirements)) {
        Write-Host "No requirements_file configured. Python check/install completed; no packages requested."
    } else {
        $requirementsPath = Join-Path $root $requirements
        if (-not (Test-Path -LiteralPath $requirementsPath)) { throw "Requirements file not found: $requirementsPath" }
        $activeRequirements = @(Get-Content -LiteralPath $requirementsPath | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
        if ($activeRequirements.Count -eq 0) {
            Write-Host "Requirements file is empty or contains comments only. No packages requested."
        } else {
        $wheelhouse = Join-Path $root ([string]$manifest.python.wheelhouse)
        if (-not (Test-Path -LiteralPath $wheelhouse -PathType Container)) { throw "Wheelhouse folder not found: $wheelhouse" }

        Write-Step "Offline compatibility preflight"
        $reportPath = Join-Path $logDir "pip-dry-run-report.json"
        & $pythonExe -m pip install --dry-run --report $reportPath --no-index --find-links $wheelhouse -r $requirementsPath
        if ($LASTEXITCODE -ne 0) {
            throw "Offline preflight failed. Missing/incompatible wheels or dependencies. Nothing from requirements was installed."
        }

        Write-Host "Preflight passed. Requested packages:"
        Get-Content -LiteralPath $requirementsPath
        $answer = Read-Host "Install these packages offline? Type YES"
        if ($answer -cne "YES") { throw "Package installation cancelled. Python itself may already have been installed." }

        & $pythonExe -m pip install --no-index --find-links $wheelhouse -r $requirementsPath
        if ($LASTEXITCODE -ne 0) { throw "pip install failed. See transcript." }
        & $pythonExe -m pip check
        if ($LASTEXITCODE -ne 0) { Write-Warning "pip check reports dependency conflicts; inspect output." }
        }
    }

    Write-Step "Result"
    & $pythonExe -c "import sys; print('Python:',sys.version); print('Executable:',sys.executable)"
    & $pythonExe -m pip freeze | Out-File (Join-Path $logDir "pip-freeze-after.txt") -Encoding utf8
    Write-Host "Completed. Log folder: $logDir" -ForegroundColor Green
}
catch {
    Write-Host ""; Write-Host "STOP: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "See log: $log"
}
finally {
    Stop-Transcript | Out-Null
}
