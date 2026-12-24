# Install all configured Python versions. No uninstall or automatic package upgrades.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$manifestPath = Join-Path $root "SETUP_MANIFEST.json"
$logDir = Join-Path $root ("INSTALL_ALL_LOG_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
Start-Transcript -Path (Join-Path $logDir "install.log") -Force | Out-Null
$results = [System.Collections.Generic.List[object]]::new()

function Find-Python([string]$VersionPrefix) {
    $candidates = @()
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $exe = & $launcher.Source "-$VersionPrefix" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { $p="$exe".Trim(); if (Test-Path -LiteralPath $p) { $candidates += $p } }
    }
    foreach ($cmdName in @("python.exe","python3.exe")) {
        $cmd=Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source) { $candidates += $cmd.Source }
    }
    foreach ($regRoot in @("HKCU:\Software\Python\PythonCore","HKLM:\Software\Python\PythonCore","HKLM:\Software\WOW6432Node\Python\PythonCore")) {
        if (Test-Path $regRoot) {
            Get-ChildItem $regRoot -ErrorAction SilentlyContinue | ForEach-Object {
                $key=Join-Path $_.PSPath "InstallPath"
                if (Test-Path $key) {
                    $p=Get-ItemProperty $key -ErrorAction SilentlyContinue
                    if ($p.ExecutablePath) { $candidates += $p.ExecutablePath }
                    elseif ($p.'(default)') { $candidates += (Join-Path $p.'(default)' "python.exe") }
                }
            }
        }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $candidate)) { continue }
        try {
            $v=& $candidate -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$v".Trim() -eq $VersionPrefix) { return $candidate }
        } catch {}
    }
    return $null
}

try {
    if (-not (Test-Path -LiteralPath $manifestPath)) { throw "Missing SETUP_MANIFEST.json. Copy and configure SETUP_MANIFEST.example.json first." }
    $manifest=Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $versions=@($manifest.versions)
    if ($versions.Count -eq 0) { throw "Manifest must contain a versions array." }

    foreach ($item in $versions) {
        $version=[string]$item.version
        $pythonExe=$null
        try {
            if ($version -notmatch '^\d+\.\d+$') { throw "Invalid version: $version" }
            Write-Host ""; Write-Host "===== Python $version =====" -ForegroundColor Cyan
            $pythonExe=Find-Python $version
            $status="Already installed"
            if ($pythonExe) {
                Write-Host "Already installed: $pythonExe" -ForegroundColor Green
            } else {
                $pattern=[string]$item.installer_pattern
                if (-not $pattern) { throw "No installer_pattern configured." }
                $matches=@(Get-ChildItem -Path (Join-Path $root $pattern) -File -ErrorAction SilentlyContinue)
                if ($matches.Count -ne 1) { throw "Expected exactly one local installer for pattern '$pattern'; found $($matches.Count)." }
                $installer=$matches[0]
                $sig=Get-AuthenticodeSignature -FilePath $installer.FullName
                if ($sig.Status -ne "Valid") { throw "Installer signature invalid ($($sig.Status)); refusing to run." }
                $answer=Read-Host "Install Python $version? Type YES"
                if ($answer -cne "YES") { throw "Skipped by user." }
                $proc=Start-Process -FilePath $installer.FullName -ArgumentList @("/quiet","InstallAllUsers=0","PrependPath=0","Include_launcher=1","Include_test=0") -Wait -PassThru
                if ($proc.ExitCode -notin @(0,3010)) { throw "Installer exit code $($proc.ExitCode)." }
                $pythonExe=Find-Python $version
                if (-not $pythonExe) { throw "Installer completed but Python was not detected." }
                $status="Installed"
                Write-Host "Installed and verified: $pythonExe" -ForegroundColor Green
            }

            & $pythonExe -m pip --version
            if ($LASTEXITCODE -ne 0) {
                & $pythonExe -m ensurepip --upgrade
                if ($LASTEXITCODE -ne 0) { throw "pip initialization failed." }
            }
            $reqRel=[string]$item.requirements_file
            if ($reqRel) {
                $reqPath=Join-Path $root $reqRel
                if (-not (Test-Path -LiteralPath $reqPath)) { throw "Requirements file missing: $reqPath" }
                $requested=@(Get-Content -LiteralPath $reqPath | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
                if ($requested.Count -gt 0) {
                    $wheelhouse=Join-Path $root ([string]$item.wheelhouse)
                    if (-not (Test-Path -LiteralPath $wheelhouse -PathType Container)) { throw "Wheelhouse missing: $wheelhouse" }
                    $dryReport=Join-Path $logDir ("pip-dry-run-"+($version -replace '\.','_')+".json")
                    & $pythonExe -m pip install --dry-run --report $dryReport --no-index --find-links $wheelhouse -r $reqPath
                    if ($LASTEXITCODE -ne 0) { throw "Offline preflight failed; no packages installed for this version." }
                    Get-Content -LiteralPath $reqPath
                    $answer=Read-Host "Preflight passed. Install listed packages for Python $version? Type YES"
                    if ($answer -cne "YES") { throw "Package installation skipped by user." }
                    & $pythonExe -m pip install --no-index --find-links $wheelhouse -r $reqPath
                    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
                    & $pythonExe -m pip check
                    if ($LASTEXITCODE -ne 0) { Write-Warning "pip check found dependency issues." }
                    $status="$status; packages installed"
                } else { Write-Host "No packages requested for $version." }
            } else { Write-Host "No requirements file configured for $version." }
            & $pythonExe -m pip freeze | Out-File (Join-Path $logDir ("pip-freeze-"+($version -replace '\.','_')+".txt")) -Encoding utf8
            $results.Add([pscustomobject]@{Version=$version;Status=$status;Executable=$pythonExe;Error=""})
        } catch {
            Write-Warning "Python $version : $($_.Exception.Message)"
            $results.Add([pscustomobject]@{Version=$version;Status="Failed or skipped";Executable=$pythonExe;Error=$_.Exception.Message})
        }
    }
    $results | Export-Csv (Join-Path $logDir "INSTALL_RESULTS.csv") -NoTypeInformation -Encoding UTF8
    $results | Format-Table -AutoSize | Out-String -Width 300 | Out-File (Join-Path $logDir "INSTALL_RESULTS.txt") -Encoding UTF8
    Write-Host "Finished. Results: $logDir" -ForegroundColor Green
} catch { Write-Host "STOP: $($_.Exception.Message)" -ForegroundColor Red }
finally { Stop-Transcript | Out-Null }
