# KITAV Offline Python Installer
# Installs missing CPython versions and creates isolated environments.
# Existing Python installations and their global packages are not modified.
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$LogDir = Join-Path $Root ("INSTALL_LOG_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
Start-Transcript -Path (Join-Path $LogDir "install.log") -Force | Out-Null
$Rows = [System.Collections.Generic.List[object]]::new()

function Find-Python([string]$Version) {
    $found = [System.Collections.Generic.List[string]]::new()
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($py) {
        try {
            $p = & $py.Source "-$Version" -c "import sys;print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $p) { $found.Add("$p".Trim()) }
        } catch {}
        try {
            $lines = & $py.Source -0p 2>$null
            foreach ($line in $lines) {
                if ("$line" -match '([A-Za-z]:\\.*?python(?:w)?\.exe)\s*$') { $found.Add($Matches[1]) }
            }
        } catch {}
    }
    foreach ($n in @("python.exe","python3.exe")) {
        $c = Get-Command $n -ErrorAction SilentlyContinue
        if ($c -and $c.Source) { $found.Add($c.Source) }
    }
    foreach ($rk in @("HKCU:\Software\Python\PythonCore","HKLM:\Software\Python\PythonCore","HKLM:\Software\WOW6432Node\Python\PythonCore")) {
        if (Test-Path $rk) {
            foreach ($k in (Get-ChildItem $rk -ErrorAction SilentlyContinue)) {
                $ip = Join-Path $k.PSPath "InstallPath"
                if (Test-Path $ip) {
                    $v = Get-ItemProperty $ip -ErrorAction SilentlyContinue
                    if ($v.ExecutablePath) { $found.Add($v.ExecutablePath) }
                    elseif ($v.'(default)') { $found.Add((Join-Path $v.'(default)' "python.exe")) }
                }
            }
        }
    }
    foreach ($candidate in ($found | Select-Object -Unique)) {
        if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
        try {
            $actual = & $candidate -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$actual".Trim() -eq $Version) { return $candidate }
        } catch {}
    }
    return $null
}

try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw "This bundle supports Windows x64 only." }
    $manifestPath = Join-Path $Root "BUNDLE_MANIFEST.json"
    if (-not (Test-Path $manifestPath)) { throw "BUNDLE_MANIFEST.json is missing." }
    $manifest = Get-Content $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $items = @($manifest.versions)
    if ($items.Count -ne 3) { throw "Manifest must contain exactly the three configured Python versions." }
    $total = $items.Count
    $index = 0
    foreach ($item in $items) {
        $index++
        $version = [string]$item.version
        $exe = $null
        $status = "FAILED"
        try {
            Write-Progress -Activity "KITAV Python setup" -Status "Checking Python $version ($index/$total)" -PercentComplete ([int](($index-1)/$total*100))
            Write-Host ""
            Write-Host "===== Python $version =====" -ForegroundColor Cyan
            $exe = Find-Python $version
            if ($exe) {
                Write-Host "Found existing Python $version : $exe" -ForegroundColor Green
                $status = "Existing interpreter"
            } else {
                $pattern = [string]$item.installer
                $installerFiles = @(Get-ChildItem (Join-Path $Root $pattern) -File -ErrorAction SilentlyContinue)
                if ($installerFiles.Count -ne 1) { throw "Expected one local installer for $version; found $($installerFiles.Count)." }
                $sig = Get-AuthenticodeSignature -FilePath $installerFiles[0].FullName
                if ($sig.Status -ne "Valid") { throw "Installer signature check failed: $($sig.Status)." }
                Write-Host "Installing missing Python $version..." -ForegroundColor Yellow
                $proc = Start-Process -FilePath $installerFiles[0].FullName -ArgumentList @("/quiet","InstallAllUsers=0","PrependPath=0","Include_launcher=1","Include_test=0") -Wait -PassThru
                if ($proc.ExitCode -notin @(0,3010)) { throw "Python installer exit code: $($proc.ExitCode)." }
                $exe = Find-Python $version
                if (-not $exe) { throw "Installer finished, but Python $version could not be detected." }
                $status = "Python installed"
            }

            & $exe -m pip --version 2>$null | Out-Host
            if ($LASTEXITCODE -ne 0) {
                & $exe -m ensurepip --upgrade
                if ($LASTEXITCODE -ne 0) { throw "pip could not be initialized for Python $version." }
            }

            $envPath = Join-Path $Root ("ENVIRONMENTS\Python" + ($version -replace '\.',''))
            $envPython = Join-Path $envPath "Scripts\python.exe"
            if (-not (Test-Path $envPython)) {
                New-Item -ItemType Directory -Path (Split-Path $envPath -Parent) -Force | Out-Null
                & $exe -m venv $envPath
                if ($LASTEXITCODE -ne 0 -or -not (Test-Path $envPython)) { throw "Could not create isolated environment: $envPath" }
            } else {
                Write-Host "Resuming existing environment: $envPath" -ForegroundColor DarkCyan
            }

            $req = Join-Path $Root ([string]$item.requirements)
            $wheel = Join-Path $Root ([string]$item.wheelhouse)
            if (-not (Test-Path $req)) { throw "Requirements file missing: $req" }
            $active = @(Get-Content $req | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
            if ($active.Count -gt 0) {
                if (-not (Test-Path $wheel -PathType Container)) { throw "Wheelhouse missing: $wheel" }
                $report = Join-Path $LogDir ("preflight-" + ($version -replace '\.','') + ".json")
                Write-Host "Checking all dependencies offline before installing..."
                & $envPython -m pip install --disable-pip-version-check --dry-run --report $report --no-index --find-links $wheel -r $req
                if ($LASTEXITCODE -ne 0) { throw "Offline preflight failed. No requirements were installed for Python $version." }
                & $envPython -m pip install --disable-pip-version-check --no-index --find-links $wheel -r $req
                if ($LASTEXITCODE -ne 0) { throw "Offline package installation failed for Python $version." }
                & $envPython -m pip check
                if ($LASTEXITCODE -ne 0) { throw "pip check found dependency conflicts in Python $version environment." }
                $status += "; packages installed"
            } else {
                Write-Host "No package requirements recorded for Python $version; clean isolated environment is ready."
                $status += "; no package requirements"
            }
            & $envPython -c "import sys;print('Environment:',sys.executable);print('Version:',sys.version)"
            & $envPython -m pip freeze | Out-File (Join-Path $LogDir ("freeze-" + ($version -replace '\.','') + ".txt")) -Encoding utf8
            $Rows.Add([pscustomobject]@{Version=$version;Status=$status;BasePython=$exe;Environment=$envPath;Error=""})
        } catch {
            $msg = $_.Exception.Message
            Write-Host "FAILED Python $version : $msg" -ForegroundColor Red
            $Rows.Add([pscustomobject]@{Version=$version;Status="FAILED";BasePython=$exe;Environment="";Error=$msg})
        }
    }
    $Rows | Export-Csv (Join-Path $LogDir "RESULTS.csv") -NoTypeInformation -Encoding UTF8
    $Rows | Format-Table -AutoSize | Out-String -Width 300 | Out-File (Join-Path $LogDir "RESULTS.txt") -Encoding UTF8
    Write-Progress -Activity "KITAV Python setup" -Completed
    Write-Host ""
    Write-Host "Finished. Report: $LogDir" -ForegroundColor Green
    if (@($Rows | Where-Object Status -eq "FAILED").Count -gt 0) { exit 2 }
} catch {
    Write-Host "STOP: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    Stop-Transcript | Out-Null
}
