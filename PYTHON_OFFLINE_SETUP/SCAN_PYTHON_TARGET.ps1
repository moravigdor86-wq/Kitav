# Python Target Computer Scanner
# Read-only: does not install, remove, or modify Python or packages.
$ErrorActionPreference = "Continue"
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outDir = Join-Path $PSScriptRoot ("PYTHON_TARGET_REPORT_" + $stamp)
New-Item -ItemType Directory -Path $outDir -Force | Out-Null
$report = [System.Collections.Generic.List[object]]::new()
$seen = @{}

function Add-PythonCandidate([string]$Path, [string]$Source) {
    if ([string]::IsNullOrWhiteSpace($Path)) { return }
    $expanded = [Environment]::ExpandEnvironmentVariables($Path.Trim('"'))
    if (-not (Test-Path -LiteralPath $expanded -PathType Leaf)) { return }
    try { $full = (Resolve-Path -LiteralPath $expanded).Path } catch { $full = $expanded }
    $key = $full.ToLowerInvariant()
    if ($seen.ContainsKey($key)) { return }
    $seen[$key] = $true
    try {
        $raw = & $full -c "import sys,struct,platform; print('|'.join([sys.version.split()[0],str(struct.calcsize('P')*8),platform.machine(),sys.executable]))" 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $raw) { return }
        $parts = "$raw".Trim().Split('|')
        if ($parts.Count -lt 4) { return }
        $pip = & $full -m pip --version 2>&1
        $pipText = ($pip | Out-String).Trim()
        $report.Add([pscustomobject]@{
            Version = $parts[0]
            Bits = $parts[1]
            Machine = $parts[2]
            Executable = $parts[3]
            FoundBy = $Source
            Pip = $pipText
        })
        $safe = ($parts[0] -replace '[^0-9.]','_') + "_" + ($parts[1]) + "bit"
        $freeze = & $full -m pip freeze 2>&1
        $freeze | Out-File -LiteralPath (Join-Path $outDir ("pip_freeze_" + $safe + ".txt")) -Encoding utf8
    } catch {
        Add-Content -LiteralPath (Join-Path $outDir "scan_errors.txt") -Value ("$full : " + $_.Exception.Message)
    }
}

Write-Progress -Activity "Scanning Python installations" -Status "Checking Python launcher" -PercentComplete 10
$py = Get-Command py.exe -ErrorAction SilentlyContinue
if ($py) {
    $launcher = & $py.Source -0p 2>&1
    $launcher | Out-File (Join-Path $outDir "py_launcher_versions.txt") -Encoding utf8
    foreach ($line in $launcher) {
        if ("$line" -match '([A-Za-z]:\\.*?python(?:w)?\.exe)\s*$') {
            Add-PythonCandidate $Matches[1] "py -0p"
        }
    }
}

Write-Progress -Activity "Scanning Python installations" -Status "Checking PATH" -PercentComplete 35
foreach ($cmdName in @("python.exe","python3.exe")) {
    $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { Add-PythonCandidate $cmd.Source "PATH:$cmdName" }
}

Write-Progress -Activity "Scanning Python installations" -Status "Checking registry locations" -PercentComplete 60
$registryRoots = @(
    "HKCU:\Software\Python\PythonCore",
    "HKLM:\Software\Python\PythonCore",
    "HKLM:\Software\WOW6432Node\Python\PythonCore"
)
foreach ($root in $registryRoots) {
    if (Test-Path $root) {
        Get-ChildItem $root -ErrorAction SilentlyContinue | ForEach-Object {
            $installKey = Join-Path $_.PSPath "InstallPath"
            if (Test-Path $installKey) {
                $props = Get-ItemProperty $installKey -ErrorAction SilentlyContinue
                if ($props.ExecutablePath) { Add-PythonCandidate $props.ExecutablePath "Registry:$($_.PSChildName)" }
                elseif ($props.'(default)') { Add-PythonCandidate (Join-Path $props.'(default)' "python.exe") "Registry:$($_.PSChildName)" }
            }
        }
    }
}

Write-Progress -Activity "Scanning Python installations" -Status "Writing reports" -PercentComplete 85
$report | Sort-Object Version,Executable | Export-Csv (Join-Path $outDir "python_installations.csv") -NoTypeInformation -Encoding utf8
$report | Format-Table Version,Bits,Machine,Executable,FoundBy -AutoSize | Out-String -Width 300 |
    Out-File (Join-Path $outDir "python_installations.txt") -Encoding utf8

$wheelRoots = @(
    (Join-Path $PSScriptRoot "WHEELS_AND_ARCHIVES"),
    (Join-Path (Split-Path $PSScriptRoot -Parent) "WHEELS_AND_ARCHIVES")
) | Select-Object -Unique
$wheelFiles = foreach ($root in $wheelRoots) {
    if (Test-Path $root) { Get-ChildItem $root -Filter *.whl -File -Recurse -ErrorAction SilentlyContinue }
}
if ($wheelFiles) {
    $wheelFiles | Select-Object FullName,Length,LastWriteTime | Export-Csv (Join-Path $outDir "available_wheels.csv") -NoTypeInformation -Encoding utf8
} else {
    "No .whl files found in the expected WHEELS_AND_ARCHIVES folders." |
        Out-File (Join-Path $outDir "available_wheels.txt") -Encoding utf8
}

@"
Python target scan
Date: $(Get-Date -Format o)
Computer: $env:COMPUTERNAME
User: $env:USERNAME
Detected interpreters: $($report.Count)
Read-only scan. No installation or system changes were performed.
Reports: $outDir
"@ | Out-File (Join-Path $outDir "SUMMARY.txt") -Encoding utf8

Write-Progress -Activity "Scanning Python installations" -Completed
Write-Host ""
Write-Host "Scan complete. Detected interpreters: $($report.Count)" -ForegroundColor Green
Write-Host "Report folder: $outDir"
Write-Host "No Python installations or packages were changed."
Start-Process explorer.exe -ArgumentList $outDir
