# xDegree Motion Studio - Windows dev setup (Phase 1: Python vision prototype)
# Usage (from the repo root, in PowerShell):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Python 3.12
param(
    [string]$Python = "3.12"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "== xDegree Motion Studio setup ==" -ForegroundColor Cyan
try { $pyver = & py "-$Python" --version } catch { $pyver = $null }
if (-not $pyver) {
    Write-Host "Python $Python (64-bit) not found via the 'py' launcher." -ForegroundColor Red
    Write-Host "Install it from https://www.python.org/downloads/windows/ (tick 'Add python.exe to PATH'), then re-run."
    exit 1
}
Write-Host "Using $pyver"

if (-not (Test-Path ".venv")) {
    & py "-$Python" -m venv .venv
}
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r vision\requirements-dev.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "Dependency install failed. If a pinned version has no wheel for Python $Python on Windows," -ForegroundColor Red
    Write-Host "report the error output - the pins in vision\requirements.txt were tested on Linux only."
    exit 1
}
& $VenvPy -m pip install -e vision

$model = "vision\models\pose_landmarker_full.task"
if (-not (Test-Path $model)) {
    Write-Host ""
    Write-Host "Pose model missing: $model" -ForegroundColor Yellow
    Write-Host "Download pose_landmarker_full.task from the MediaPipe Pose Landmarker page (see vision\models\README.md)"
    Write-Host "and save it to vision\models\. The app never downloads models by itself."
}
Write-Host ""
Write-Host "Setup complete. Next:" -ForegroundColor Green
Write-Host "  scripts\run_dev.ps1 -Test                       # run the test suite"
Write-Host "  scripts\run_dev.ps1 --list-cameras              # find your webcam index"
Write-Host "  scripts\run_dev.ps1 --camera 0 --record sessions"
