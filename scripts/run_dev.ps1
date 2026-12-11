# Runs the Phase 1 vision prototype (or the tests) from the repo's virtual environment.
# Examples:
#   scripts\run_dev.ps1 -Test
#   scripts\run_dev.ps1 --list-cameras
#   scripts\run_dev.ps1 --camera 0 --backend msmf --record sessions
#   scripts\run_dev.ps1 --video C:\clips\walk.mp4 --record sessions
#   scripts\run_dev.ps1 --video C:\clips\walk.mp4 --estimator synthetic   # no model needed (test data only)
param(
    [switch]$Test,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Host "Virtual environment not found. Run scripts\setup_windows.ps1 first." -ForegroundColor Red
    exit 1
}
if ($Test) {
    Push-Location (Join-Path $Root "vision")
    & $VenvPy -m pytest -v
    $code = $LASTEXITCODE
    Pop-Location
    exit $code
}
& $VenvPy -m xdms_vision.prototype @Rest
exit $LASTEXITCODE
