param(
    [ValidateSet("predict", "postmatch")]
    [string]$Mode
)

$ErrorActionPreference = "Continue"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv-deepseek-gateway\Scripts\python.exe"
$LogDir = Join-Path $ProjectRoot "data\scheduled_logs"
$Date = Get-Date -Format "yyyy-MM-dd"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location $ProjectRoot
$env:PYTHONIOENCODING = "utf-8"

if ($Mode -eq "predict") {
    $Log = Join-Path $LogDir "$Stamp-predict_today.log"
    & $Python "scripts\predict_today_matches.py" --date $Date --snapshot-stage auto --snapshot-trigger task_scheduler_window --pretty *> $Log
    exit $LASTEXITCODE
}

$Log = Join-Path $LogDir "$Stamp-postmatch.log"
& $Python "scripts\api_football_postmatch.py" --date $Date --timezone Asia/Shanghai --cache-hours 0 --pretty *> $Log
exit $LASTEXITCODE
