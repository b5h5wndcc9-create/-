param(
    [string]$Key
)

$ErrorActionPreference = "Stop"

if (-not $Key) {
    $secure = Read-Host "Paste your API-Football Key" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $Key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
}

if (-not $Key -or $Key.Trim().Length -lt 10) {
    Write-Error "API-Football Key looks empty or too short. Nothing was changed."
    exit 1
}

[Environment]::SetEnvironmentVariable("API_FOOTBALL_KEY", $Key.Trim(), "User")
$env:API_FOOTBALL_KEY = $Key.Trim()

Write-Host "API_FOOTBALL_KEY has been saved to your Windows user environment."
Write-Host "Current PowerShell session can use it now. New terminals will also see it after reopening."

$python = "C:\Users\DINGYAXIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$projectScript = "C:\Users\DINGYAXIN\Documents\New project\scripts\predict_today_matches.py"

if ((Test-Path $python) -and (Test-Path $projectScript)) {
    Write-Host ""
    Write-Host "Quick check:"
    & $python -c "import os; print('API-Football key loaded:', bool(os.getenv('API_FOOTBALL_KEY')))"
    Write-Host ""
    Write-Host "Try a live fixture check:"
    Write-Host "& `"$python`" `"$projectScript`" --source api-football --limit 3 --pretty"
}
