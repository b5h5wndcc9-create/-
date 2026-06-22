param(
    [string]$Key
)

$ErrorActionPreference = "Stop"

if (-not $Key) {
    $secure = Read-Host "Paste your Gemini API Key" -AsSecureString
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        $Key = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
}

if (-not $Key -or $Key.Trim().Length -lt 20) {
    Write-Error "Gemini API Key looks empty or too short. Nothing was changed."
    exit 1
}

[Environment]::SetEnvironmentVariable("GEMINI_API_KEY", $Key.Trim(), "User")
$env:GEMINI_API_KEY = $Key.Trim()

Write-Host "GEMINI_API_KEY has been saved to your Windows user environment."
Write-Host "Current PowerShell session can use it now. New terminals will also see it after reopening."

$python = "C:\Users\DINGYAXIN\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$projectScript = "C:\Users\DINGYAXIN\Documents\New project\scripts\football_news_context_v3_async.py"

if ((Test-Path $python) -and (Test-Path $projectScript)) {
    Write-Host ""
    Write-Host "Quick check:"
    & $python -c "import os; print('Gemini key loaded:', bool(os.getenv('GEMINI_API_KEY')))"
}
