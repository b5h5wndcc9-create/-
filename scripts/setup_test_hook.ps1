# setup_test_hook.ps1
# Install the pre-commit test hook for this repository ONLY.
# Does NOT modify global git config.
# Does NOT overwrite an existing core.hooksPath.

param()

$ErrorActionPreference = "Stop"
Set-Location "C:\Users\DINGYAXIN\Documents\New project"

Write-Output "=== Pre-commit Test Hook Setup ==="

# 1. Show current hooksPath
$currentHooksPath = git config core.hooksPath 2>$null
if ($currentHooksPath) {
    Write-Output "Current core.hooksPath: $currentHooksPath"
    Write-Output ""
    Write-Output "ERROR: core.hooksPath is already set. Refusing to overwrite."
    Write-Output "To use the pre-commit test hook, first unset the existing hooksPath:"
    Write-Output "  git config --unset core.hooksPath"
    Write-Output "Then re-run this script."
    exit 1
} else {
    Write-Output "Current core.hooksPath: (not set, using default .git/hooks)"
}

# 2. Verify .githooks/pre-commit exists
$hookPath = ".githooks\pre-commit"
if (-not (Test-Path $hookPath)) {
    Write-Output "ERROR: $hookPath not found."
    exit 1
}

# 3. Set local hooksPath
git config core.hooksPath .githooks
Write-Output ""
Write-Output "core.hooksPath set to: .githooks"
Write-Output ""
Write-Output "Pre-commit test hook installed successfully."
Write-Output "To verify: git config core.hooksPath"
Write-Output "To remove:  git config --unset core.hooksPath"
