# Windows-friendly mirror of `make audit`. Run from project root:
#     pwsh scripts/audit.ps1
#
# Exits 1 if any scanner finds a HIGH/CRITICAL issue.

$ErrorActionPreference = "Stop"

function Header($name) {
    Write-Host ""
    Write-Host ("=" * 60)
    Write-Host $name
    Write-Host ("=" * 60)
}

Header "pip-audit"
pip-audit --skip-editable --strict
if ($LASTEXITCODE -ne 0) { exit 1 }

Header "bandit"
bandit -r src/ cli/ web/ scripts/ -ll -i --quiet
if ($LASTEXITCODE -ne 0) { exit 1 }

Header "safety"
safety check --short-report --continue-on-error
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host ""
Write-Host "audit: all scanners passed"
