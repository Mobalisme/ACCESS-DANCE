param([Parameter(Mandatory=$true)][string]$Name)
$ErrorActionPreference = 'Stop'
if ($Name -notmatch '^[A-Za-z0-9_-]+$') {throw 'Use one fresh directory name'}
$dest = Join-Path $PSScriptRoot $Name
if (Test-Path -LiteralPath $dest) {throw "Output exists: $dest"}
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
$originalPath=$env:Path
function Invoke-Stage([string]$Environment,[string]$File,[array]$Parameters) {
    $pythonRoot=Join-Path $env:USERPROFILE "miniconda3/envs/$Environment"
    $env:Path="$pythonRoot/Library/bin;$pythonRoot;$originalPath"
    & "$pythonRoot/python.exe" -B -u (Join-Path $PSScriptRoot $File) @Parameters
    if ($LASTEXITCODE -ne 0) {throw "$File failed: $LASTEXITCODE"}
}
try {
    Invoke-Stage mnist 'audit.py' @("$dest/audit")
    Invoke-Stage mnist 'coefficients.py' @("$dest/coefficients")
    Invoke-Stage mnist 'search.py' @("$dest/frozen_verified")
    Invoke-Stage mnist 'ranking.py' @("$dest/ranking")
    Invoke-Stage mnist 'train_competition.py' @("$dest/competition")
    Invoke-Stage mnist 'layout_controls.py' @("$dest/layout_controls")
    Invoke-Stage mnist 'transfer.py' @("$dest/frozen_verified","$dest/transfer")
    Invoke-Stage mnist 'actions.py' @("$dest/actions")
    Invoke-Stage ai_ml_final 'overlay.py' @("$dest/actions")
    Invoke-Stage mnist 'visualize_trace.py' @("$dest/competition")
    $manifest=Join-Path $PSScriptRoot '../hpm_field_v2/runs/data_expanded/manifest.json'
    Invoke-Stage mnist 'evaluate_recordings.py' @($manifest,"$dest/frozen_verified/locked.json","$dest/independent")
    Invoke-Stage mnist 'verify.py' @($dest)
} finally {
    $env:Path=$originalPath
}
