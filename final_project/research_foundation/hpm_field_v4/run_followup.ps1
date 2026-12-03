param(
    [string]$Run='real_20261203_045929_462',
    [string]$PythonExe=(Join-Path $env:USERPROFILE 'miniconda3\envs\ai_ml_final\python.exe'),
    [ValidateSet('audit','weights','sampling','all')][string]$Stage='all'
)
$ErrorActionPreference='Stop'
if (!(Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw "Missing Python: $PythonExe" }
$PythonExe=(Resolve-Path -LiteralPath $PythonExe).Path
$environment=Split-Path -Parent $PythonExe
$source=Join-Path (Join-Path $PSScriptRoot 'runs') $Run
if (!(Test-Path -LiteralPath $source -PathType Container)) { throw "Missing V4 run: $source" }
$out=Join-Path $PSScriptRoot ('runs\followup_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $out | Out-Null
$oldPath=$env:Path
$oldUtf8=$env:PYTHONUTF8
try {
    $env:Path=(Join-Path $environment 'Library\bin')+';'+$oldPath
    $env:PYTHONUTF8='1'
    if ($Stage -in @('audit','all')) {
        & $PythonExe -B (Join-Path $PSScriptRoot 'audit_run.py') $source --output (Join-Path $out 'audit.json')
        if ($LASTEXITCODE -ne 0) { throw "Audit did not finish: $out" }
    }
    if ($Stage -in @('weights','all')) {
        & $PythonExe -B (Join-Path $PSScriptRoot 'followup.py') $source (Join-Path $out 'weights')
        if ($LASTEXITCODE -ne 0) { throw "Weight experiments did not finish: $out" }
    }
    if ($Stage -in @('sampling','all')) {
        & $PythonExe -B (Join-Path $PSScriptRoot 'sample_actions.py') (Join-Path $out 'sampling')
        if ($LASTEXITCODE -ne 0) { throw "PTS sampling did not finish: $out" }
    }
    Write-Output $out
} finally {
    $env:Path=$oldPath
    $env:PYTHONUTF8=$oldUtf8
}
