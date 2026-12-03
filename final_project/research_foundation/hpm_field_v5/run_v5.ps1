param(
    [string]$PythonExe=(Join-Path $env:USERPROFILE 'miniconda3\envs\ai_ml_final\python.exe'),
    [string]$Followup=(Join-Path (Split-Path -Parent $PSScriptRoot) 'hpm_field_v4\runs\followup_20261203_221528_644'),
    [ValidateRange(1,40)][int]$Epochs=12,
    [int[]]$Seeds=@(416,417),
    [switch]$SkipDemo
)
$ErrorActionPreference='Stop'
if (!(Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw "Missing Python: $PythonExe" }
$PythonExe=(Resolve-Path -LiteralPath $PythonExe).Path
$environment=Split-Path -Parent $PythonExe
$oldPath=$env:Path
$oldUtf8=$env:PYTHONUTF8
try {
    $env:Path=(Join-Path $environment 'Library\bin')+';'+$oldPath
    $env:PYTHONUTF8='1'
    $arguments=@('-B',(Join-Path $PSScriptRoot 'run_v5.py'),'--followup',$Followup,'--epochs',$Epochs,'--seed')
    $arguments += $Seeds
    if($SkipDemo){$arguments += '--skip-demo'}
    & $PythonExe @arguments
    if($LASTEXITCODE -ne 0){throw "V5 pipeline failed with exit code $LASTEXITCODE"}
} finally {
    $env:Path=$oldPath
    $env:PYTHONUTF8=$oldUtf8
}
