param(
    [string]$PythonExe=(Join-Path $env:USERPROFILE 'miniconda3\envs\ai_ml_final\python.exe'),
    [string]$V4Run=(Join-Path (Split-Path -Parent $PSScriptRoot) 'hpm_field_v4\runs\real_20261203_045929_462'),
    [string]$Followup=(Join-Path (Split-Path -Parent $PSScriptRoot) 'hpm_field_v4\runs\followup_20261203_221528_644'),
    [ValidateRange(1,40)][int]$Epochs=12,
    [switch]$SkipV5,
    [switch]$ScoreOnly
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
    & $PythonExe -B (Join-Path $PSScriptRoot 'test_score.py')
    if($LASTEXITCODE -ne 0){throw 'Common metric tests failed'}
    if($ScoreOnly){return}
    $out=Join-Path $PSScriptRoot ('runs\review_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
    New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
    & $PythonExe -B (Join-Path $PSScriptRoot 'inventory.py') (Join-Path $out 'inventory.json')
    if($LASTEXITCODE -ne 0){throw 'Code inventory failed'}
    & $PythonExe -B (Join-Path $PSScriptRoot 'pose_candidates.py') $V4Run (Join-Path $out 'candidate_selection')
    if($LASTEXITCODE -ne 0){throw 'Fixed-candidate study failed'}
    & $PythonExe -B (Join-Path $PSScriptRoot 'action_paths.py') $Followup (Join-Path $out 'action_paths') --epochs $Epochs
    if($LASTEXITCODE -ne 0){throw 'Action path study failed'}
    if(!$SkipV5) {
        $v5=Join-Path (Split-Path -Parent $PSScriptRoot) 'hpm_field_v5\run_v5.py'
        & $PythonExe -B $v5 --followup $Followup --out (Join-Path $out 'v5_probe') --epochs $Epochs
        if($LASTEXITCODE -ne 0){throw 'Existing V5 study failed'}
    }
    Write-Output $out
} finally {
    $env:Path=$oldPath
    $env:PYTHONUTF8=$oldUtf8
}
