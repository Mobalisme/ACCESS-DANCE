param(
    [ValidateRange(1,500)][int]$Steps=120,
    [int[]]$Seeds=@(416,417),
    [ValidateSet('matched','full','both')][string]$Budget='both',
    [string]$PythonExe=(Join-Path $env:USERPROFILE 'miniconda3\envs\ai_ml_final\python.exe'),
    [switch]$CheckOnly
)
$ErrorActionPreference='Stop'
if (!(Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Python executable not found: $PythonExe"
}
$PythonExe=(Resolve-Path -LiteralPath $PythonExe).Path
$environment=Split-Path -Parent $PythonExe
$run=Join-Path $PSScriptRoot ('runs\real_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
if(Test-Path -LiteralPath $run){throw 'Output directory already exists'}
$initialPath=$env:Path
$initialUtf8=$env:PYTHONUTF8
try {
    $env:PYTHONUTF8='1'
    $env:Path=(Join-Path $environment 'Library\bin')+';'+$initialPath
    & $PythonExe -B (Join-Path $PSScriptRoot 'preflight.py')
    if($LASTEXITCODE -ne 0){throw 'V4 environment or input preflight failed'}
    if($CheckOnly){return}
    & $PythonExe -B (Join-Path $PSScriptRoot 'experiment.py') $run --steps $Steps --seeds $Seeds --budget $Budget
    if($LASTEXITCODE -ne 0){throw "Pose run incomplete: $run"}
    foreach($clip in @('ballet_0911','ballet_1607','chelsie_0256_take2')){
        & $PythonExe -B (Join-Path $PSScriptRoot 'render_actions.py') (Join-Path $run 'pseudo\action_review.json') $clip (Join-Path $run ($clip+'_candidates.mp4'))
        if($LASTEXITCODE -ne 0){throw "Overlay incomplete: $clip"}
    }
    Write-Output $run
} finally {
    $env:Path=$initialPath
    $env:PYTHONUTF8=$initialUtf8
}
