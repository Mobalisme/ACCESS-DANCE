param([Parameter(Mandatory=$true)][string]$Output, [string]$CondaEnvs = "$env:USERPROFILE\miniconda3\envs")
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Choose a new output directory.' }
$outputRoot = (New-Item -ItemType Directory -Path $Output).FullName
$root = $PSScriptRoot
function Invoke-Study([string]$EnvName, [string]$ScriptName, [string[]]$Arguments) {
    $prefix = Join-Path $CondaEnvs $EnvName
    $savedPath = $env:Path
    try {
        $env:Path = "$prefix\Library\bin;$prefix;$savedPath"
        & "$prefix\python.exe" -B -u (Join-Path $root $ScriptName) @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Failed $ScriptName ($LASTEXITCODE)" }
    } finally { $env:Path = $savedPath }
}
Invoke-Study mnist audit_v1.py @("$outputRoot/audit")
Invoke-Study ai_ml_final prepare_data.py @("$outputRoot/data_expanded")
Invoke-Study mnist scale_study.py @("$outputRoot/data_expanded","$outputRoot/scaling")
Invoke-Study mnist supervision.py @("$outputRoot/data_expanded","$outputRoot/supervision")
Invoke-Study mnist body_data.py @("$outputRoot/body_data.npz")
Invoke-Study mnist train_body.py @("$outputRoot/body_data.npz","$outputRoot/body")
Invoke-Study mnist auxiliary.py @("$outputRoot/body_data.npz","$outputRoot/auxiliary")
Invoke-Study mnist adapt.py @("$outputRoot/data_expanded","$outputRoot/body","$outputRoot/body_data.npz","$outputRoot/adapt")
Invoke-Study mnist evidence.py @("$outputRoot/body","$outputRoot/body_data.npz","$outputRoot/evidence")
Invoke-Study ai_ml_final video_trace.py @("decode","$root/recordings.json","$outputRoot/other_recording.npz")
Invoke-Study mnist video_trace.py @("trace","$outputRoot/other_recording.npz","$outputRoot/body/temporal_416.pt","$outputRoot/real_trace")
Invoke-Study mnist motion_check.py @("$outputRoot/body","$outputRoot/motion")
Invoke-Study mnist action_probe.py @("$outputRoot/body/temporal_416.pt","$outputRoot/action")
Invoke-Study mnist figures.py @("$outputRoot","$outputRoot/figures")
Invoke-Study mnist coverage.py @("$outputRoot","$outputRoot/coverage")
Invoke-Study mnist verify.py @("$outputRoot")
