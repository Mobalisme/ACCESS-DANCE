# E-V39: model G in the live engine with (1) a mirrored pass pooled with the normal pass and (2) a One-Euro filter that
# follows fast moves sooner (min cutoff 0.5 Hz, speed coefficient 1.0 instead of 1.0 / 0.3).  Both were chosen on UTD take 1
# (development) from the stored candidates (EXPERIMENTS E-V39); this script checks them END TO END with the live engine,
# still on take 1 (development data, already used for choices - reported as such).  Take 4 stays unused for the final model.
# Then, unless -NoStage2, it starts stage 2 of E-V38 (run_ev38b.ps1: G trained longer on all COCO images).
# Nothing existing is changed.  New folders only: data\live_sessions\rt_v01f_t1_G_track, rt_v01f_t1_G_flipf; log work\ev39\.
# Run from research_foundation\data_rebuild:
#   powershell -ExecutionPolicy Bypass -File run_ev39.ps1               (about 1 h for the two take-1 runs, then stage 2: download
#                                                                        about 30 min, S1 and S2 about 80 min each; about 4 h in all)
#   powershell -ExecutionPolicy Bypass -File run_ev39.ps1 -NoStage2
param([switch]$NoStage2, [string]$Model = "G")
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$here = (Get-Location).Path
New-Item -ItemType Directory -Force -Path "work\ev39" | Out-Null
$log = "work\ev39\run_ev39_log.txt"
$flog = "$here\$log"
$ck = "work\ev38\ckpt\$Model"
if (-not (Test-Path "$ck\final.pt")) { "no checkpoint $ck\final.pt"; exit 1 }
$kind = (& $py -c "import json; print(json.load(open(r'$ck\arch.json'))['kind'])" | Out-String).Trim()
if (-not $kind) { "could not read $ck\arch.json"; exit 1 }
$cfg = [ordered]@{
    "track" = @()
    "flipf" = @("--hpm-flip", "--hpm-filter-min-cutoff", "0.5", "--hpm-filter-beta", "1.0")
}
foreach ($c in $cfg.Keys) {
    $o = "data\live_sessions\rt_v01f_t1_${Model}_$c"
    "=== E-V39 live engine, UTD take 1 (development), model $Model ($kind), setting $c  $(Get-Date)" | Tee-Object -FilePath $log -Append
    Push-Location ..\..
    if (Test-Path "$o\rt_v01b_summary.json") { "exists, skip $o" | Tee-Object -FilePath $flog -Append }
    else {
        $extra = $cfg[$c]
        & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 1 --hpm-ckpt "$here\$ck\final.pt" --hpm-kind $kind --hpm-select track @extra --out $o 2>&1 | Tee-Object -FilePath $flog -Append
    }
    Pop-Location
}
$ls = "..\..\data\live_sessions"
$cmp = @("$ls\rt_v01f_t1_${Model}_flipf", "$ls\rt_v01f_t1_${Model}_track", "$ls\rt_v01b_20261212")
"=== E-V39: left/right, collapse, contact vs Kinect (take 1)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev32_session_eval.py --sessions @cmp 2>&1 | Tee-Object -FilePath $log -Append
"=== E-V39: position vs Kinect (take 1)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev36_position_eval.py --sessions @cmp 2>&1 | Tee-Object -FilePath $log -Append
"=== E-V39: jitter of the joints (no reference)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev39_jitter.py --sessions @cmp 2>&1 | Tee-Object -FilePath $log -Append
"=== E-V39 done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
if ($NoStage2) { exit }
"=== starting stage 2, run S1 (run_ev38b.ps1, 4 of 16 raised)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& powershell -ExecutionPolicy Bypass -File run_ev38b.ps1
"=== stage 2, run S2 (6 of 16 raised: more raised-arm examples)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& powershell -ExecutionPolicy Bypass -File run_ev38b.ps1 -Name S2 -Up 6
"=== all done $(Get-Date)" | Tee-Object -FilePath $log -Append
