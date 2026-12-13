# E-V31 + E-V32 on the PC: (A) the dump experiments with the TRUE crop transforms, (B) filters on the chosen joints,
# (C) end-to-end: the live engine itself on UTD takes that no experiment has used (take 2), compared with Kinect.
# Run from research_foundation\data_rebuild:
#     powershell -ExecutionPolicy Bypass -File run_ev32.ps1            (A + B, about 20 minutes, CPU only)
#     powershell -ExecutionPolicy Bypass -File run_ev32.ps1 -EndToEnd  (A + B + C; C runs 216 videos twice, about 1 hour, GPU)
# Reads existing files (candidate dumps, RT-V01b sessions, Kinect, UTD videos); writes new folders only; deletes nothing.
param([switch]$EndToEnd, [switch]$OnlyEndToEnd)
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$s = "..\..\data\live_sessions\rt_v01b_20261212"
$d = "work\ev26_cand"
New-Item -ItemType Directory -Force -Path "$d\ev32" | Out-Null
$log = "$d\ev32\run_ev32_log.txt"
if (-not $OnlyEndToEnd) {
    "=== A1. E-V30/E-V31 (true transform) $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev31_track_select.py $d --sessions $s 2>&1 | Tee-Object -FilePath $log -Append
    "=== A2. E-V32 limb calibration (true transform) $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev32_limb_calib.py $d --sessions $s 2>&1 | Tee-Object -FilePath $log -Append
    foreach ($v in @("chosen", "best_side", "best_pair")) {
        if (Test-Path "$d\ev32\seed417__$v.npz") {
            "=== B. E-V28 filters on seed417 $v $(Get-Date)" | Tee-Object -FilePath $log -Append
            & $py ev28_motion_filter.py --sessions $s --dump "$d\utd_FD_seed417.npz" --pred "$d\ev32\seed417__$v.npz" --choose jitter_err2 --tag "_e32_$v" 2>&1 | Tee-Object -FilePath $log -Append
        }
    }
}
if ($EndToEnd -or $OnlyEndToEnd) {
    $ck = "research_foundation\data_rebuild\work\opstudy_20261211_v15\ckpt\FD_seed417\final.pt"
    $o1 = "data\live_sessions\rt_v01c_t2_top1"; $o2 = "data\live_sessions\rt_v01c_t2_track"
    Push-Location ..\..
    "=== C1. live engine, take 2, top1 (as before) $(Get-Date)" | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 2 --hpm-ckpt $ck --hpm-select top1 --out $o1 2>&1 | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    "=== C2. live engine, take 2, track (E-V32 default) $(Get-Date)" | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 2 --hpm-ckpt $ck --hpm-select track --out $o2 2>&1 | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    Pop-Location
    "=== C3. end-to-end numbers vs Kinect (take 2 = videos not used by any experiment) $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev32_session_eval.py --sessions "..\..\$o2" "..\..\$o1" 2>&1 | Tee-Object -FilePath $log -Append
}
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
