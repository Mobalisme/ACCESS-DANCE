# E-V37: can the INDEPENDENT model (COCO ground truth only, no MediaPipe) learn to find RAISED arms?
#   1  continue training seed 417 three ways (ctrl / up25 / up50 = 0, 4 or 8 of 16 people per batch have a raised wrist),
#      3,000 steps each; raised and lowered wrists are measured with ground truth before and after      about 3-5 min (GPU)
#   2  UTD take 1 (development data): candidates of the 216 videos for each new checkpoint, live-default selection,
#      position against Kinect, and the rule that decides whether a variant replaces the original       about 6-8 min
# Reads work\pose_coco5000 and the take-1 sessions.  New checkpoints go to work\ev37_ft; nothing existing is changed.
# val1000 and takes 3/4 are not touched.
# Run from research_foundation\data_rebuild:
#   powershell -ExecutionPolicy Bypass -File run_ev37.ps1
#
# Confirmation of the variant chosen by the rule (up25), end to end with the live engine on UTD take 3, which was never
# used before: original and up25 side by side, then left/right + position against Kinect.   about 35-40 min
#   powershell -ExecutionPolicy Bypass -File run_ev37.ps1 -Take3
param([string]$Out = "work\ev37_ft", [switch]$Take3, [string]$Variant = "up25")
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = "$Out\run_ev37_log.txt"
if ($Take3) {
    $here = (Get-Location).Path
    $flog = "$here\$log"
    $runs = @(@("orig", "research_foundation\data_rebuild\work\opstudy_20261211_v15\ckpt\FD_seed417\final.pt"),
              @($Variant, "research_foundation\data_rebuild\$Out\ckpt\FD_seed417_$Variant\final.pt"))
    Push-Location ..\..
    foreach ($r in $runs) {
        $o = "data\live_sessions\rt_v01d_t3_$($r[0])_track"
        "=== E-V37 T3. live engine, take 3, track, model $($r[0])  $(Get-Date)" | Tee-Object -FilePath $flog -Append
        if (Test-Path "$o\rt_v01b_summary.json") { "exists, skip $o" | Tee-Object -FilePath $flog -Append; continue }
        & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 3 --hpm-ckpt $r[1] --hpm-select track --out $o 2>&1 | Tee-Object -FilePath $flog -Append
    }
    Pop-Location
    $ls = "..\..\data\live_sessions"
    "=== E-V37 T3. left/right, collapse, contact vs Kinect (take 3)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev32_session_eval.py --sessions "$ls\rt_v01d_t3_${Variant}_track" "$ls\rt_v01d_t3_orig_track" 2>&1 | Tee-Object -FilePath $log -Append
    "=== E-V37 T3. position vs Kinect (take 3)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev36_position_eval.py --sessions "$ls\rt_v01d_t3_${Variant}_track" "$ls\rt_v01d_t3_orig_track" 2>&1 | Tee-Object -FilePath $log -Append
    "=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
    exit
}
"=== E-V37 1. fine-tuning from COCO ground truth (ctrl / up25 / up50)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev37_finetune.py --coco work\pose_coco5000 --out $Out 2>&1 | Tee-Object -FilePath $log -Append
"=== E-V37 2. UTD take 1: candidates, selection, position vs Kinect, rule  $(Get-Date)" | Tee-Object -FilePath $log -Append
$ck = "$Out\ckpt"
& $py ev37_utd_eval.py --sessions ..\..\data\live_sessions\rt_v01b_20261212 --ft $Out `
    --reuse "orig=work\ev26_cand\utd_FD_seed417.npz" `
    --ckpt "ctrl=$ck\FD_seed417_ctrl\final.pt" "up25=$ck\FD_seed417_up25\final.pt" "up50=$ck\FD_seed417_up50\final.pt" 2>&1 | Tee-Object -FilePath $log -Append
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
