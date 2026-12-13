# E-V35 HPM-Adapt: fine-tune seed 417 on UTD take 1 of subjects 1,3,5,7 with MediaPipe joints as targets (mixed with the COCO
# training people), then run the live engine on take 2 (never used) and compare with Kinect.
# READ FIRST: the targets are MediaPipe estimates, so the new checkpoint is a MediaPipe-distilled model for this kind of video.
# It is written to a NEW folder (work\ev35_adapt); the original checkpoints are not touched.  val1000 is not read.
# Run from research_foundation\data_rebuild:
#     powershell -ExecutionPolicy Bypass -File run_ev35.ps1        (training ~5-10 min on the GPU + two take-2 runs ~35 min)
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$s = "..\..\data\live_sessions\rt_v01b_20261212"
$o = "work\ev35_adapt"
New-Item -ItemType Directory -Force -Path "work\ev35_logs" | Out-Null
$log = "work\ev35_logs\run_ev35_log.txt"
"=== 1. fine-tuning (take 1, subjects 1 3 5 7, MediaPipe targets + COCO train) $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev35_adapt.py --sessions $s --coco work\pose_coco5000 --out $o 2>&1 | Tee-Object -FilePath $log -Append
$ck = "research_foundation\data_rebuild\$o\ckpt\FD_seed417_adapt\final.pt"
if (-not (Test-Path "$o\ckpt\FD_seed417_adapt\final.pt")) { "no checkpoint - stopping" | Tee-Object -FilePath $log -Append; exit 1 }
Push-Location ..\..
foreach ($m in @("top1", "track")) {
    "=== 2. live engine, take 2, adapted checkpoint, $m $(Get-Date)" | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 2 --hpm-ckpt $ck --hpm-select $m --out "data\live_sessions\rt_v01c_t2_adapt_$m" 2>&1 | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
}
Pop-Location
"=== 3. end-to-end numbers vs Kinect, take 2 (subjects 2,4,6,8 = people AND takes the adapted model never saw) $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev32_session_eval.py --sessions "..\..\data\live_sessions\rt_v01c_t2_adapt_track" "..\..\data\live_sessions\rt_v01c_t2_adapt_top1" "..\..\data\live_sessions\rt_v01c_t2_track" "..\..\data\live_sessions\rt_v01c_t2_top1" 2>&1 | Tee-Object -FilePath $log -Append
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
