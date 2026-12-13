# E-V29 + E-V28 full matrix (A..H) on UTD 216, seed 417 (chosen for live on COCO/UIW dev only, see EXPERIMENTS E-V29).
# Run from research_foundation\data_rebuild:   powershell -ExecutionPolicy Bypass -File run_ev29.ps1
# Reads only existing files (candidate dump + RT-V01b sessions + Kinect); writes new folders; deletes nothing.
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$s = "..\..\data\live_sessions\rt_v01b_20261212"
$dump = "work\ev26_cand\utd_FD_seed417.npz"
$log = "work\ev26_cand\ev29\run_ev29_log.txt"
New-Item -ItemType Directory -Force -Path "work\ev26_cand\ev29" | Out-Null
"=== E-V29 temporal selection (seed 417) $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev29_temporal_select.py $dump --sessions $s 2>&1 | Tee-Object -FilePath $log -Append
foreach ($v in @("A_top1", "B_struct", "T_time", "ST_full", "ST_K8")) {
    "=== E-V28 filters on $v $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev28_motion_filter.py --sessions $s --dump $dump --pred "work\ev26_cand\ev29\utd_FD_seed417__$v.npz" --choose jitter_err2 --tag "_e29_$v" 2>&1 | Tee-Object -FilePath $log -Append
}
"=== done $(Get-Date)" | Tee-Object -FilePath $log -Append
