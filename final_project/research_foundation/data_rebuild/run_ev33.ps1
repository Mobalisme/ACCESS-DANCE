# E-V33 (preliminary): does a crop zoomed on the upper body help?  Same model, same selection, only the box given to HPM changes
# (head + arms + hips instead of the whole body, so the arms are about 1.5-1.8x larger in the 128-px crop).
# Run from research_foundation\data_rebuild AFTER run_ev32.ps1 has finished (it would disturb its timing numbers):
#     powershell -ExecutionPolicy Bypass -File run_ev33.ps1            (dump 3 seeds on the GPU ~5 min + grid on the CPU ~10 min)
#     powershell -ExecutionPolicy Bypass -File run_ev33.ps1 -EndToEnd  (+ live engine on UTD take 2 with the setting chosen on take 1, ~20-35 min)
#     powershell -ExecutionPolicy Bypass -File run_ev33.ps1 -Fusion    (only: live engine on take 2 with the 3 checkpoints pooled, whole-body box, ~20-35 min)
# Reads existing files; writes work\ev26_cand_upper and (with -EndToEnd) data\live_sessions\rt_v01c_t2_track_upper; deletes nothing.
param([switch]$EndToEnd, [switch]$Fusion)
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$s = "..\..\data\live_sessions\rt_v01b_20261212"
$d = "work\ev26_cand_upper"
New-Item -ItemType Directory -Force -Path "$d\ev32" | Out-Null
$log = "$d\ev32\run_ev33_log.txt"
if ($Fusion) {
    $cks = (416, 417, 418 | ForEach-Object { "research_foundation\data_rebuild\work\opstudy_20261211_v15\ckpt\FD_seed$_\final.pt" }) -join ","
    $o4 = "data\live_sessions\rt_v01c_t2_track_3seeds"
    "=== F1. live engine, take 2, track, 3 checkpoints pooled (E-V30), default kappa/beta $(Get-Date)" | Tee-Object -FilePath $log -Append
    Push-Location ..\..
    & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 2 --hpm-ckpt $cks --hpm-select track --out $o4 2>&1 | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    Pop-Location
    "=== F2. end-to-end numbers vs Kinect, take 2: 3 seeds / seed 417 / top1 $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev32_session_eval.py --sessions "..\..\$o4" "..\..\data\live_sessions\rt_v01c_t2_track" "..\..\data\live_sessions\rt_v01c_t2_top1" 2>&1 | Tee-Object -FilePath $log -Append
    "=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
    exit
}
"=== 1. candidate dumps with the upper-body box (take 1, 3 seeds) $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev26_cand_dump.py utd $s $d --box upper 2>&1 | Select-Object -Last 6 | Tee-Object -FilePath $log -Append
"=== 2. E-V32 grid on the zoomed candidates (true transform) $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev32_limb_calib.py $d --sessions $s 2>&1 | Tee-Object -FilePath $log -Append
if ($EndToEnd) {
    $kb = (& $py -c "import json,re; r=json.load(open(r'$d\ev32\ev32.json'))['sources']['seed417']; k=r.get('chosen (contacts kept >= per-frame baseline on select)') or r['fewest wrong wrist-pair states on select']; m=re.search(r'kappa ([0-9.]+)(?:, beta ([0-9.]+))?',k); print(m.group(1), m.group(2) or 0, int('calibrated' in k))").Split(" ")
    $extra = @("--hpm-kappa", $kb[0], "--hpm-beta", $kb[1])
    if ($kb[2] -eq "0") { $extra += "--hpm-no-limb" }
    "=== 3. live engine, take 2, track + upper box, kappa $($kb[0]) beta $($kb[1]) (chosen on take 1, subjects 1,3,5,7) $(Get-Date)" | Tee-Object -FilePath $log -Append
    $ck = "research_foundation\data_rebuild\work\opstudy_20261211_v15\ckpt\FD_seed417\final.pt"
    $o3 = "data\live_sessions\rt_v01c_t2_track_upper"
    Push-Location ..\..
    & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 2 --hpm-ckpt $ck --hpm-select track --hpm-box upper @extra --out $o3 2>&1 | Tee-Object -FilePath "research_foundation\data_rebuild\$log" -Append
    Pop-Location
    "=== 4. end-to-end numbers vs Kinect, take 2: upper box / whole-body box / top1 $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev32_session_eval.py --sessions "..\..\$o3" "..\..\data\live_sessions\rt_v01c_t2_track" "..\..\data\live_sessions\rt_v01c_t2_top1" 2>&1 | Tee-Object -FilePath $log -Append
}
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
