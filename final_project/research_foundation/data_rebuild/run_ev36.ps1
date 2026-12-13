# E-V36: check our model on ONE video that is NOT from UTD (a solo dance video, seated or standing).
#   0  solo check   several people in the video -> stops here (scope: solo only; add -Force to continue anyway)
#   1  live engine twice on the same frames: original seed 417 and the E-V35 adapted checkpoint (every frame, no window,
#      keypoints only: no copy of the video is written into the session)
#   2  candidate dump (what the selector saw) + a sheet of 16 frames for your own check (the sheet stays on this PC)
#   3  report: agreement with MediaPipe (there is NO ground truth for such a video, so this is not accuracy)
# Nothing is trained and no existing file is changed.  New folders only:
#   data\live_sessions\ev36_<tag>_orig   data\live_sessions\ev36_<tag>_adapt   work\ev36_<tag>
# Run from research_foundation\data_rebuild (a 3-minute video takes about 10 minutes):
#   powershell -ExecutionPolicy Bypass -File run_ev36.ps1 -Video "..\..\data\raw_videos\Can*.mp4" -Tag wheelchair -Posture seated -SourceType screen_capture
#   powershell -ExecutionPolicy Bypass -File run_ev36.ps1 -Video "D:\my\dance.mp4" -Posture standing -SourceType own_recording -Rights "self-filmed"
# (plain ".\run_ev36.ps1" is blocked by the execution policy on this PC, as for the other run_ev*.ps1 files)
#
# E-V36b (no video needed, about 1 minute): POSITION check of the UTD take-2 runs that already exist, against Kinect.
#   'left/right correct' does not show a wrist that stays at the hip while the arm is raised; this counts joints that are
#   far (> 0.2 B) from the Kinect joint, for our model and for MediaPipe on the same frames.  Reads only.
#   powershell -ExecutionPolicy Bypass -File run_ev36.ps1 -Position
param([string]$Video = "", [string]$Tag = "", [string]$Posture = "seated", [string]$SourceType = "video_link",
      [string]$Rights = "", [switch]$Force, [switch]$Position)
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
if ($Position) {
    $plog = "work\ev36_position_log.txt"
    "=== E-V36b position vs Kinect, UTD take 2 (existing sessions)  $(Get-Date)" | Tee-Object -FilePath $plog -Append
    $ls = "..\..\data\live_sessions"
    $runs = @(@("rt_v01c_t2_adapt_track", "rt_v01c_t2_adapt_top1", "rt_v01c_t2_track_3seeds", "rt_v01c_t2_track", "rt_v01c_t2_track_upper", "rt_v01c_t2_top1") |
        Where-Object { Test-Path "$ls\$_" } | ForEach-Object { "$ls\$_" })
    & $py ev36_position_eval.py --sessions @runs 2>&1 | Tee-Object -FilePath $plog -Append
    "=== done $(Get-Date)   log: $plog" | Tee-Object -FilePath $plog -Append
    exit
}
if (-not $Video) { "usage: powershell -ExecutionPolicy Bypass -File run_ev36.ps1 -Video <video file> [-Posture seated|standing] [-Tag name] [-Force]"; exit 1 }
$vp = Resolve-Path -Path $Video -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $vp) { $vp = Resolve-Path -LiteralPath $Video -ErrorAction SilentlyContinue }
if (-not $vp) { "video not found: $Video"; exit 1 }
$Video = $vp.Path
if (-not $Tag) {
    $Tag = ([IO.Path]::GetFileNameWithoutExtension($Video) -replace '[^A-Za-z0-9]+', '_').Trim('_')
    if ($Tag.Length -gt 24) { $Tag = $Tag.Substring(0, 24).Trim('_') }
    if (-not $Tag) { $Tag = "video" }
}
$here = (Get-Location).Path
$root = (Resolve-Path "..\..").Path
$out = "$here\work\ev36_$Tag"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = "$out\run_ev36_log.txt"
$model = "$here\pose_landmarker_full.task"
$v15 = "$here\work\opstudy_20261211_v15\ckpt"
$ckOrig = "$v15\FD_seed417\final.pt"
$ckAdapt = "$here\work\ev35_adapt\ckpt\FD_seed417_adapt\final.pt"
$sOrig = "$root\data\live_sessions\ev36_${Tag}_orig"
$sAdapt = "$root\data\live_sessions\ev36_${Tag}_adapt"

"=== E-V36  video $Video  tag $Tag  posture $Posture  $(Get-Date)" | Tee-Object -FilePath $log -Append
"=== 0. solo check" | Tee-Object -FilePath $log -Append
& $py ev36_envcheck.py solo --video $Video --out $out --model $model --name $Tag | Tee-Object -FilePath $log -Append
$solo = $LASTEXITCODE
if ($solo -eq 2 -and -not $Force) {
    "=== stopped: several people were found, so this video is not a reference for the solo modes (add -Force to run anyway)" | Tee-Object -FilePath $log -Append
    exit 2
}
if ($solo -ne 0 -and $solo -ne 2) { "=== stopped: the solo check failed (exit code $solo)" | Tee-Object -FilePath $log -Append; exit 1 }

Push-Location $root
foreach ($pair in @(@("orig", $ckOrig, $sOrig), @("adapt", $ckAdapt, $sAdapt))) {
    $name = $pair[0]; $ck = $pair[1]; $sd = $pair[2]
    "=== 1. live engine, $name, every frame  $(Get-Date)" | Tee-Object -FilePath $log -Append
    if (Test-Path $sd) { "exists, skip $sd" | Tee-Object -FilePath $log -Append; continue }
    $extra = @()
    if ($Rights) { $extra += @("--rights", $Rights) }          # an empty string would be dropped by PowerShell and break the argument list
    & $py -m motion_core.live --source $Video --posture $Posture --model $model --hpm-ckpt $ck --hpm-select track --record --no-window --no-save-video --out $sd --source-type $SourceType --allowed-use research @extra | Tee-Object -FilePath $log -Append
}
Pop-Location

"=== 2. candidate dump + sheet  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py session_cand_dump.py --video $Video --sessions "orig=$sOrig" "adapt=$sAdapt" `
    --ckpt "orig=$ckOrig" "adapt=$ckAdapt" "s416=$v15\FD_seed416\final.pt" "s418=$v15\FD_seed418\final.pt" `
    --out $out --name $Tag --sheet 16 2>&1 | Tee-Object -FilePath $log -Append
"=== 3. report (agreement with MediaPipe, not accuracy)  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev36_envcheck.py report --video $Video --out $out --name $Tag --sessions "orig=$sOrig" "adapt=$sAdapt" --dump $out 2>&1 | Tee-Object -FilePath $log -Append
"=== done $(Get-Date)   output: $out   (sheet: $out\${Tag}__sheet.jpg)" | Tee-Object -FilePath $log -Append
