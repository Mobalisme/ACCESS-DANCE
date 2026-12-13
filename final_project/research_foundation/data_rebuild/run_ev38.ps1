# E-V38: train HPM-Pose from scratch with more data, a proper schedule and a larger net; then compare on UTD take 1.
# Step 0 (only if the crop cache is not there yet): ev38_data.py downloads the missing COCO images (first 20,000 of the
# fixed order; the 5,000 already here are its first 5,000) and builds work\ev38_data\train20000_*.  Human COCO labels only.
# Nothing existing is changed.  New folders only: work\ev38_data, work\ev38 (checkpoints, protocol_*.json, utd\ dumps, log).
# Run from research_foundation\data_rebuild:
#   powershell -ExecutionPolicy Bypass -File run_ev38.ps1                 pilot (2 short runs) + runs A B C E G D F, each followed by the UTD table
#   powershell -ExecutionPolicy Bypass -File run_ev38.ps1 -Runs A,B       only these runs (finished runs are skipped anyway)
#   powershell -ExecutionPolicy Bypass -File run_ev38.ps1 -EvalOnly       only the UTD table of what is finished
#   powershell -ExecutionPolicy Bypass -File run_ev38.ps1 -Confirm A      end-to-end check of one model with the live engine on UTD take 3
#                                                                         (about 20 min; compared with up25 and orig, which already ran there)
# Runs (all: seed 417, AdamW 2e-3, 500 warm-up steps, cosine to 0, 4 of 16 people per batch with a raised wrist):
#   P0  FD        4,000 steps, first 5,000 images   pilot: the present net ...
#   P1  FD@64x4u  4,000 steps, first 5,000 images   ... against the larger net on the same small budget (is the new net sound?)
#   A   FD@64x4u  60,000 steps, 20,000 images       the main candidate: wider, deeper, with the coarse context path
#   B   FD        60,000 steps, 20,000 images       the present net with the new data and schedule (what do data + schedule give?)
#   C   FD@64x4u  60,000 steps, 20,000 images, aug v2   stronger augmentation (shift, rotation +-35, colour, blur, covered part)
#   E   FD        36,000 steps, first 5,000 images  the original recipe with only the schedule changed
#   G   FD@40x2u  60,000 steps, 20,000 images       the present width and depth plus the context path only (B against G = the context path)
#   D   FD@96x4u  60,000 steps, 20,000 images       more capacity
#   F   FD@64x4   60,000 steps, 20,000 images       without the context path (what does the context path give?)
# The choice between them follows the rule written in ev38_utd_eval.py (fixed before the run).
param([string[]]$Runs = @("A", "B", "C", "E", "G", "D", "F"), [int]$Images = 20000, [string]$Out = "work\ev38",
      [switch]$SkipPilot, [switch]$EvalOnly, [string]$Confirm = "")
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = "$Out\run_ev38_log.txt"
$Data = "work\ev38_data\train$Images"
$def = @{
    "P0" = "name=P0,kind=FD,steps=4000,images=5000"
    "P1" = "name=P1,kind=FD@64x4u,steps=4000,images=5000"
    "A"  = "name=A,kind=FD@64x4u,steps=60000"
    "B"  = "name=B,kind=FD,steps=60000"
    "C"  = "name=C,kind=FD@64x4u,steps=60000,aug=v2"
    "D"  = "name=D,kind=FD@96x4u,steps=60000"
    "E"  = "name=E,kind=FD,steps=36000,images=5000"
    "F"  = "name=F,kind=FD@64x4,steps=60000"
    "G"  = "name=G,kind=FD@40x2u,steps=60000"
}
$Runs = @($Runs | ForEach-Object { $_ -split "," } | Where-Object { $_ })
foreach ($r in $Runs) { if (-not $def.ContainsKey($r)) { "unknown run: $r   (known: P0 P1 A B C D E F G)"; exit 1 } }
if (-not (Test-Path "${Data}_manifest.json")) {
    "=== E-V38 step 0: download the missing COCO images and build the crop cache ($Images images)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev38_data.py --images $Images 2>&1 | Tee-Object -FilePath $log -Append
    if (-not (Test-Path "${Data}_manifest.json")) {
        "=== stopped: the crop cache was not completed (see the message above). Run the same command again: only what is missing is fetched." | Tee-Object -FilePath $log -Append
        exit 1
    }
}

function UtdTable {
    $ck = @()
    foreach ($n in @("A", "B", "C", "D", "E", "F", "G")) { if (Test-Path "$Out\ckpt\$n\final.pt") { $ck += "$n=$Out\ckpt\$n" } }
    if ($ck.Count -eq 0) { "no finished run yet" | Tee-Object -FilePath $log -Append; return }
    "=== E-V38 UTD take 1 (development): $($ck.Count) new model(s) against orig and up25  $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev38_utd_eval.py --sessions ..\..\data\live_sessions\rt_v01b_20261212 --out $Out `
        --reuse "orig=work\ev26_cand\utd_FD_seed417.npz" "up25=work\ev37_ft\utd\utd_up25.npz" --ckpt @ck 2>&1 | Tee-Object -FilePath $log -Append
}

if ($EvalOnly) { UtdTable; exit }
if ($Confirm) {
    # take 3 was used once before (E-V37: orig against up25), never for tuning; this is its second use and is reported as such
    $ck = "$Out\ckpt\$Confirm"
    if (-not (Test-Path "$ck\final.pt")) { "no finished run named $Confirm in $Out\ckpt"; exit 1 }
    $kind = (& $py -c "import json; print(json.load(open(r'$ck\arch.json'))['kind'])" | Out-String).Trim()
    if (-not $kind) { "could not read $ck\arch.json"; exit 1 }
    $here = (Get-Location).Path
    $log = "$Out\run_ev38_confirm_${Confirm}_log.txt"          # its own log: the training window may still be writing run_ev38_log.txt
    $flog = "$here\$log"
    $o = "data\live_sessions\rt_v01e_t3_${Confirm}_track"
    "=== E-V38 confirm: live engine, UTD take 3, track, model $Confirm ($kind)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    Push-Location ..\..
    if (Test-Path "$o\rt_v01b_summary.json") { "exists, skip $o" | Tee-Object -FilePath $flog -Append }
    else {
        & $py -m motion_core.rt_batch --run --sets utd --utd-subjects 1 2 3 4 5 6 7 8 --utd-trials 3 --hpm-ckpt "$here\$ck\final.pt" --hpm-kind $kind --hpm-select track --out $o 2>&1 | Tee-Object -FilePath $flog -Append
    }
    Pop-Location
    $ls = "..\..\data\live_sessions"
    $cmp = @("$ls\rt_v01e_t3_${Confirm}_track", "$ls\rt_v01d_t3_up25_track", "$ls\rt_v01d_t3_orig_track")
    "=== E-V38 confirm: left/right, collapse, contact vs Kinect (take 3)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev32_session_eval.py --sessions @cmp 2>&1 | Tee-Object -FilePath $log -Append
    "=== E-V38 confirm: position vs Kinect (take 3)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    & $py ev36_position_eval.py --sessions @cmp 2>&1 | Tee-Object -FilePath $log -Append
    "=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
    exit
}
if (-not $SkipPilot) {
    "=== E-V38 pilot: present net against the larger net, 4,000 steps each on the first 5,000 images  $(Get-Date)" | Tee-Object -FilePath $log -Append
    $p0 = $def["P0"]; $p1 = $def["P1"]
    & $py ev38_train.py --data $Data --dev work\pose_coco5000 --out $Out --eval-every 2000 --run $p0 --run $p1 2>&1 | Tee-Object -FilePath $log -Append
}
if ((Test-Path "$Out\protocol_P0.json") -and (Test-Path "$Out\protocol_P1.json")) {
    # guard: if the larger net is clearly worse than the present net on the same small budget, do not spend hours on it
    & $py -c "import json,sys; a=json.load(open(r'$Out\protocol_P0.json'))['after']; b=json.load(open(r'$Out\protocol_P1.json'))['after']; d=b['coco_dev']['pck01']-a['coco_dev']['pck01']; e=b['select']['pck01']-a['select']['pck01']; print('pilot: larger net minus present net, PCK@0.1: COCO dev %+.3f, kept-aside people %+.3f' % (d, e)); sys.exit(3 if (d < -0.03 and e < -0.03) else 0)" 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -eq 3) {
        "=== the larger net was clearly worse in the pilot: only the runs with the present net (B, E) are done now. Please send this log." | Tee-Object -FilePath $log -Append
        $Runs = @($Runs | Where-Object { $_ -in @("B", "E") })
    }
}
foreach ($r in $Runs) {
    "=== E-V38 run $r  $(Get-Date)" | Tee-Object -FilePath $log -Append
    $spec = $def[$r]
    & $py ev38_train.py --data $Data --dev work\pose_coco5000 --out $Out --run $spec 2>&1 | Tee-Object -FilePath $log -Append
    if ($r -notin @("P0", "P1")) { UtdTable }
}
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
