# E-V38 stage 2: the configuration chosen in stage 1 (run_ev38.ps1), trained longer on ALL COCO train2017 images
# with annotated people (56,599 images, about 2.8 times the 20,000 of stage 1).  Human COCO labels only.
# Nothing existing is changed.  New files only: work\ev38_data\trainall_*, work\ev38b\ (checkpoints, protocol_*.json, utd\, logs),
# and the downloaded COCO images in work\cache\coco2017\train2017 (existing images are never fetched again).
# Run from research_foundation\data_rebuild:
#   powershell -ExecutionPolicy Bypass -File run_ev38b.ps1 -DataOnly      step 0 only: download about 36,600 more images and build
#                                                                         the crop cache (about 30 min, no GPU; needs about 16 GB
#                                                                         of free disk, checked before anything is downloaded).
#                                                                         Can run while the stage-1 window is still training.
#   powershell -ExecutionPolicy Bypass -File run_ev38b.ps1                step 0 if still needed, then run S1 (kind and augmentation
#                                                                         of the stage-1 choice, 200,000 steps), then the UTD table.
#                                                                         Start this one only when stage 1 has finished (GPU).
#   powershell -ExecutionPolicy Bypass -File run_ev38b.ps1 -Name S2 -Kind FD@96x4u -Steps 300000      another stage-2 run
#   powershell -ExecutionPolicy Bypass -File run_ev38b.ps1 -EvalOnly      only the UTD table of the finished stage-2 runs
#   -Up 6     people with a raised wrist per batch of 16 (default 4, as in stage 1)
# A stopped training run continues from its last restart file (every 5,000 steps) when the same command is given again.
# The choice follows the stage-2 rule written in ev38b_utd_eval.py (fixed before the run): against the stage-1 model,
# UTD take 1 SELECT subjects with track, plus the COCO people held out in both stages.
param([switch]$DataOnly, [switch]$EvalOnly, [string]$Base = "", [string]$Name = "S1", [string]$Kind = "", [string]$Aug = "",
      [int]$Steps = 200000, [int]$Up = 4, [string]$Out = "work\ev38b", [string]$Stage1 = "work\ev38")
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = "$Out\run_ev38b_log.txt"
$dlog = "$Out\run_ev38b_data_log.txt"
$Data = "work\ev38_data\trainall"

if (-not (Test-Path "${Data}_manifest.json")) {
    if ($EvalOnly) { "the crop cache ${Data}_* is not there; nothing to evaluate yet"; exit 1 }
    "=== E-V38 stage 2, step 0: download the missing COCO images and build the crop cache of all images  $(Get-Date)" | Tee-Object -FilePath $dlog -Append
    # --allow-missing 5: an image the server keeps refusing (none of the first 20,000) is left out and listed in the manifest
    & $py ev38_data.py --images 0 --allow-missing 5 2>&1 | Tee-Object -FilePath $dlog -Append
    if (-not (Test-Path "${Data}_manifest.json")) {
        "=== stopped: the crop cache was not completed (see the message above). Run the same command again: only what is missing is fetched." | Tee-Object -FilePath $dlog -Append
        exit 1
    }
    "=== step 0 done $(Get-Date)   log: $dlog" | Tee-Object -FilePath $dlog -Append
} else {
    "crop cache of all images is there: ${Data}_manifest.json"
}
if ($DataOnly) { "data ready. Training: powershell -ExecutionPolicy Bypass -File run_ev38b.ps1   (when the stage-1 window has finished)"; exit }

if (-not (Test-Path "$Stage1\utd\ev38_utd_eval.json")) { "stage-1 table not found: $Stage1\utd\ev38_utd_eval.json"; exit 1 }
if (-not $Base) {
    $Base = (& $py -c "import json; print(json.load(open(r'$Stage1\utd\ev38_utd_eval.json', encoding='utf-8')).get('chosen') or '')" | Out-String).Trim()
}
if (-not $Base) { "stage 1 chose no model; give the one to beat with -Base <name>"; exit 1 }
$proto = "$Stage1\protocol_$Base.json"
if (-not (Test-Path $proto)) { "no protocol of the stage-1 model: $proto"; exit 1 }
if (-not $Kind) { $Kind = (& $py -c "import json; print(json.load(open(r'$proto', encoding='utf-8'))['run']['kind'])" | Out-String).Trim() }
if (-not $Aug) { $Aug = (& $py -c "import json; print(json.load(open(r'$proto', encoding='utf-8'))['run']['aug'])" | Out-String).Trim() }
if (-not $Kind -or -not $Aug) { "could not read kind / aug from $proto; give -Kind and -Aug"; exit 1 }

if (-not $EvalOnly) {
    "=== E-V38 stage 2: run $Name = $Kind, aug $Aug, $Steps steps on all images (to beat: stage-1 model $Base)  $(Get-Date)" | Tee-Object -FilePath $log -Append
    $run = "name=$Name,kind=$Kind,steps=$Steps,aug=$Aug,up=$Up"
    & $py ev38b_train.py --data $Data --dev work\pose_coco5000 --out $Out --run $run 2>&1 | Tee-Object -FilePath $log -Append
}

$ck = @()
if (Test-Path "$Out\ckpt") {
    foreach ($d in (Get-ChildItem "$Out\ckpt" -Directory)) {
        if (Test-Path "$Out\ckpt\$($d.Name)\final.pt") { $ck += "$($d.Name)=$Out\ckpt\$($d.Name)" }
    }
}
if ($ck.Count -eq 0) { "=== no finished stage-2 run yet (a stopped run continues with the same command)  $(Get-Date)" | Tee-Object -FilePath $log -Append; exit 1 }
"=== E-V38 stage 2, UTD take 1 (development): $($ck.Count) stage-2 model(s) against the stage-1 model $Base  $(Get-Date)" | Tee-Object -FilePath $log -Append
& $py ev38b_utd_eval.py --sessions ..\..\data\live_sessions\rt_v01b_20261212 --stage1 $Stage1 --out $Out --base $Base --ckpt @ck 2>&1 | Tee-Object -FilePath $log -Append
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
