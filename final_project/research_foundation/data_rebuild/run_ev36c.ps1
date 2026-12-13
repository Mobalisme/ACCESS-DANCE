# E-V36c: the self-filmed webcam clips (run_webcam.ps1) -> wrist-band reference -> estimators on the same frames -> scores.
# Rules were fixed before the filming (EXPERIMENTS E-V36c): session A = development (band colours are learned here),
# session B = evaluation (band settings frozen from A, scored once).  Wrists only; MediaPipe is the yardstick.
# Nothing existing is changed.  New files only:
#   data\own_recordings\<session>\bands\                 band centres per frame, settings, check sheets (stay on this PC)
#   data\live_sessions\own_<session>\<model>\<clip>\     keypoints of each model on the recorded frames (no video is written)
#   work\ev36c\<session>\                                ev36c_scores.json, log
# Run from research_foundation\data_rebuild:
#   powershell -ExecutionPolicy Bypass -File run_ev36c.ps1 -Session 20261213_A                      development session
#   powershell -ExecutionPolicy Bypass -File run_ev36c.ps1 -Session 20261213_B -From 20261213_A     evaluation session (settings of A)
# Options:  -Models orig,A          only these models (default: every one of orig, up25, adapt, A, S1 whose checkpoint is on this PC)
#           -Kinds probe,test       clips to score (default probe)
#           -BandsOnly              only the band reference (quick; look at the *_sheet.jpg files in the bands folder)
#           -ScoreOnly              no new model runs, only the scoring of what is there
#           -Tag v2                 another attempt of the band reference in bands_v2 (session A only; nothing is overwritten)
#           -AllowPrior             go on when the band colours could not be learned (result flagged)
param([string]$Session = "", [string]$From = "", [string[]]$Models = @(), [string[]]$Kinds = @("probe"), [string]$Tag = "",
      [switch]$BandsOnly, [switch]$ScoreOnly, [switch]$AllowPrior)
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$rec = "..\..\data\own_recordings"
if (-not $Session) { "usage: powershell -ExecutionPolicy Bypass -File run_ev36c.ps1 -Session <folder in data\own_recordings, e.g. 20261213_A>"; exit 1 }
$S = "$rec\$Session"
if (-not (Test-Path "$S\clips.csv")) { "no session folder with clips.csv: $S"; exit 1 }
$out = "work\ev36c\$Session"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = "$out\run_ev36c_log.txt"
$bands = "bands"
if ($Tag) { $bands = "bands_$Tag" }
$Kinds = @($Kinds | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$Models = @($Models | ForEach-Object { $_ -split "," } | Where-Object { $_ })

if (-not $ScoreOnly) {
    "=== E-V36c band reference, session $Session  $(Get-Date)" | Tee-Object -FilePath $log -Append
    if ($From) {
        $set = "$rec\$From\bands\band_settings.json"
        if (-not (Test-Path $set)) { "no band settings of the development session: $set  (run this script for $From first)" | Tee-Object -FilePath $log -Append; exit 1 }
        if ($Tag) { "-Tag is for the development session only (the evaluation session uses the frozen settings once)"; exit 1 }
        & $py band_ref.py --session $S --settings $set 2>&1 | Tee-Object -FilePath $log -Append
    } else {
        $opt = @("band_ref.py", "--session", $S, "--calibrate")
        if ($Tag) { $opt += @("--tag", $Tag) }
        if ($AllowPrior) { $opt += "--allow-prior" }
        & $py @opt 2>&1 | Tee-Object -FilePath $log -Append
    }
    if (-not (Test-Path "$S\$bands\band_summary.json")) {
        "=== stopped: no band reference was written (see the message above)." | Tee-Object -FilePath $log -Append
        exit 1
    }
}
if ($BandsOnly) { "band reference done: $S\$bands   (check sheets: *_sheet.jpg)"; exit }

$known = [ordered]@{
    "orig"  = "work\opstudy_20261211_v15\ckpt\FD_seed417\final.pt"
    "up25"  = "work\ev37_ft\ckpt\FD_seed417_up25\final.pt"
    "adapt" = "work\ev35_adapt\ckpt\FD_seed417_adapt\final.pt"
    "A"     = "work\ev38\ckpt\A\final.pt"
    "S1"    = "work\ev38b\ckpt\S1\final.pt"
}
$use = @()
if ($Models.Count -eq 0) {
    foreach ($k in $known.Keys) { if (Test-Path $known[$k]) { $use += "$k=$($known[$k])" } }
} else {
    foreach ($m in $Models) {
        if ($m -like "*=*") { $use += $m }
        elseif ($known.Contains($m)) {
            if (-not (Test-Path $known[$m])) { "checkpoint of $m is not on this PC: $($known[$m])"; exit 1 }
            $use += "$m=$($known[$m])"
        } else { "unknown model: $m   (known: $($known.Keys -join ', '); or give name=path\final.pt)"; exit 1 }
    }
}
if ($use.Count -eq 0) { "no model checkpoint found"; exit 1 }
"=== E-V36c estimators and scores, session $Session, clips: $($Kinds -join ' '), models: $($use -join '  ')  $(Get-Date)" | Tee-Object -FilePath $log -Append
$opt = @("ev36c_eval.py", "--session", $S, "--bands", $bands, "--out", "work\ev36c", "--kinds") + $Kinds + @("--models") + $use
if (-not $ScoreOnly) { $opt += "--run" }
& $py @opt 2>&1 | Tee-Object -FilePath $log -Append
"=== done $(Get-Date)   log: $log" | Tee-Object -FilePath $log -Append
