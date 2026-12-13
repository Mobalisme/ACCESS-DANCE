# Guided webcam session for the self-filmed data (2026-12-13, E-V36c / data capture P0).
# The on-screen prompts (Korean) walk through the shot list; every clip becomes its own mp4 + json.
# Nothing existing is changed.  New folders only:
#   data\own_recordings\<date>_<session>\                    clips, clips.csv, session.json, capture_log.txt  (videos stay on this PC)
#   data\live_sessions\webcam_<date>_<session>_<posture>\    the two real-time runs (live engine on the webcam)
# Run from research_foundation\data_rebuild  (not while another GPU run is going: the real-time numbers would be wrong):
#   powershell -ExecutionPolicy Bypass -File run_webcam.ps1 -Session A      development set   (run it again to continue)
#   powershell -ExecutionPolicy Bypass -File run_webcam.ps1 -Session B      evaluation set: another top, camera moved a little
#   powershell -ExecutionPolicy Bypass -File run_webcam.ps1 -Session A -List     print the list only
#   powershell -ExecutionPolicy Bypass -File run_webcam.ps1 -Studio         start the web Studio on a free port
# Options:  -LeftBand blue -RightBand green    colours of the wrist bands (written into the records)
#           -Camera 1      another camera          -Countdown 8   seconds between SPACE and the start
#           -From A04      start at this clip      -Only probe,class   only these kinds (check, probe, class, pair, test, live)
#           -Bpm 100       metronome of the 'pair' clips (0 = none)     -SkipLive   leave out the two real-time runs
#           -Voice         also speak the prompts (untested)            -English    English prompts
#           -LiveCkpt work\ev38\ckpt\A\final.pt    model of the two real-time runs (default: seed 417; the kind is read from arch.json)
#           -Width 1280 -Height 720 -Fps 30      -Date 20261213 (continue the folder of an earlier day)
# (plain ".\run_webcam.ps1" is blocked by the execution policy on this PC, as for the other run_*.ps1 files)
param([string]$Session = "", [switch]$Studio, [switch]$List, [int]$Camera = 0, [int]$Width = 1280, [int]$Height = 720, [int]$Fps = 30,
      [string]$LeftBand = "", [string]$RightBand = "", [string]$Person = "P01", [string]$Only = "", [string]$From = "",
      [int]$Bpm = 100, [int]$Countdown = 8, [string]$Date = "", [int]$Rotate = 0, [int]$LiveSeconds = 120, [string]$LiveCkpt = "", [string]$LiveKind = "",
      [switch]$SkipLive, [switch]$Voice, [switch]$English)
$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = '1'
$py = "C:\Users\smsmv\miniconda3\envs\ai_ml_final\python.exe"
$root = (Resolve-Path "..\..").Path

if ($Studio) {
    $port = 0
    foreach ($p in 8000..8010) {
        try {
            $l = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, $p)
            $l.Start(); $l.Stop(); $port = $p; break
        } catch { }
    }
    if (-not $port) { "no free port between 8000 and 8010"; exit 1 }
    $env:STUDIO_PORT = "$port"
    "Studio: http://localhost:$port   (the browser opens by itself; Ctrl+C in this window stops the server)"
    Push-Location $root
    & $py web\serve.py
    Pop-Location
    exit
}

if (-not $Session) { "usage: powershell -ExecutionPolicy Bypass -File run_webcam.ps1 -Session A     (or -Session B, or -Studio)"; exit 1 }
$opt = @("own_capture.py", "--session", $Session, "--camera", "$Camera", "--width", "$Width", "--height", "$Height", "--fps", "$Fps",
         "--person", $Person, "--bpm", "$Bpm", "--countdown", "$Countdown", "--rotate", "$Rotate", "--live-seconds", "$LiveSeconds")
if ($LeftBand) { $opt += @("--left-band", $LeftBand) }
if ($RightBand) { $opt += @("--right-band", $RightBand) }
if ($Only) { $opt += @("--only", $Only) }
if ($From) { $opt += @("--from", $From) }
if ($Date) { $opt += @("--date", $Date) }
if ($LiveCkpt) {
    if (-not (Test-Path $LiveCkpt -PathType Leaf)) { "no such file: $LiveCkpt   (give the path of a final.pt, for example work\ev38\ckpt\A\final.pt)"; exit 1 }
    $opt += @("--live-ckpt", (Resolve-Path $LiveCkpt).Path)
}
if ($LiveKind) { $opt += @("--live-kind", $LiveKind) }
if ($SkipLive) { $opt += "--skip-live" }
if ($Voice) { $opt += "--voice" }
if ($English) { $opt += "--ascii" }
if ($List) { $opt += "--list" }
# not piped through Tee-Object: the Korean console text would be garbled; the tool writes its own capture_log.txt
& $py @opt
