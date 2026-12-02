param(
    [Parameter(Mandatory)] [string]$Project,
    [Parameter(Mandatory)] [string]$Video,
    [Parameter(Mandatory)] [string]$Teacher,
    [Parameter(Mandatory)] [string]$Detector,
    [Parameter(Mandatory)] [string]$ResNet18,
    [Parameter(Mandatory)] [string]$OrtDirectory,
    [Parameter(Mandatory)] [string]$Output,
    [string]$CondaEnvs = "$env:USERPROFILE\miniconda3\envs"
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$basePath = $env:Path
$sourceDir = $PSScriptRoot
$Project = (Resolve-Path -LiteralPath $Project).Path
foreach ($var in 'Video','Teacher','Detector','ResNet18','OrtDirectory') {
    Set-Variable $var (Resolve-Path -LiteralPath (Get-Variable $var -ValueOnly)).Path
}
if (Test-Path -LiteralPath $Output) { throw 'Choose a new output directory for this run.' }
$Output = (New-Item -ItemType Directory -Path $Output).FullName
$prep = Join-Path $CondaEnvs 'ai_ml_final'
$torch = Join-Path $CondaEnvs 'mnist'
$py = Join-Path $Output 'env\Scripts\python.exe'
function Check-Run($exe, [array]$cmdArgs) {
    & $exe -B @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Exit $LASTEXITCODE from $($cmdArgs[0])" }
}
function Prep([array]$cmdArgs) {
    $env:Path = "$prep\Library\bin;$prep;$basePath"
    $env:PYTHONPATH = $OrtDirectory
    Check-Run "$prep\python.exe" $cmdArgs
}
function Learn([array]$cmdArgs) {
    $env:Path = "$torch\Library\bin;$torch;$basePath"
    $env:PYTHONPATH = ''
    Check-Run $py $cmdArgs
}
$oldPythonPath = $env:PYTHONPATH
Push-Location $Output
try {
    Check-Run "$torch\python.exe" @('-m','venv','--without-pip','--system-site-packages','env')
    $pilot = Join-Path $Project 'access_dance_final\hpm_pose'
    $report = Join-Path $Project 'access_dance_final\report\hpm_pose_pilot'
    $prov = Join-Path $Project 'access_dance_final\report\rgb_hpm_development\provenance\rgb_manifest.json'
    Prep @("$pilot\capture_frames.py",'--project',$Project,'--video',$Video,'--provenance',$prov,'--out','pilot_frames.npz')
    Learn @("$pilot\find_subject.py",'--frames','pilot_frames.npz','--weights',$Detector,'--out','pilot_boxes.npz')
    Prep @("$pilot\compare_pose.py",'--project',$Project,'--frames','pilot_frames.npz','--boxes','pilot_boxes.npz','--model',$Teacher,'--reference',"$report\reference_2d.csv",'--out','track_a_replay')
    Prep @("$sourceDir\prepare.py",'collect',$Project,'data',$Video)
    Learn @("$pilot\find_subject.py",'--frames','data\frames.npz','--weights',$Detector,'--out','data\boxes.npz')
    Prep @("$sourceDir\prepare.py",'label',$Project,'data',$Teacher)
    foreach ($seed in 416,417,418) {
        $suffix = if ($seed -eq 416) { '' } else { "_$seed" }
        foreach ($kind in 'square','roundtrip','hex','transfer') {
            $argsList = @("$sourceDir\train.py",$kind,'data\manifest.json',"runs$suffix\$kind",'--seed',"$seed",'--device','cpu')
            if ($kind -eq 'transfer') { $argsList += @('--weights',$Detector) }
            Learn $argsList
        }
        Learn @("$sourceDir\evaluate.py",'data\manifest.json',"runs$suffix",'track_a_replay',"evaluated$suffix")
    }
    Learn @("$sourceDir\infer.py",'runs\hex\epoch_014.pt','data\rgb\02328.png','single_image_check')
    Learn @("$sourceDir\synthetic.py",'synthetic')
    Learn @("$sourceDir\train.py",'square','synthetic\manifest.json','synthetic_run','--epochs','8','--device','cpu')
    Learn @("$sourceDir\diagnostics.py",'.')
    Learn @("$sourceDir\subpixel.py",'.')
    Prep @("$sourceDir\action_bridge.py",'collect',$Project,'action',$Video)
    Learn @("$pilot\find_subject.py",'--frames','action\frames.npz','--weights',$Detector,'--out','action\boxes.npz')
    Prep @("$sourceDir\action_bridge.py",'prepare',$Project,'action',$Teacher)
    Learn @("$sourceDir\action_bridge.py",'classify',$Project,'action','runs','--manifest','data\manifest.json')
    Learn @("$sourceDir\fusion.py",$Project,'action',$ResNet18)
} finally {
    Pop-Location
    $env:Path = $basePath
    $env:PYTHONPATH = $oldPythonPath
}
