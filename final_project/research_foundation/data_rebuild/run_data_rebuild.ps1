param(
    [string]$PythonExe=(Join-Path $env:USERPROFILE 'miniconda3\envs\ai_ml_final\python.exe'),
    [switch]$Coco,
    [switch]$FullCocoImages,
    [ValidateRange(1,118287)][int]$TrainImages=192,
    [ValidateRange(1,5000)][int]$ValImages=64,
    [string]$CocoBase,
    [string]$UiwZip,
    [string]$UiwEntry,
    [string]$Babel,
    [string]$Catalog,
    [string]$Mapping,
    [string[]]$ProjectActions=@(),
    [string]$Videos,
    [string]$RecordingRegistry,
    [switch]$ExtractPseudo,
    [switch]$TrainSquare,
    [switch]$Teachers,
    [ValidateRange(1,5000)][int]$Steps=400,
    [ValidateRange(0,50000)][int]$FullSteps=0,
    [string]$Baseline=(Join-Path (Split-Path -Parent $PSScriptRoot) 'hpm_field_v4\runs\real_20261203_045929_462')
)
$ErrorActionPreference='Stop'
if (!(Test-Path -LiteralPath $PythonExe -PathType Leaf)) { throw "Missing Python: $PythonExe" }
if ($TrainSquare -and !$Coco) { throw 'Pass -Coco with -TrainSquare to provide the public training and evaluation inputs.' }
if ($FullCocoImages -and !$Coco) { throw 'Pass -Coco with -FullCocoImages.' }
$oldPath=$env:Path
$oldUtf8=$env:PYTHONUTF8
$environment=Split-Path -Parent $PythonExe
$run=Join-Path $PSScriptRoot ('work\run_'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
try {
    $env:Path=(Join-Path $environment 'Library\bin')+';'+$oldPath
    $env:PYTHONUTF8='1'
    & $PythonExe -B (Join-Path $PSScriptRoot 'test_data.py')
    if ($LASTEXITCODE -ne 0) { throw "Data adapter tests failed: $run" }
    $inventory=Join-Path (Split-Path -Parent $PSScriptRoot) 'evaluation\inventory.py'
    & $PythonExe -B $inventory (Join-Path $run 'project_inventory.json')
    if ($LASTEXITCODE -ne 0) { throw "Project inventory failed: $run" }

    # Keep metadata work usable even when a later network action is unavailable.
    $actionArgs=@('-B',(Join-Path $PSScriptRoot 'actions.py'),(Join-Path $run 'actions'))
    if ($Babel) { $actionArgs+=@('--babel',$Babel) }
    if ($Catalog) { $actionArgs+=@('--catalog',$Catalog) }
    if ($Mapping) { $actionArgs+=@('--mapping',$Mapping) }
    if ($ProjectActions.Count) { $actionArgs+=@('--project-actions')+$ProjectActions }
    & $PythonExe @actionArgs
    if ($LASTEXITCODE -ne 0) { throw "Action files could not be normalized: $run" }

    if ($Videos) {
        $videoArgs=@('-B',(Join-Path $PSScriptRoot 'recordings.py'),$Videos,(Join-Path $run 'recordings'))
        if ($RecordingRegistry) { $videoArgs+=@('--registry',$RecordingRegistry) }
        if ($ExtractPseudo) { $videoArgs+=@('--extract') }
        & $PythonExe @videoArgs
        if ($LASTEXITCODE -ne 0) { throw "Recording audit failed: $run" }
    }
    if ($Coco -or $UiwZip) {
        $poseDir=Join-Path $run 'pose'
        $poseArgs=@('-B',(Join-Path $PSScriptRoot 'pose_data.py'),$poseDir,'--train-images',$TrainImages,'--val-images',$ValImages)
        if ($Coco) { $poseArgs+=@('--coco') }
        if ($CocoBase) { $poseArgs+=@('--coco-base',$CocoBase) }
        if ($FullCocoImages) { $poseArgs+=@('--full-images') }
        if ($UiwZip) { $poseArgs+=@('--uiw-zip',$UiwZip) }
        if ($UiwEntry) { $poseArgs+=@('--uiw-entry',$UiwEntry) }
        & $PythonExe @poseArgs
        if ($LASTEXITCODE -ne 0) { throw "Dataset acquisition or conversion failed: $run" }
    }
    if ($TrainSquare) {
        $trainArgs=@('-B',(Join-Path $PSScriptRoot 'train_square.py'),$poseDir,(Join-Path $run 'square'),'--baseline',$Baseline,'--steps',$Steps)
        if ($Teachers) { $trainArgs+=@('--teachers') }
        if ($FullSteps -gt 0) { $trainArgs+=@('--full-steps',$FullSteps) }
        & $PythonExe @trainArgs
        if ($LASTEXITCODE -ne 0) { throw "Square experiment failed: $run" }
    }
    Write-Output $run
} finally {
    $env:Path=$oldPath
    $env:PYTHONUTF8=$oldUtf8
}
