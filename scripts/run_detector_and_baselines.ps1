# Detector-box evaluation and published-style numbering baselines, end to end on the GPU PC:
#   tests -> structure-detector boxes for 4 sets -> 32-class FDI baselines (Mask R-CNN, YOLO26): data, training,
#   boxes -> threshold selection on the selection set (233 held-out radiographs) -> one scoring of the 3 test sets.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File scripts\run_detector_and_baselines.ps1
#   -SkipYolo        leave out the YOLO26 baseline (otherwise `pip install ultralytics` must have been run)
#   -YoloBatch 8     lower it if YOLO runs out of GPU memory
# Safe to restart: finished steps are skipped; Mask R-CNN training resumes from its last epoch; the final test
# scoring runs once and refuses to overwrite its result.
# Never run on the 213 reader-study images: none of the sets below contains them.
param([string]$ProjectRoot = 'D:\papers\Dental_Charting', [switch]$SkipYolo, [int]$YoloBatch = 8)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $ProjectRoot
$logDir = Join-Path $ProjectRoot 'outputs\runbooks\detector_charts'
$null = New-Item -ItemType Directory -Path $logDir -Force
$log = Join-Path $logDir 'run.log'
$evalCfg = 'configs/anatomy/detector_chart_evaluation.yaml'
$structureCkpt = 'outputs/checkpoints/segmenter/b2_maskrcnn_r50_structure_heldout/epoch_030.pt'
$fdiCfg = 'configs/segmentation/maskrcnn_r50_fdi32_baseline.yaml'
$fdiRun = 'outputs/checkpoints/segmenter/b3_maskrcnn_r50_fdi32_baseline'
$yoloWeights = 'outputs/checkpoints/yolo/fdi32_yolo26m/weights/best.pt'
$metrics = 'outputs/metrics/detector_charts'

# name, annotations, image root, extra detect arguments
$sets = @(
    @('selection233', 'datasets/derived/unified_coco/v0.1.0/instances_calibration.json', 'datasets/derived/unified_coco/v0.1.0', @('--fdi-state', 'E')),
    @('test265', 'datasets/derived/test_sets/v1/instances_test_chart.json', 'datasets/derived/unified_coco/v0.1.0', @()),
    @('doctor100', 'outputs/metrics/anatomy/fdi_normals_doctor_v1_coco.json', '.', @()),
    @('karachi248', 'datasets/derived/aku_opg250/v0.1.1/instances_all.json', 'datasets/derived/aku_opg250/v0.1.1', @())
)

function Say([string]$text) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $text"
    Write-Host $line -ForegroundColor Cyan
    Add-Content -LiteralPath $log -Value $line
}

function Run([string]$stage, [string[]]$arguments) {
    Say "START $stage"
    $ErrorActionPreference = 'Continue'
    & python @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $logDir "$stage.log")
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { Say "FAILED $stage (exit $code). See $logDir\$stage.log"; exit $code }
    Say "DONE  $stage"
}

function Detect([string]$tag, [string]$backend, [string]$checkpoint, [string[]]$extra) {
    foreach ($s in $sets) {
        $out = "outputs/detector_charts/$tag/$($s[0]).json"
        if (Test-Path $out) { Say "SKIP  $tag $($s[0]) (exists)"; continue }
        Run "detect_$($tag)_$($s[0])" (@('-u', 'scripts/detect_chart_sets.py', '--backend', $backend, '--checkpoint', $checkpoint,
            '--annotations', $s[1], '--image-root', $s[2], '--output', $out) + $s[3] + $extra)
    }
}

Say "Python: $((Get-Command python).Source)"
foreach ($f in @($structureCkpt, 'outputs/runbooks/gap_alignment/gap_alignment_params.pt',
                 'outputs/checkpoints/anatomy/slot_chart_v1_heldout_cached_hash/latest.pt',
                 'outputs/checkpoints/anatomy/contextual_fdi_v1_heldout/latest.pt')) {
    if (-not (Test-Path $f)) { Say "MISSING $f"; exit 1 }
}
if (-not $SkipYolo) {
    $ErrorActionPreference = 'Continue'
    & python -c "import ultralytics" *> $null
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { Say "ultralytics is not installed: run 'pip install ultralytics' or pass -SkipYolo"; exit 1 }
}
if (Test-Path "$metrics/final.json") { Say "final.json already exists: nothing to do (move it aside only if a rerun is intended)"; exit 0 }
Run 'tests' @('-m', 'pytest', '-q', 'tests/test_detector_charts.py', 'tests/test_gap_alignment.py')

# 1. Structure detector (frozen; trained on instances_train_heldout, which contains none of these images)
Detect 'structure' 'maskrcnn' $structureCkpt @()

# 2. 32-class FDI baselines on the chart training split
if (-not (Test-Path 'datasets/derived/fdi_detector_baseline/v0.1.1/manifest.json')) {
    $prep = @('-u', 'scripts/prepare_fdi_detector_baseline.py')
    if ($SkipYolo) { $prep += '--no-yolo' }
    Run 'prepare_fdi_baseline' $prep
}
if (-not (Test-Path "$fdiRun/epoch_030.pt")) {
    $last = Get-ChildItem -Path $fdiRun -Filter 'epoch_*.pt' -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    $train = @('-u', 'scripts/train_segmenter.py', '--config', $fdiCfg)
    if ($last) { $train += @('--resume', $last.FullName); Say "resuming FDI Mask R-CNN from $($last.Name)" }
    Run 'train_fdi_maskrcnn' $train
}
Detect 'fdi_maskrcnn' 'maskrcnn' "$fdiRun/epoch_030.pt" @()
if (-not $SkipYolo) {
    if (-not (Test-Path $yoloWeights)) {
        Run 'train_fdi_yolo26' @('-u', 'scripts/train_yolo_fdi_baseline.py', '--batch', "$YoloBatch")
    }
    Detect 'fdi_yolo26' 'yolo' $yoloWeights @('--imgsz', '1280')
}

# 3. Thresholds chosen on the selection set only, then the test sets scored once
if (-not (Test-Path "$metrics/selection.json")) {
    Run 'select' @('-u', 'scripts/evaluate_detector_charts.py', '--config', $evalCfg, '--stage', 'select')
}
Run 'final' @('-u', 'scripts/evaluate_detector_charts.py', '--config', $evalCfg, '--stage', 'final')
Say "Results: $metrics\final.json and final.csv. Send me outputs\metrics\detector_charts and outputs\runbooks\detector_charts\run.log"
