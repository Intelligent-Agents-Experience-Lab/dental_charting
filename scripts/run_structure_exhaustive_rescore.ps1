# Rescore the chart methods on boxes from the structure detector retrained on exhaustively boxed radiographs (b4).
# Run after: python -u scripts/train_segmenter.py --config configs/segmentation/maskrcnn_r50_heldout_exhaustive.yaml
# The first scoring (outputs/metrics/detector_charts) is kept; results go to outputs/metrics/detector_charts_exhaustive.
param([string]$ProjectRoot = 'D:\papers\Dental_Charting')

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $ProjectRoot
$logDir = Join-Path $ProjectRoot 'outputs\runbooks\detector_charts'
$log = Join-Path $logDir 'rescore_exhaustive.log'
$ckpt = 'outputs/checkpoints/segmenter/b4_maskrcnn_r50_structure_heldout_exhaustive/epoch_030.pt'
$evalCfg = 'configs/anatomy/detector_chart_evaluation_exhaustive.yaml'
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

if (-not (Test-Path $ckpt)) { Say "MISSING $ckpt (training not finished)"; exit 1 }
foreach ($s in $sets) {
    $out = "outputs/detector_charts/structure_exhaustive/$($s[0]).json"
    if (Test-Path $out) { Say "SKIP  $($s[0]) (exists)"; continue }
    Run "detect_structure_exhaustive_$($s[0])" (@('-u', 'scripts/detect_chart_sets.py', '--backend', 'maskrcnn', '--checkpoint', $ckpt,
        '--annotations', $s[1], '--image-root', $s[2], '--output', $out) + $s[3])
}
if (-not (Test-Path 'outputs/metrics/detector_charts_exhaustive/selection.json')) {
    Run 'select_exhaustive' @('-u', 'scripts/evaluate_detector_charts.py', '--config', $evalCfg, '--stage', 'select')
}
Run 'final_exhaustive' @('-u', 'scripts/evaluate_detector_charts.py', '--config', $evalCfg, '--stage', 'final')
Say "Results: outputs/metrics/detector_charts_exhaustive/final.json and final.csv"
