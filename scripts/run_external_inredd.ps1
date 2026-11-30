# External test on InReDD-Dataset-PAN924, steps 1-4 of outputs\runbooks\external_inredd\PROTOCOL.md (GPU PC).
# Before running: download the PhysioNet files to datasets\raw\inredd_pan924\1.0.0 (images + the two combined JSON files).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_external_inredd.ps1
# Inference only; no model is trained or tuned. Detections are written once and never overwritten.
param([string]$ProjectRoot = 'D:\papers\Dental_Charting')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $ProjectRoot
$logDir = Join-Path $ProjectRoot 'outputs\runbooks\external_inredd'
$null = New-Item -ItemType Directory -Path $logDir -Force
$log = Join-Path $logDir 'run.log'
$raw = 'datasets/raw/inredd_pan924/1.0.0'
$der = 'datasets/derived/inredd_pan924/v1'
function Say([string]$t) { $l = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $t"; Write-Host $l -ForegroundColor Cyan; Add-Content -LiteralPath $log -Value $l }
function Run([string]$stage, [string[]]$arguments) {
    Say "START $stage"
    $ErrorActionPreference = 'Continue'
    & python @arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath (Join-Path $logDir "$stage.log")
    $code = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($code -ne 0) { Say "FAILED $stage (exit $code). See $logDir\$stage.log"; exit $code }
    Say "DONE  $stage"
}
if (-not (Test-Path "$raw")) { Say "MISSING $raw : download the PhysioNet files first"; exit 1 }
# 1. convert (stops on any unrecognised label)
if (-not (Test-Path "$der/instances_all.json")) { Run 'convert' @('-u', 'scripts/convert_inredd.py', '--raw', $raw, '--out', $der) }
# 2. near-duplicate check against all development images
if (-not (Test-Path "$logDir/near_duplicates.csv")) {
    Run 'near_duplicates' @('-u', 'scripts/near_duplicate_check.py', '--external', "$der/images",
        '--development', 'datasets/derived/unified_coco/v0.1.0/images', 'datasets/derived/aku_opg250/v0.1.1/images',
        'datasets/dental_charting_fdi_normals_doctor', 'datasets/doctor_annotation_batch2',
        '--out', "$logDir/near_duplicates.csv")
}
# 3. structure detector (b4) and YOLO26m with full class scores
$s = 'outputs/detector_charts/structure_exhaustive/inredd924.json'
if (-not (Test-Path $s)) {
    Run 'detect_structure' @('-u', 'scripts/detect_chart_sets.py', '--backend', 'maskrcnn',
        '--checkpoint', 'outputs/checkpoints/segmenter/b4_maskrcnn_r50_structure_heldout_exhaustive/epoch_030.pt',
        '--annotations', "$der/instances_all.json", '--image-root', $der, '--output', $s)
}
$y = 'outputs/detector_charts/fdi_yolo26_full/inredd924.json'
if (-not (Test-Path $y)) {
    Run 'detect_yolo_full' @('-u', 'scripts/detect_chart_sets_fullscores.py', '--backend', 'yolo',
        '--checkpoint', 'outputs/checkpoints/yolo/fdi32_yolo26m/weights/best.pt', '--imgsz', '1280',
        '--annotations', "$der/instances_all.json", '--image-root', $der, '--output', $y)
}
Say "Done. Check $logDir\near_duplicates.csv (mark confirmed duplicates), then tell Claude 'inredd ready'."
