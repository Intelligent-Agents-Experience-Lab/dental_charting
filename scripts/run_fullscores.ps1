# Full 32-class score vectors for the two FDI detectors (second review, Issue D). Inference only, no training.
# Usage (PowerShell, from anywhere):  powershell -ExecutionPolicy Bypass -File scripts\run_fullscores.ps1
# Writes outputs\detector_charts\fdi_maskrcnn_full\*.json and fdi_yolo26_full\*.json (4 sets each) and checks that
# the top class and score of every box are identical to the earlier detection files. Safe to restart.
# Never run on the 213 reader-study images: none of the sets below contains them.
param([string]$ProjectRoot = 'D:\papers\Dental_Charting')

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $ProjectRoot
$logDir = Join-Path $ProjectRoot 'outputs\runbooks\fullscores'
$null = New-Item -ItemType Directory -Path $logDir -Force
$log = Join-Path $logDir 'run.log'
$mask = 'outputs/checkpoints/segmenter/b3_maskrcnn_r50_fdi32_baseline/epoch_030.pt'
$yolo = 'outputs/checkpoints/yolo/fdi32_yolo26m/weights/best.pt'
$sets = @(
    @('selection233', 'datasets/derived/unified_coco/v0.1.0/instances_calibration.json', 'datasets/derived/unified_coco/v0.1.0', @('--fdi-state', 'E')),
    @('test265', 'datasets/derived/test_sets/v1/instances_test_chart.json', 'datasets/derived/unified_coco/v0.1.0', @()),
    @('doctor100', 'outputs/metrics/anatomy/fdi_normals_doctor_v1_coco.json', '.', @()),
    @('karachi248', 'datasets/derived/aku_opg250/v0.1.1/instances_all.json', 'datasets/derived/aku_opg250/v0.1.1', @())
)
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
foreach ($f in @($mask, $yolo)) { if (-not (Test-Path $f)) { Say "MISSING $f"; exit 1 } }
foreach ($d in @(@('fdi_maskrcnn', 'maskrcnn', $mask, @()), @('fdi_yolo26', 'yolo', $yolo, @('--imgsz', '1280')))) {
    foreach ($s in $sets) {
        $out = "outputs/detector_charts/$($d[0])_full/$($s[0]).json"
        if (Test-Path $out) { Say "SKIP  $out (exists)"; continue }
        Run "$($d[0])_$($s[0])" (@('-u', 'scripts/detect_chart_sets_fullscores.py', '--backend', $d[1], '--checkpoint', $d[2],
            '--annotations', $s[1], '--image-root', $s[2], '--output', $out,
            '--compare', "outputs/detector_charts/$($d[0])/$($s[0]).json") + $s[3] + $d[3])
    }
}
Say "Done. Tell Claude 'fullscores done'; the files are read from outputs\detector_charts\*_full."
