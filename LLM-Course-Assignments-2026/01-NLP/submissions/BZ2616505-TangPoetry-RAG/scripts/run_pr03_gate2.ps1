$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (!$pythonCommand) { throw "Python not found. Expected Python315 or python on PATH." }
    $python = $pythonCommand.Source
}

$processed = Join-Path $repoRoot "data\processed"
$gate1 = Get-ChildItem -LiteralPath $processed -Directory -Filter "pr03_gate1_*" |
    Sort-Object LastWriteTime -Descending |
    Where-Object { Test-Path (Join-Path $_.FullName "jiangxing_v1_regression\source_occurrences.jsonl") } |
    Select-Object -First 1
if (!$gate1) { throw "No PR03 Gate 1 regression folder found under data\processed." }

$inputDir = Join-Path $gate1.FullName "jiangxing_v1_regression"
$schemaDir = Join-Path $repoRoot "schemas\v1.1"
$builder = Join-Path $repoRoot "scripts\build_pr03_gate2_entities.py"
$validator = Join-Path $repoRoot "scripts\validate_v1_1_references.py"
if (!(Test-Path $schemaDir)) { throw "V1.1 schema directory not found: $schemaDir" }
if (!(Test-Path $builder)) { throw "Gate 2 builder not found: $builder" }
if (!(Test-Path $validator)) { throw "Existing V1.1 reference validator not found: $validator" }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outputDir = Join-Path $processed "pr03_gate2_$stamp"
$auditDir = Join-Path $outputDir "audit"

Write-Host "`n========== PR03 GATE 2: BUILD V1.1 KNOWLEDGE ENTITIES =========="
Write-Host "Gate 1 input: $inputDir"
Write-Host "Output: $outputDir"
& $python $builder --input-dir $inputDir --schema-dir $schemaDir --output-dir $outputDir
if ($LASTEXITCODE -ne 0) { throw "PR03 Gate 2 entity build failed with exit code $LASTEXITCODE." }

Write-Host "`n========== PR03 GATE 2: CROSS-FILE REFERENCE AUDIT =========="
& $python $validator --v1-data-dir $inputDir --v1-1-data-dir $outputDir --schema-dir $schemaDir --out-dir $auditDir
if ($LASTEXITCODE -ne 0) { throw "V1.1 cross-file reference audit failed with exit code $LASTEXITCODE." }

$audit = Get-ChildItem -LiteralPath $auditDir -File -Filter "v1_1_referential_integrity_audit_*.json" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (!$audit) { throw "Cross-file audit JSON report not found." }
$report = Get-Content -LiteralPath $audit.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
if ($report.summary.errors -ne 0) { throw "Cross-file audit has $($report.summary.errors) errors." }
if ($report.summary.v1_1_records -ne 2004) { throw "Unexpected V1.1 record count: $($report.summary.v1_1_records). Expected 2004." }
if ($report.summary.v1_1_files_loaded -ne 6) { throw "Unexpected V1.1 file count: $($report.summary.v1_1_files_loaded). Expected 6." }

Write-Host "`n========== PR03 GATE 2 PASSED =========="
Write-Host "TextSegment: 600"
Write-Host "SegmentationDecision: 400"
Write-Host "AuthorName: 2"
Write-Host "AttributionAssertion: 400"
Write-Host "TitleAssertion: 400"
Write-Host "Evidence: 202"
Write-Host "V1.1 records audited: $($report.summary.v1_1_records)"
Write-Host "Schemas checked: $($report.summary.schemas_checked)"
Write-Host "Errors: $($report.summary.errors)"
Write-Host "Status: $($report.summary.status)"
Write-Host "Evidence directory: $outputDir"
Write-Host "Audit report: $($audit.FullName)"
