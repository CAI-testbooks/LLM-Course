param(
    [string]$InputDir = "",
    [string]$EvidenceDir = (Join-Path $env:USERPROFILE "Downloads")
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (!$cmd) { throw "Python not found." }
    $python = $cmd.Source
}
if (!$InputDir) { $InputDir = Join-Path $repo "data\processed\v1" }
foreach ($required in @(
    ".\scripts\audit_pr04_gate3b_text_alignment.py",
    ".\scripts\build_pr04_gate3b04_candidate_relations.py",
    ".\scripts\build_pr04_gate3c_adjudication_plan.py",
    ".\scripts\build_pr04_gate4_work_entities.py"
)) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Missing previously accepted module: $required"
    }
}
foreach ($name in @("source_datasets.jsonl","source_records.jsonl","source_occurrences.jsonl","text_versions.jsonl","work_candidates.jsonl")) {
    if (!(Test-Path -LiteralPath (Join-Path $InputDir $name) -PathType Leaf)) { throw "Missing full V1.0 input: $InputDir\$name" }
}
Write-Host "========== PR04 GATE 5: UNIT AND FOCUSED REAL-DATA REGRESSION TESTS =========="
& $python ".\tests\test_pr04_gate5_full_corpus.py"
if ($LASTEXITCODE -ne 0) { throw "Gate 5 regression tests failed." }
Write-Host "========== PR04 GATE 5: FULL-CORPUS ENTITY MATERIALIZATION =========="
Write-Host "Full input: $InputDir"
Write-Host "All raw records, V1.0 and V1.1 schemas, source hashes and references will be checked. This may take several minutes or longer. Do not interrupt."
& $python ".\scripts\build_pr04_gate5_full_corpus.py" --project-root $repo --input-dir $InputDir --export-dir $EvidenceDir
if ($LASTEXITCODE -ne 0) { throw "Gate 5 failed. Send complete console output; do not use partial results." }
