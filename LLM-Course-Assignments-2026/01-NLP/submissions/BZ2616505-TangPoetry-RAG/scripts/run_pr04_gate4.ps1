param([string]$EvidenceDir = (Join-Path $env:USERPROFILE "Downloads"))
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (!$cmd) { throw "Python not found." }
    $python = $cmd.Source
}
foreach ($required in @(
    ".\scripts\audit_pr04_gate3b_text_alignment.py",
    ".\scripts\build_pr04_gate3b04_candidate_relations.py",
    ".\scripts\build_pr04_gate3c_adjudication_plan.py",
    ".\scripts\validate_v1_1_references.py"
)) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Missing previously accepted module: $required"
    }
}
Write-Host "========== PR04 GATE 4: UNIT AND SCHEMA TESTS =========="
& $python ".\tests\test_pr04_gate4_work_entities.py"
if ($LASTEXITCODE -ne 0) { throw "Gate 4 unit tests failed." }
Write-Host "========== PR04 GATE 4: PROVISIONAL SOURCE-BOUNDED ENTITY MATERIALIZATION =========="
& $python ".\scripts\build_pr04_gate4_work_entities.py" --project-root $repo --export-dir $EvidenceDir
if ($LASTEXITCODE -ne 0) { throw "Gate 4 failed. Send complete console output; do not use partial results." }
