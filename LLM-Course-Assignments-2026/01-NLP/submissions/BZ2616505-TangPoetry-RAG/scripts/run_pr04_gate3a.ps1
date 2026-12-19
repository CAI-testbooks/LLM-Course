param(
    [string]$Gate1Dir = "",
    [string]$Gate2Dir = ""
)
$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (!$pythonCommand) { throw "Python not found. Expected Python315 or python on PATH." }
    $python = $pythonCommand.Source
}
$schemaDir = Join-Path $repoRoot "schemas\v1.1"
$validator = Join-Path $repoRoot "scripts\validate_v1_1_references.py"
if (!(Test-Path -LiteralPath (Join-Path $schemaDir "candidate_decisions.schema.json"))) { throw "PR03 schema baseline is missing." }
if (!(Test-Path -LiteralPath $validator)) { throw "PR03 reference validator is missing." }

Write-Host "========== PR04 GATE 3A: UNIT TESTS =========="
& $python ".\tests\test_pr04_gate3_review.py"
if ($LASTEXITCODE -ne 0) { throw "Gate 3A unit tests failed." }

Write-Host "========== PR04 GATE 3A: VERIFIED INPUT REVIEW =========="
$cli = @("--project-root", $repoRoot)
if ($Gate1Dir) { $cli += @("--gate1-dir", $Gate1Dir) }
if ($Gate2Dir) { $cli += @("--gate2-dir", $Gate2Dir) }
& $python ".\scripts\build_pr04_gate3_review.py" @cli
if ($LASTEXITCODE -ne 0) { throw "Gate 3A was not passed. Send the complete error output for diagnosis." }
