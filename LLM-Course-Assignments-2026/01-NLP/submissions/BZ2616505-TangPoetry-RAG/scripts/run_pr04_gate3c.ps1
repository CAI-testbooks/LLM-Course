param([string]$ReviewRequests="")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (!$cmd) { throw "Python not found." }
    $python = $cmd.Source
}
foreach ($required in @(".\scripts\audit_pr04_gate3b_text_alignment.py",".\scripts\build_pr04_gate3b04_candidate_relations.py")) {
    if (!(Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing previously accepted module: $required" }
}
Write-Host "========== PR04 GATE 3C: UNIT TESTS =========="
& $python ".\tests\test_pr04_gate3c_adjudication_plan.py"
if ($LASTEXITCODE -ne 0) { throw "Gate 3C unit tests failed." }
$cli = @("--project-root",$repo)
if ($ReviewRequests) { $cli += @("--review-requests",$ReviewRequests) }
Write-Host "========== PR04 GATE 3C: ADJUDICATION POLICY AND GATE 4 PLAN =========="
& $python ".\scripts\build_pr04_gate3c_adjudication_plan.py" @cli
if ($LASTEXITCODE -ne 0) { throw "Gate 3C failed. Send complete console output; do not use partial results." }
