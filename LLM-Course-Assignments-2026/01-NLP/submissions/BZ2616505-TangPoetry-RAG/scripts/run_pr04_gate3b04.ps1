param([string]$Gate1Dir="",[string]$Gate3ADir="",[string]$Gate3B03Dir="")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (!$cmd) { throw "Python not found." }
    $python = $cmd.Source
}
if (!(Test-Path -LiteralPath ".\scripts\audit_pr04_gate3b_text_alignment.py" -PathType Leaf)) {
    throw "Gate 3B-03 audit module is missing. Restore the already tested script."
}
Write-Host "========== PR04 GATE 3B-04: UNIT TESTS =========="
& $python ".\tests\test_pr04_gate3b04_candidate_relations.py"
if ($LASTEXITCODE -ne 0) { throw "Gate 3B-04 unit tests failed." }
$cli = @("--project-root",$repo)
if ($Gate1Dir) { $cli += @("--gate1-dir",$Gate1Dir) }
if ($Gate3ADir) { $cli += @("--gate3a-dir",$Gate3ADir) }
if ($Gate3B03Dir) { $cli += @("--gate3b03-dir",$Gate3B03Dir) }
Write-Host "========== PR04 GATE 3B-04: PROPOSED CANDIDATE RELATIONS =========="
& $python ".\scripts\build_pr04_gate3b04_candidate_relations.py" @cli
if ($LASTEXITCODE -ne 0) { throw "Gate 3B-04 failed. Send the complete console output; do not use partial results." }
