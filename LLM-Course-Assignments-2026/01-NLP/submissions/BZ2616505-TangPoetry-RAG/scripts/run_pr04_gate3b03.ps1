param([string]$Gate3ADir="",[string]$Gate1Dir="")
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repo
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python315\python.exe"
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (!$cmd) { throw "Python not found." }
    $python = $cmd.Source
}
Write-Host "========== PR04 GATE 3B-03: UNIT TESTS =========="
& $python ".\tests\test_pr04_gate3b_text_alignment.py"
if ($LASTEXITCODE -ne 0) { throw "Gate 3B-03 unit tests failed." }
$cli = @("--project-root",$repo)
if ($Gate3ADir) { $cli += @("--gate3a-dir",$Gate3ADir) }
if ($Gate1Dir) { $cli += @("--gate1-dir",$Gate1Dir) }
Write-Host "========== PR04 GATE 3B-03: TEXT ALIGNMENT AUDIT =========="
& $python ".\scripts\audit_pr04_gate3b_text_alignment.py" @cli
if ($LASTEXITCODE -ne 0) { throw "Gate 3B-03 audit failed. Send complete console output." }
