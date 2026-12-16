param(
    [string]$ProjectRoot = (Get-Location).Path
)

$ErrorActionPreference = "Stop"
$packageRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$schemaSource = Join-Path $packageRoot "schemas"
$scriptSource = Join-Path $packageRoot "validate_v1_1_contract_v0_2.py"
$schemaTarget = Join-Path $ProjectRoot "schemas\v1.1_v0.2"
$scriptTarget = Join-Path $ProjectRoot "scripts\validate_v1_1_contract_v0_2.py"

if (!(Test-Path -LiteralPath (Join-Path $ProjectRoot "data\processed\v1"))) {
    throw "ProjectRoot下未找到 data\processed\v1，请确认ProjectRoot指向TangPoetry-RAG项目根目录。"
}
if (!(Test-Path -LiteralPath $schemaSource)) { throw "安装包缺少schemas目录。" }
if (!(Test-Path -LiteralPath $scriptSource)) { throw "安装包缺少合同验证器。" }
if (Test-Path -LiteralPath $schemaTarget) { throw "目标目录已存在：$schemaTarget。为防止覆盖，安装已停止。" }
if (Test-Path -LiteralPath $scriptTarget) { throw "目标脚本已存在：$scriptTarget。为防止覆盖，安装已停止。" }

$stageRoot = Join-Path $env:TEMP ("TangPoetry_V1_1_V0_2_Install_" + [guid]::NewGuid().ToString("N"))
$stageSchema = Join-Path $stageRoot "schemas"
$stageScript = Join-Path $stageRoot "validate_v1_1_contract_v0_2.py"
New-Item -ItemType Directory -Path $stageSchema -Force | Out-Null

try {
    Write-Host "1. 暂存Schema文件..." -ForegroundColor Cyan
    Copy-Item -Path (Join-Path $schemaSource "*") -Destination $stageSchema -Recurse
    Copy-Item -LiteralPath $scriptSource -Destination $stageScript

    Write-Host "2. 验证19个Schema..." -ForegroundColor Cyan
    python (Join-Path $stageSchema "validate_v1_1_schemas.py")
    if ($LASTEXITCODE -ne 0) { throw "Schema语法验证失败，未安装到项目目录。" }

    Write-Host "3. 检查合同验证器语法..." -ForegroundColor Cyan
    python -m py_compile $stageScript
    if ($LASTEXITCODE -ne 0) { throw "Python语法检查失败，未安装到项目目录。" }

    if (!(Test-Path -LiteralPath (Split-Path -Parent $schemaTarget))) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $schemaTarget) -Force | Out-Null
    }
    if (!(Test-Path -LiteralPath (Split-Path -Parent $scriptTarget))) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $scriptTarget) -Force | Out-Null
    }

    Write-Host "4. 安装到项目目录..." -ForegroundColor Cyan
    Move-Item -LiteralPath $stageSchema -Destination $schemaTarget
    try {
        Move-Item -LiteralPath $stageScript -Destination $scriptTarget
    }
    catch {
        if (Test-Path -LiteralPath $schemaTarget) { Remove-Item -LiteralPath $schemaTarget -Recurse -Force }
        throw
    }

    Write-Host "V1.1 Schema V0.2安装完成。" -ForegroundColor Green
    Write-Host "Schema目录：$schemaTarget"
    Write-Host "验证器：$scriptTarget"
}
finally {
    if (Test-Path -LiteralPath $stageRoot) { Remove-Item -LiteralPath $stageRoot -Recurse -Force }
}
