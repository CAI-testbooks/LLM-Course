param(
    [string]$Runtime = "D:\TangPoetry-RAG-runtime\pr05",
    [string]$Corpus = "D:\TangPoetry-RAG-runtime\pr05\corpus\pr05_02_20261221_223550_445"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
if ((git branch --show-current) -ne "progress/pr05-rag-qa-system") {
    throw "PR05 branch mismatch."
}
$python = Join-Path $Runtime "venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath (Join-Path $Runtime "llama_server_path.txt") -Raw -Encoding UTF8).Trim()
foreach ($path in @($python,$server,(Join-Path $Corpus "pr05_02_report.json"),(Join-Path $Corpus "chunks.jsonl"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}
& $python -B (Join-Path $repo "tests\test_pr05_03a_embedding.py")
if ($LASTEXITCODE -ne 0) { throw "PR05-03A tests failed." }

$revision = "5acb8bca3a08db0f893e9c9f9a99861a095f2597"
$name = "bge-m3-Q8_0.gguf"
$expectedSize = [int64]634553760
$expectedHash = "950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167"
$modelDir = Join-Path $Runtime "models\BGE-M3-Q8_0"
New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
$model = Join-Path $modelDir $name
$partial = "$model.partial"
$url = "https://hf-mirror.com/gpustack/bge-m3-GGUF/resolve/$revision/$name"
if (!(Test-Path -LiteralPath $model)) {
    $attempt = 0
    $noProgress = 0
    while ($true) {
        $before = [int64]0
        if (Test-Path -LiteralPath $partial -PathType Leaf) {
            $before = (Get-Item -LiteralPath $partial).Length
        }
        if ($before -eq $expectedSize) { break }
        if ($before -gt $expectedSize -or $attempt -ge 20) { throw "Partial length or retry limit invalid." }
        $attempt++
        Write-Host ("Attempt {0}/20; resume at {1} bytes ({2}%)" -f $attempt,$before,[math]::Round(100*$before/$expectedSize,2))
        curl.exe --fail --location --connect-timeout 30 --speed-limit 1024 --speed-time 120 --continue-at - --output "$partial" "$url"
        $code = $LASTEXITCODE
        $after = [int64]0
        if (Test-Path -LiteralPath $partial -PathType Leaf) {
            $after = (Get-Item -LiteralPath $partial).Length
        }
        if ($after -lt $before -or $after -gt $expectedSize) { throw "Unexpected partial size." }
        if ($after -eq $expectedSize) { break }
        if ($code -notin @(0,5,6,7,18,28,35,52,55,56)) { throw "curl error $code; partial retained." }
        if ($after -eq $before) { $noProgress++ } else { $noProgress = 0 }
        if ($noProgress -ge 5) { throw "Repeated attempts without progress; partial retained." }
        Start-Sleep -Seconds 10
    }
    if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
        throw "Downloaded model SHA256 mismatch; partial retained."
    }
    Move-Item -LiteralPath $partial -Destination $model
}
if ((Get-Item -LiteralPath $model).Length -ne $expectedSize -or
    (Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
    throw "Model integrity verification failed."
}
Write-Host "[OK] BGE-M3 Q8_0 MODEL VERIFIED" -ForegroundColor Green

$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$output = Join-Path $Runtime "logs\pr05_03a_$stamp"
& $python -X utf8 -B (Join-Path $repo "scripts\probe_pr05_03_embedding.py") --server $server --model $model --corpus $Corpus --output $output
$code = $LASTEXITCODE
$report = Join-Path $output "pr05_03a_report.json"
if (Test-Path -LiteralPath $report -PathType Leaf) {
    Get-Content -LiteralPath $report -Raw -Encoding UTF8
}
Write-Host "Evidence directory: $output"
if ($code -ne 0) {
    $stderr = Join-Path $output "server_stderr.log"
    if (Test-Path -LiteralPath $stderr) { Get-Content -LiteralPath $stderr -Tail 40 }
    throw "PR05-03A requires review."
}
Write-Host "PR05-03A EMBEDDING PILOT PASSED" -ForegroundColor Green
