param([string]$Runtime = "D:\TangPoetry-RAG-runtime\pr05")
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $repo
$branch = git branch --show-current
if ($LASTEXITCODE -ne 0 -or $branch -ne "progress/pr05-rag-qa-system") { throw "PR05 branch mismatch." }
$head = git rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne "2e8cdd04a8d30e0d95550189abe8b835851da2df") { throw "PR05 baseline mismatch." }
$python = Join-Path $Runtime "venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath (Join-Path $Runtime "llama_server_path.txt") -Raw -Encoding UTF8).Trim()
$corpus = Join-Path $Runtime "corpus\pr05_02_20261221_223550_445"
$index = Join-Path $Runtime "indexes\pr05_03b"
$hybrid = Join-Path $Runtime "indexes\pr05_04"
$evidence = Join-Path $Runtime "indexes\pr05_05"
$generation = Join-Path $Runtime "logs\pr05_06_20261222_204211_969"
$oldLong = Join-Path $Runtime "logs\pr05_01d_20261221_220432_369"
$dialogue = Join-Path $Runtime "logs\pr05_07_20261222_215303_911"
$qwen = Join-Path $Runtime "models\Qwen2.5-7B-Instruct-Q4_K_M"
$embedding = Join-Path $Runtime "models\BGE-M3-Q8_0\bge-m3-Q8_0.gguf"
$spec = Join-Path $repo "docs\pr05\PR05_08_BENCHMARK_SPEC.json"
$manifest = Join-Path $repo "docs\pr05\PR05_07_ACCEPTED_OUTPUT_MANIFEST.json"
foreach ($path in @($python,$server,$embedding,$spec,$manifest,(Join-Path $dialogue "pr05_07_report.json"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing required accepted input: $path" }
}
Write-Host "========== PR05-08 DEPENDENCY PREFLIGHT =========="
& $python -B -c "import sys,numpy,faiss,sqlite3,importlib.metadata as m; from opencc import OpenCC; import fastapi,uvicorn; assert sys.version_info[:2]==(3,12); expected={'numpy':'2.2.6','faiss-cpu':'1.13.2','opencc-python-reimplemented':'0.1.7','fastapi':'0.115.12','uvicorn':'0.34.2','starlette':'0.46.2','pydantic':'2.11.4'}; assert all(m.version(k)==v for k,v in expected.items()); c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE t USING fts5(x)'); c.close(); print(expected)"
if ($LASTEXITCODE -ne 0) { throw "Accepted runtime dependency mismatch." }
Write-Host "========== PR05-08 ORACLE, BASELINE AND METRIC TESTS =========="
& $python -X utf8 -B (Join-Path $repo "tests\test_pr05_08_evaluation.py")
if ($LASTEXITCODE -ne 0) { throw "PR05-08 evaluation unit tests failed." }
$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$output = Join-Path $Runtime "logs\pr05_08_$stamp"
Write-Host "========== PR05-08 FROZEN GOLD AND PAIRED REAL EVALUATION =========="
Write-Host "Output directory: $output"
Write-Host "First verify the accepted PR05-07 artifacts and independently scan the corpus. Then run both arms for all 36 cases (72 system requests; some require no model call). No model download or reindexing."
& $python -X utf8 -B (Join-Path $repo "scripts\build_pr05_08_evaluation.py") `
    --corpus $corpus --indexdir $index --hybriddir $hybrid --evidencedir $evidence `
    --generation $generation --old-long $oldLong --embedding $embedding --server $server `
    --qwen-dir $qwen --dialogue $dialogue --spec $spec --accepted-manifest $manifest --output $output
$result = $LASTEXITCODE
if (Test-Path -LiteralPath $output -PathType Container) {
    $zip = Join-Path $env:USERPROFILE "Downloads\TangPoetry_PR05_08_Evidence_$stamp.zip"
    Compress-Archive -LiteralPath $output -DestinationPath $zip
    Write-Host "Evidence ZIP: $zip"
}
Write-Host "Evidence directory: $output"
if ($result -ne 0) { throw "PR05-08 requires review. Keep evidence and send the final report." }
Write-Host "PR05-08 PAIRED EVALUATION COMPLETED" -ForegroundColor Green
