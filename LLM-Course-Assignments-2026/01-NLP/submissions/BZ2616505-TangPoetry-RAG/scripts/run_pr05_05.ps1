param(
    [string]$Runtime = "D:\TangPoetry-RAG-runtime\pr05",
    [string]$Corpus = "D:\TangPoetry-RAG-runtime\pr05\corpus\pr05_02_20261221_223550_445",
    [string]$Index = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_03b",
    [string]$Hybrid = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_04",
    [string]$Output = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_05"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
if ((git branch --show-current) -ne "progress/pr05-rag-qa-system") { throw "PR05 branch mismatch." }
if ((git rev-parse HEAD) -ne "2e8cdd04a8d30e0d95550189abe8b835851da2df") { throw "PR05 baseline mismatch." }

$python = Join-Path $Runtime "venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath (Join-Path $Runtime "llama_server_path.txt") -Raw -Encoding UTF8).Trim()
$model = Join-Path $Runtime "models\BGE-M3-Q8_0\bge-m3-Q8_0.gguf"
foreach ($path in @($python,$server,$model,
    (Join-Path $Corpus "documents.jsonl"),(Join-Path $Corpus "chunks.jsonl"),
    (Join-Path $Corpus "pr05_02_report.json"),(Join-Path $Index "pr05_03b_report.json"),
    (Join-Path $Index "vectors.faiss"),(Join-Path $Index "vectors.sqlite3"),
    (Join-Path $Hybrid "hybrid.sqlite3"),(Join-Path $Hybrid "retrieval_diagnostics.json"),
    (Join-Path $Hybrid "pr05_04_report.json"),
    (Join-Path $repo "scripts\build_pr05_04_hybrid.py"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}

Write-Host "========== PR05-05 DEPENDENCY PREFLIGHT =========="
& $python -B -c "import sys,numpy,faiss,sqlite3,importlib.metadata as m; from opencc import OpenCC; assert sys.version_info[:2]==(3,12); assert m.version('numpy')=='2.2.6' and m.version('faiss-cpu')=='1.13.2' and m.version('opencc-python-reimplemented')=='0.1.7'; assert OpenCC('t2s').convert(chr(38748))==chr(38745); c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE t USING fts5(x)'); c.close(); print('FAISS',faiss.__version__,'SQLite',sqlite3.sqlite_version,'OpenCC and FTS5 OK')"
if ($LASTEXITCODE -ne 0) { throw "Accepted dependency validation failed." }

Write-Host "========== PR05-05 EVIDENCE TESTS =========="
& $python -X utf8 -B (Join-Path $repo "tests\test_pr05_05_evidence.py")
if ($LASTEXITCODE -ne 0) { throw "PR05-05 evidence tests failed." }

Write-Host "========== PR05-05 REAL-CORPUS EVIDENCE AND CITATION PACKS =========="
& $python -X utf8 -B (Join-Path $repo "scripts\build_pr05_05_evidence.py") --corpus $Corpus --indexdir $Index --hybriddir $Hybrid --model $model --server $server --output $Output
if ($LASTEXITCODE -ne 0) { throw "PR05-05 requires review. Keep all evidence and send console output." }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$zip = Join-Path $env:USERPROFILE "Downloads\TangPoetry_PR05_05_Evidence_$stamp.zip"
$evidence = @((Join-Path $Output "pr05_05_report.json"),(Join-Path $Output "evidence_packs.json"))
Compress-Archive -LiteralPath $evidence -DestinationPath $zip
Write-Host "Evidence directory: $Output"
Write-Host "Evidence ZIP: $zip"
Write-Host "PR05-05 EVIDENCE AND CITATION PACKS PASSED" -ForegroundColor Green
