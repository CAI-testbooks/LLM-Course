param(
    [string]$Runtime = "D:\TangPoetry-RAG-runtime\pr05",
    [string]$Corpus = "D:\TangPoetry-RAG-runtime\pr05\corpus\pr05_02_20261221_223550_445",
    [string]$Index = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_03b",
    [string]$Output = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_04",
    [string]$Question = "",
    [string]$Title = "",
    [string]$Author = "",
    [string]$Quote = "",
    [string]$Dataset = "",
    [ValidateSet("hybrid","dense","bm25","structured")][string]$Mode = "hybrid"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
if ((git branch --show-current) -ne "progress/pr05-rag-qa-system") { throw "PR05 branch mismatch." }
if ((git rev-parse HEAD) -ne "2e8cdd04a8d30e0d95550189abe8b835851da2df") { throw "PR05 baseline mismatch." }
$python = Join-Path $Runtime "venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath (Join-Path $Runtime "llama_server_path.txt") -Raw -Encoding UTF8).Trim()
$model = Join-Path $Runtime "models\BGE-M3-Q8_0\bge-m3-Q8_0.gguf"
$requirements = Join-Path $repo "requirements\pr05_04.txt"
foreach ($path in @($python,$server,$model,$requirements,
    (Join-Path $Corpus "documents.jsonl"),(Join-Path $Corpus "chunks.jsonl"),
    (Join-Path $Corpus "pr05_02_report.json"),(Join-Path $Index "pr05_03b_report.json"),
    (Join-Path $Index "vectors.faiss"),(Join-Path $Index "vectors.sqlite3"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}
Write-Host "========== PR05-04 DEPENDENCY PREFLIGHT =========="
& $python -B -c "import sys,numpy,faiss,sqlite3,importlib.metadata as m; assert sys.version_info[:2]==(3,12); assert m.version('numpy')=='2.2.6' and m.version('faiss-cpu')=='1.13.2'; c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE t USING fts5(x)'); print('FAISS',faiss.__version__,'SQLite',sqlite3.sqlite_version,'FTS5 OK')"
if ($LASTEXITCODE -ne 0) { throw "Accepted FAISS/Python/FTS5 environment validation failed." }
$installed = & $python -B -c "import importlib.metadata as m; print(any(d.metadata['Name'].lower().replace('_','-')=='opencc-python-reimplemented' and d.version=='0.1.7' for d in m.distributions()))"
if ($LASTEXITCODE -ne 0) { throw "Cannot inspect OpenCC dependency." }
if ("$installed" -ne "True") {
    $uvExe = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
    if (!(Test-Path -LiteralPath $uvExe -PathType Leaf)) {
        $uv = Get-Command uv.exe -ErrorAction SilentlyContinue
        if (!$uv) { throw "uv.exe not found." }
        $uvExe = $uv.Source
    }
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $Runtime "python"
    $env:UV_CACHE_DIR = Join-Path $Runtime "cache"
    & $uvExe pip install --python $python --only-binary ":all:" --index-url "https://pypi.org/simple" -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "OpenCC dependency installation failed." }
}
& $python -X utf8 -B -c "from opencc import OpenCC; import importlib.metadata as m; assert m.version('opencc-python-reimplemented')=='0.1.7'; assert OpenCC('t2s').convert(chr(38748)+chr(22812)+chr(24605)) == chr(38745)+chr(22812)+chr(24605); print('OpenCC OK')"
if ($LASTEXITCODE -ne 0) { throw "OpenCC actual conversion test failed." }

$common = @("--server",$server,"--model",$model,"--corpus",$Corpus,"--indexdir",$Index,"--output",$Output)
if ($Question) {
    $queryArgs = @("--question",$Question,"--mode",$Mode)
    if ($Title) { $queryArgs += @("--title",$Title) }
    if ($Author) { $queryArgs += @("--author",$Author) }
    if ($Quote) { $queryArgs += @("--quote",$Quote) }
    if ($Dataset) { $queryArgs += @("--dataset",$Dataset) }
    & $python -X utf8 -B (Join-Path $repo "scripts\build_pr05_04_hybrid.py") query @common @queryArgs
    if ($LASTEXITCODE -ne 0) { throw "PR05-04 query failed." }
    return
}
Write-Host "========== PR05-04 UNIT AND SQLITE FTS5 TESTS =========="
& $python -X utf8 -B (Join-Path $repo "tests\test_pr05_04_hybrid.py")
if ($LASTEXITCODE -ne 0) { throw "Hybrid retrieval tests failed." }

Write-Host "========== PR05-04 FULL HYBRID RETRIEVAL =========="
& $python -X utf8 -B (Join-Path $repo "scripts\build_pr05_04_hybrid.py") build @common
if ($LASTEXITCODE -ne 0) { throw "PR05-04 requires review. Keep all evidence and send console output." }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$zip = Join-Path $env:USERPROFILE "Downloads\TangPoetry_PR05_04_Evidence_$stamp.zip"
$evidence = @((Join-Path $Output "pr05_04_report.json"),(Join-Path $Output "retrieval_diagnostics.json"))
Compress-Archive -LiteralPath $evidence -DestinationPath $zip
Write-Host "Evidence directory: $Output"
Write-Host "Evidence ZIP: $zip"
Write-Host "PR05-04 HYBRID RETRIEVAL PASSED" -ForegroundColor Green
