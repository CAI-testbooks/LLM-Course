param(
    [switch]$Serve,
    [string]$Runtime = "D:\TangPoetry-RAG-runtime\pr05",
    [string]$Corpus = "D:\TangPoetry-RAG-runtime\pr05\corpus\pr05_02_20261221_223550_445",
    [string]$Index = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_03b",
    [string]$Hybrid = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_04",
    [string]$Evidence = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_05",
    [string]$Generation = "D:\TangPoetry-RAG-runtime\pr05\logs\pr05_06_20261222_204211_969",
    [string]$OldLong = "D:\TangPoetry-RAG-runtime\pr05\logs\pr05_01d_20261221_220432_369"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
if ((git branch --show-current) -ne "progress/pr05-rag-qa-system") { throw "PR05 branch mismatch." }
if ((git rev-parse HEAD) -ne "2e8cdd04a8d30e0d95550189abe8b835851da2df") { throw "PR05 baseline mismatch." }
$python = Join-Path $Runtime "venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath (Join-Path $Runtime "llama_server_path.txt") -Raw -Encoding UTF8).Trim()
$embedding = Join-Path $Runtime "models\BGE-M3-Q8_0\bge-m3-Q8_0.gguf"
$qwen = Join-Path $Runtime "models\Qwen2.5-7B-Instruct-Q4_K_M"
$requirements = Join-Path $repo "scripts\requirements_pr05_07.txt"
foreach ($path in @($python,$server,$embedding,$requirements,
    (Join-Path $qwen "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"),
    (Join-Path $qwen "qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf"),
    (Join-Path $Corpus "pr05_02_report.json"),(Join-Path $Index "pr05_03b_report.json"),
    (Join-Path $Hybrid "pr05_04_report.json"),(Join-Path $Evidence "pr05_05_report.json"),
    (Join-Path $Generation "pr05_06_report.json"),(Join-Path $OldLong "pr05_01d_report.json"),
    (Join-Path $repo "scripts\pr05_07_ui.html"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing accepted input: $path" }
}

Write-Host "========== PR05-07 DEPENDENCY PREFLIGHT =========="
$depCheck = "from importlib.metadata import version; import sys; expected={'fastapi':'0.115.12','uvicorn':'0.34.2','starlette':'0.46.2','pydantic':'2.11.4'}; assert all(version(k)==v for k,v in expected.items()); print(expected)"
& $python -B -c "from importlib.metadata import version,PackageNotFoundError; import sys; expected={'fastapi':'0.115.12','uvicorn':'0.34.2','starlette':'0.46.2','pydantic':'2.11.4'}; installed={d.metadata['Name'].lower():d.version for d in __import__('importlib.metadata',fromlist=['distributions']).distributions()}; sys.exit(0 if all(installed.get(k)==v for k,v in expected.items()) else 1)"
if ($LASTEXITCODE -ne 0) {
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    $uvExe = if ($uv) { $uv.Source } else {
        Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
    }
    if (!(Test-Path -LiteralPath $uvExe -PathType Leaf)) { throw "uv not found. No model download is needed; only web dependencies." }
    Write-Host "Installing pinned FastAPI web dependencies into the existing PR05 virtual environment..."
    & $uvExe pip install --python $python --only-binary ":all:" --index-url https://pypi.org/simple -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "Web dependency installation failed; keep output." }
}
& $python -B -c $depCheck
if ($LASTEXITCODE -ne 0) { throw "Web dependency version check failed." }
& $python -B -c "import sys,numpy,faiss,sqlite3,importlib.metadata as m; from opencc import OpenCC; import fastapi,uvicorn; assert sys.version_info[:2]==(3,12); assert m.version('numpy')=='2.2.6' and m.version('faiss-cpu')=='1.13.2' and m.version('opencc-python-reimplemented')=='0.1.7'; assert OpenCC('t2s').convert(chr(38748))==chr(38745); c=sqlite3.connect(':memory:'); c.execute('CREATE VIRTUAL TABLE t USING fts5(x)'); c.close(); print('FAISS',faiss.__version__,'SQLite',sqlite3.sqlite_version,'FastAPI',fastapi.__version__,'Uvicorn',uvicorn.__version__)"
if ($LASTEXITCODE -ne 0) { throw "Accepted runtime dependency validation failed." }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$output = Join-Path $Runtime "logs\pr05_07_$stamp"
if ($Serve) {
    $output = Join-Path $Runtime "logs\pr05_07_demo_$stamp"
} else {
    Write-Host "========== PR05-07 CONTRACT AND LOCAL HTTP UNIT TESTS =========="
    & $python -X utf8 -B (Join-Path $repo "tests\test_pr05_07_system.py")
    if ($LASTEXITCODE -ne 0) { throw "PR05-07 tests failed." }
}
$arguments = @(
    "-X","utf8","-B",(Join-Path $repo "scripts\build_pr05_07_system.py"),
    "--corpus",$Corpus,"--indexdir",$Index,"--hybriddir",$Hybrid,
    "--evidencedir",$Evidence,"--generation",$Generation,"--old-long",$OldLong,
    "--embedding",$embedding,"--server",$server,"--qwen-dir",$qwen,"--output",$output
)
if ($Serve) {
    $arguments += "--serve"
    & $python @arguments
    if ($LASTEXITCODE -ne 0) { throw "PR05-07 local demo requires review." }
    return
}

Write-Host "========== PR05-07 REAL MULTITURN HTTP AND LONG CONTEXT =========="
Write-Host "Output directory: $output"
Write-Host "The long-context retest uses the already downloaded Qwen model; allow roughly the previous 22-minute CPU inference time."
& $python @arguments
$result = $LASTEXITCODE
if (Test-Path -LiteralPath $output -PathType Container) {
    $zip = Join-Path $env:USERPROFILE "Downloads\TangPoetry_PR05_07_Evidence_$stamp.zip"
    Compress-Archive -LiteralPath $output -DestinationPath $zip
    Write-Host "Evidence ZIP: $zip"
}
Write-Host "Evidence directory: $output"
if ($result -ne 0) { throw "PR05-07 requires review. Keep all evidence and send console output." }
Write-Host "PR05-07 MULTITURN WEB AND LONG CONTEXT PASSED" -ForegroundColor Green
