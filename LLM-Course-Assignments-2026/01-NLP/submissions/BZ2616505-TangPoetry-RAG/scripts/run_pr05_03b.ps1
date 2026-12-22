param(
    [string]$Runtime = "D:\TangPoetry-RAG-runtime\pr05",
    [string]$Corpus = "D:\TangPoetry-RAG-runtime\pr05\corpus\pr05_02_20261221_223550_445",
    [string]$Pilot = "D:\TangPoetry-RAG-runtime\pr05\logs\pr05_03a_20261221_234123_604",
    [string]$Output = "D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_03b"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Set-Location $repo
if ((git branch --show-current) -ne "progress/pr05-rag-qa-system") {
    throw "PR05 branch mismatch."
}
if ((git rev-parse HEAD) -ne "2e8cdd04a8d30e0d95550189abe8b835851da2df") {
    throw "PR05 baseline mismatch."
}
$python = Join-Path $Runtime "venv\Scripts\python.exe"
$server = (Get-Content -LiteralPath (Join-Path $Runtime "llama_server_path.txt") -Raw -Encoding UTF8).Trim()
$model = Join-Path $Runtime "models\BGE-M3-Q8_0\bge-m3-Q8_0.gguf"
$requirements = Join-Path $repo "requirements\pr05_03b.txt"
foreach ($path in @($python,$server,$model,$requirements,
                    (Join-Path $Corpus "pr05_02_report.json"),(Join-Path $Corpus "chunks.jsonl"),
                    (Join-Path $Pilot "pr05_03a_report.json"),
                    (Join-Path $Pilot "sample_vectors.f32"),
                    (Join-Path $Pilot "sample_mapping.jsonl"),
                    (Join-Path $repo "scripts\probe_pr05_03_embedding.py"))) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing file: $path" }
}
& $python -B -c "import sys; assert sys.version_info[:2] == (3,12)"
if ($LASTEXITCODE -ne 0) { throw "PR05 Python 3.12 required." }

Write-Host "========== PR05-03B DEPENDENCIES =========="
# A repeat run is offline if the exact packages are already installed.
$check = "import importlib.metadata as m; p={'numpy':'2.2.6','faiss-cpu':'1.13.2','packaging':'25.0'}; installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}; print(all(installed.get(k)==v for k,v in p.items()))"
$installed = & $python -B -c $check
if ($LASTEXITCODE -ne 0) { throw "Cannot inspect Python dependencies." }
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
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed; no embedding build started." }
}
& $python -B -c "import numpy,faiss,importlib.metadata as m; assert m.version('numpy')=='2.2.6' and m.version('faiss-cpu')=='1.13.2' and m.version('packaging')=='25.0'; print('numpy',numpy.__version__,'faiss',faiss.__version__)"
if ($LASTEXITCODE -ne 0) { throw "FAISS dependency validation failed." }

Write-Host "========== PR05-03B UNIT AND REAL SMALL-INDEX TESTS =========="
& $python -X utf8 -B (Join-Path $repo "tests\test_pr05_03a_embedding.py")
if ($LASTEXITCODE -ne 0) { throw "PR05-03A regression tests failed." }
& $python -X utf8 -B (Join-Path $repo "tests\test_pr05_03b_vector_index.py")
if ($LASTEXITCODE -ne 0) { throw "PR05-03B tests failed; no full embedding build started." }

Write-Host "========== PR05-03B FULL CORPUS EMBEDDINGS AND FAISS =========="
Write-Host "The output directory is fixed for safe resume: $Output"
& $python -X utf8 -B (Join-Path $repo "scripts\build_pr05_03b_vector_index.py") --server $server --model $model --corpus $Corpus --pilot $Pilot --output $Output
$code = $LASTEXITCODE
Write-Host "Evidence directory: $Output"
if ($code -ne 0) {
    throw "PR05-03B stopped. Keep the output and send the final console error. Do not delete SQLite or restart model downloads."
}
Write-Host "PR05-03B FULL VECTOR INDEX PASSED" -ForegroundColor Green
