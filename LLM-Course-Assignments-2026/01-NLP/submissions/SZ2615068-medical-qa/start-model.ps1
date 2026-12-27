param([int]$Port = 18461)
$ErrorActionPreference = 'Stop'
$cacheDir = Join-Path $PSScriptRoot '.cache'
New-Item -Type Directory -Force $cacheDir | Out-Null

function Get-VerifiedAsset([string]$Url, [string]$File, [string]$Hash) {
    if ((Test-Path -LiteralPath $File) -and (Get-FileHash -LiteralPath $File).Hash -eq $Hash) { return }
    $download = "$File.part"
    $route = [System.Net.WebRequest]::GetSystemWebProxy().GetProxy([uri]$Url)
    $options = @()
    if ($route -and $route.Host -ne ([uri]$Url).Host) { $options += @('--proxy', $route.AbsoluteUri) }
    & curl.exe @options -fL --retry 2 --output $download $Url
    if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $download).Hash -ne $Hash) {
        throw "Download or SHA-256 verification failed: $Url"
    }
    Move-Item -LiteralPath $download -Destination $File -Force
}

$archive = Join-Path $cacheDir 'llama.zip'
$weights = Join-Path $cacheDir 'qwen.gguf'
Get-VerifiedAsset 'https://github.com/ggml-org/llama.cpp/releases/download/b13043/llama-b13043-bin-win-vulkan-x64.zip' $archive 'D5A066FC096A97DA4E26A37050BDCDAA18404F596DC59D147A771DB0BE13FC87'
Get-VerifiedAsset 'https://modelscope.cn/models/Qwen/Qwen3-0.6B-GGUF/resolve/master/Qwen3-0.6B-Q8_0.gguf' $weights '9465E63A22ADD5354D9BB4B99E90117043C7124007664907259BD16D043BB031'
$runtimeDir = Join-Path $cacheDir 'llama'
$server = Join-Path $runtimeDir 'llama-server.exe'
if (!(Test-Path -LiteralPath $server)) { Expand-Archive -LiteralPath $archive -DestinationPath $runtimeDir -Force }
& $server -m $weights --alias medical-qwen --host 127.0.0.1 --port $Port -c 40960 -np 1 -ngl 99 -fa on --reasoning off --no-context-shift
exit $LASTEXITCODE
