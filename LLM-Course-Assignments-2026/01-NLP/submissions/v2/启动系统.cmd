@echo off
chcp 65001 >nul
cd /d "%~dp0"
title CET Study Room
echo [1/4] 正在检查运行环境，请勿重复启动。
if not exist ".venv\Scripts\python.exe" (
 python -m venv .venv
 if errorlevel 1 goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import numpy,faiss,bm25s,onnxruntime,tokenizers,fastapi,uvicorn,sklearn,psutil" 2>nul
if errorlevel 1 (
 "%PY%" -m pip install --only-binary=:all: --timeout 90 -r src\requirements.txt
 if errorlevel 1 goto fail
)
for %%i in (Qwen4.gguf embed.json embed.onnx rank.json rank.onnx vulkan\llama-server.exe) do if not exist "assets\%%i" goto download
if not exist "assets\docs.json" goto index
if not exist "assets\cet.index" goto index
goto launch
:download
echo [2/4] 正在准备模型和词典，首次下载可能需要几分钟。
"%PY%" -X utf8 src\download.py
if errorlevel 1 goto fail
:index
echo [3/4] 正在建立本地索引，请稍候。
"%PY%" -X utf8 src\indexer.py
if errorlevel 1 goto fail
:launch
echo [4/4] 网页服务启动中，请保留本窗口。按 Ctrl+C 停止服务。
"%PY%" -X utf8 src\app.py --open
if not errorlevel 1 exit /b
:fail
echo 请查看上方提示和 README.md。
pause
