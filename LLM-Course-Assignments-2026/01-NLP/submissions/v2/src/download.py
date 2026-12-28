from pathlib import Path
import os,json, hashlib, subprocess, zipfile, concurrent.futures
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/'assets'
DATA.mkdir(exist_ok=True)
# 允许本地多份程序共用已校验的只读模型和索引，数据库和运行日志各自保存。
RESOURCES=Path(os.environ.get('CET_RESOURCES') or DATA)
base='https://modelscope.cn/models/'
models={
'embed.onnx':('Xenova/bge-small-zh-v1.5/resolve/master/onnx/model_int8.onnx','b9837c19ce154ff0726d398ee77abbc03a7faf0476c6f93016c84e531be7ebb5'),
'embed.json':('Xenova/bge-small-zh-v1.5/resolve/master/tokenizer.json','48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26'),
'rank.onnx':('Xenova/bge-reranker-base/resolve/master/onnx/model_int8.onnx','2059d8ef0b6e935b4845e11b38c9af9e9e2e7b91f69fc99efe03254e0a7da8d3'),
'rank.json':('Xenova/bge-reranker-base/resolve/master/tokenizer.json','48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c'),
'Qwen4.gguf':('Qwen/Qwen3-4B-GGUF/resolve/master/Qwen3-4B-Q4_K_M.gguf','7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5')}
books=json.loads((Path(__file__).parent/'hash.json').read_text())
files={k:(base+u,h) for k,(u,h) in models.items()}
files.update({k:('https://raw.githubusercontent.com/kajweb/dict/master/book/'+k,h) for k,h in books.items()})
files['vulkan.zip']=('https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-win-vulkan-x64.zip','3944d9c22ea564b768eff65086dd701686912b9d4c4f88306dff6fe9c35fffc4')


def fetch(name):
    url,sha=files[name]
    path=DATA/name
    temp=DATA/(name+'.part')
    if not path.exists():
        print('正在下载',name,'（主模型约 2.50 GB）' if name=='Qwen4.gguf' else '',flush=True)
        args=['curl.exe','-fsSL','--retry','4','--connect-timeout','25','--speed-limit','1024','--speed-time','90',url,'-o',temp]
        with subprocess.Popen(args) as proc:
            while True:
                try:
                    code=proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    size=temp.stat().st_size if temp.exists() else 0
                    print(f'{name} 正在下载，已收到 {size/1_000_000:.1f} MB，请保持窗口打开。',flush=True)
            if code:
                raise RuntimeError(f'{name} 下载失败，请检查网络后重新启动。')
    print('正在校验',name,flush=True)
    source=path if path.exists() else temp
    with source.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha.lower():
            raise RuntimeError(name+' 校验失败，请检查下载')
    if source==temp:
        temp.replace(path)
    print(name,'校验完成',flush=True)


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,files))
    if not (DATA/'vulkan/llama-server.exe').exists():
        with zipfile.ZipFile(DATA/'vulkan.zip') as z:
            z.extractall(DATA/'vulkan')
