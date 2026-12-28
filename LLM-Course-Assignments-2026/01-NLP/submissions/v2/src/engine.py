"""只走本机回环地址。通常保留一份模型，长文模式使用量化 KV。"""
import atexit,json,subprocess,socket,time,secrets,re,threading
from urllib.request import Request,build_opener,ProxyHandler
from download import RESOURCES as DATA,ROOT

class Engine:
    def __init__(self):
        self.lock=threading.RLock()
        self.client=build_opener(ProxyHandler({}))
        self.proc=None
        self.key=secrets.token_hex(24)
        atexit.register(self.close)

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=12)
        self.proc=None

    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        exe=DATA/'vulkan/llama-server.exe'
        listing=subprocess.check_output([exe,'--list-devices'],stderr=subprocess.STDOUT).decode(errors='replace')
        match=re.search(r'(Vulkan\d+): NVIDIA',listing)
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port=s.getsockname()[1]
        self.url='http://127.0.0.1:'+str(port)+'/'
        args=[exe,'-m',DATA/'Qwen4.gguf','--host','127.0.0.1','--port',str(port),'--api-key',self.key,
              '-fa','on','-ctk','q4_0','-ctv','q4_0','-c','35840','-np','1','-b','512','-ub','256',
              '--no-webui','--no-context-shift','-t','6','--cache-ram','0']
        if match:
            args+=['-dev',match[1],'-ngl','all']
        else:
            args+=['-ngl','0']
        with (ROOT/'assets'/'engine.log').open('w') as log:
            self.proc=subprocess.Popen(args,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        for _ in range(320):
            if self.proc.poll() is not None:
                raise RuntimeError('模型启动失败，请检查 assets/engine.log')
            try:
                with self.client.open(self.url+'health',timeout=2) as resp:
                    if resp.status==200:
                        return
            except OSError:
                time.sleep(.25)
        self.close()
        raise RuntimeError('模型启动超时，请确认显存空闲。')

    def post(self,endpoint,data):
        with self.lock:
            self.start()
            req=Request(self.url+endpoint,json.dumps(data).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+self.key})
            with self.client.open(req,timeout=600) as resp:
                return json.load(resp)

    def generate(self,role,question,limit=220):
        clean=lambda s:s.replace('<|','＜|')
        prompt=('<|im_start|>system\n'+clean(role)+'<|im_end|>\n<|im_start|>user\n'+clean(question)
                +' /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        if len(prompt)>17000 and len(self.post('tokenize',dict(content=prompt,parse_special=True))['tokens'])+limit>=35840:
            raise ValueError('超过全文窗口，请缩短材料或切换为快速定位。')
        result=self.post('completion',dict(prompt=prompt,n_predict=limit,temperature=0,cache_prompt=True,stop=['<|im_end|>']))
        if result.get('truncated'):
            raise ValueError('输入被截断，请切换为快速定位。')
        return result['content'].rsplit('</think>',1)[-1].strip().replace('**',''),result['tokens_evaluated']

llm=Engine()
if __name__=='__main__':
    print(llm.generate('你是英语老师','用 abandon 写一句话并翻译。'))
