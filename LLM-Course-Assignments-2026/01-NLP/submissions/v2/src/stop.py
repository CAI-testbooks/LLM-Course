from urllib.request import Request,build_opener,ProxyHandler
from download import DATA
import json

try:
    data=json.loads((DATA/'session.json').read_text())
    port=int(data['port'])
    assert 8870<=port<8890
    req=Request('http://127.0.0.1:'+str(port)+'/stop',json.dumps({'key':data['key']}).encode(),{'Content-Type':'application/json'})
    with build_opener(ProxyHandler({})).open(req,timeout=8) as r:
        print('系统服务正在退出。')
except (OSError,ValueError):
    print('未检测到运行中的系统。')
