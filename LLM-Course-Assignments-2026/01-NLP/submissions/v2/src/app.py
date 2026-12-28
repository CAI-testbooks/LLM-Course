"""拾词，本地单用户学习工作台。"""
import secrets,sys,sqlite3,threading,time,socket,webbrowser,random,re,json
from contextlib import contextmanager,asynccontextmanager
from typing import Literal
import uvicorn
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel,Field
from tutor import library,study,correct,llm
from download import ROOT,DATA

CODE=ROOT/'src'
DB=DATA/'practice.sqlite'
@contextmanager
def db():
    con=sqlite3.connect(DB,timeout=10)
    con.row_factory=sqlite3.Row
    try:
        with con:
            con.execute('CREATE TABLE IF NOT EXISTS book(word TEXT PRIMARY KEY, right_n INTEGER DEFAULT 0,wrong_n INTEGER DEFAULT 0,starred INTEGER DEFAULT 1)')
            yield con
    finally:
        con.close()

@asynccontextmanager
async def life(app):
    library()
    yield
    llm.close()

app=FastAPI(lifespan=life,docs_url=None,redoc_url=None)
control=secrets.token_hex(32)
service=None

class Stop(BaseModel):
    key:str

@app.post('/stop')
def stop(item:Stop):
    if service is None or not secrets.compare_digest(item.key,control):
        raise HTTPException(403,'拒绝访问')
    service.should_exit=True
    return {'stopping':True}


class Turn(BaseModel):
    question:str=Field(max_length=600)
    answer:str=Field(max_length=3000)
    topic:str=Field(max_length=120)
class Ask(BaseModel):
    question:str=Field(min_length=1,max_length=600)
    history:list[Turn]=Field(default_factory=list,max_length=12)
    notes:str=Field(default='',max_length=200000)
    full:bool=False
class Draft(BaseModel):
    kind:Literal['作文','翻译']
    original:str=Field(max_length=1200)
    draft:str=Field(min_length=1,max_length=4500)
class Action(BaseModel):
    word:str
    action:Literal['add','remove','right','wrong']

@app.get('/',response_class=HTMLResponse)
def home():
    return (CODE/'index.html').read_text(encoding='utf8').replace('DOC_COUNT',f'{len(library().docs):,}')

@app.get('/sample')
def sample():
    from sample import sample_notes
    return {'notes':sample_notes()}

def invoke(fn,*args):
    try:
        start=time.perf_counter()
        result=fn(*args)
        result['seconds']=round(time.perf_counter()-start,2)
        return result
    except (OSError,RuntimeError,ValueError) as e:
        raise HTTPException(400,'处理失败，请检查输入长度、模型文件或显存。'+str(e)[:150]) from e

@app.post('/ask')
def ask(item:Ask):
    return invoke(study,item.question,[h.model_dump() for h in item.history],item.notes,item.full)

@app.post('/review')
def review(item:Draft):
    if item.kind=='翻译' and not item.original.strip():
        raise HTTPException(400,'请输入中文原文。')
    return invoke(correct,item.kind,item.original,item.draft)

@app.get('/book')
def book():
    lib=library()
    with db() as con:
        rows=[dict(r) for r in con.execute('SELECT * FROM book WHERE starred=1 ORDER BY wrong_n-right_n DESC,rowid DESC')]
    for row in rows:
        d=lib.docs[lib.ids[row['word']]]
        row.update(meaning=d['text'][len(row['word']):].strip(),example=d['example'])
    weak=[r['word'] for r in rows if r['wrong_n']>r['right_n']][:5]
    tip='先复习 '+', '.join(weak)+'，遮住释义各造一句，再做一轮自测。' if weak else '从生词本选三个词，遮住中文回忆意思，明天再测一次。'
    return dict(rows=rows,tip=tip)

@app.post('/book')
def edit(item:Action):
    lib=library()
    if item.word not in lib.ids or lib.docs[lib.ids[item.word]]['kind']!='词义':
        raise HTTPException(400,'请收藏资料库中的英文单词。')
    with db() as con:
        if item.action=='add':
            con.execute('INSERT INTO book(word) VALUES (?) ON CONFLICT(word) DO UPDATE SET starred=1',(item.word,))
        else:
            change={'remove':'starred=0','right':'right_n=right_n+1','wrong':'wrong_n=wrong_n+1'}[item.action]
            con.execute('UPDATE book SET '+change+' WHERE word=?',(item.word,))
    return book()

if __name__=='__main__':
    if '--open' in sys.argv:
        from urllib.request import urlopen
        try:
            with urlopen('http://127.0.0.1:8870/',timeout=2) as page:
                if '拾词 · 四六级备考问答' in page.read().decode():
                    webbrowser.open('http://127.0.0.1:8870/')
                    sys.exit(0)
        except OSError:
            pass
    with socket.socket() as s:
        for port in range(8870,8890):
            try:
                s.bind(('127.0.0.1',port))
                break
            except OSError:
                continue
        else:
            raise RuntimeError('请检查端口占用')
        url=f'http://127.0.0.1:{port}/'
        library()
        print('拾词 · '+url,flush=True)
        if '--open' in sys.argv:
            threading.Timer(1.5,webbrowser.open,args=(url,)).start()
        service=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port))
        (DATA/'session.json').write_text(json.dumps(dict(port=port,key=control)))
        service.run(sockets=[s])
