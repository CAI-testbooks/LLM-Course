"""词条和双语用法分开存储。向量按批次计算，避免占满内存。"""
import json,re,zipfile,os,time
import numpy as np
import faiss,onnxruntime as ort
from tokenizers import Tokenizer
from download import ROOT,RESOURCES as DATA,books
from guide import cards

faiss.omp_set_num_threads(4)

class Encoder:
    def __init__(self,name):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=5
        opt.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(DATA/(name+'.onnx')),opt,providers=['CPUExecutionProvider'])
        self.tokenizer=Tokenizer.from_file(str(DATA/(name+'.json')))
        self.tokenizer=self.tokenizer.compile()
        self.name=name

    def __call__(self,texts):
        encoded=self.tokenizer.encode_batch(texts)
        vals={'input_ids':'ids','attention_mask':'attention_mask','token_type_ids':'type_ids'}
        n=min(max(len(e) for e in encoded),128 if self.name=='embed' else 220)
        inputs={}
        for spec in self.model.get_inputs():
            pad=1 if self.name=='rank' and spec.name=='input_ids' else 0
            arr=np.full((len(encoded),n),pad,dtype=np.int64)
            for j,e in enumerate(encoded):
                v=getattr(e,vals[spec.name])
                arr[j,:min(n,len(v))]=v[:n]
            inputs[spec.name]=arr
        y=self.model.run(None,inputs)[0]
        if self.name=='rank':
            return y.reshape(-1)
        v=np.ascontiguousarray(y[:,0,:] if y.ndim==3 else y,dtype='float32')
        faiss.normalize_L2(v)
        return v

def corpus():
    words,examples={},{}
    total=0
    for file in sorted(books,key=lambda s:s.split('_')[-1]):
        with zipfile.ZipFile(DATA/file) as z:
            for line in z.open(z.namelist()[0]):
                total+=1
                item=json.loads(line)
                head=' '.join(item['headWord'].casefold().split())
                entry=item['content']['word']
                body=entry['content']
                meaning='；'.join(x.get('tranCn','').strip() for x in body.get('trans',[]) if x.get('tranCn'))
                if not head or not meaning:
                    continue
                ref=dict(source=entry['wordId'],url='https://github.com/kajweb/dict/blob/master/book/'+file)
                doc=words.setdefault(head,dict(id=head,title=head,kind='词义',text=head+' '+meaning,example='',**ref))
                for j,s in enumerate(body.get('sentence',{}).get('sentences',[])):
                    en=s.get('sContent','').strip()
                    zh=s.get('sCn','').strip()
                    key=re.sub('[^a-z]','',en.lower())
                    if not (12<=len(key)<=160 and zh and re.search(r'\b'+re.escape(head)+r'\b',en,re.I)):
                        continue
                    examples.setdefault(key,dict(id='ex:'+entry['wordId']+'-'+str(j+1),title=head+' 例句',kind='用法',text=en,example=zh,**ref))
                    if not doc['example'] and doc['source']==ref['source']:
                        doc['example']=en+' '+zh
    guides=[dict(d,kind='备考') for d in cards()]
    for d in guides:
        if not d['id'].endswith('建议'):
            d['text']=d['text'].replace('占','占总分')
    stats=dict(raw=total,words=len(words),examples=len(examples),guides=len(guides))
    return list(words.values())+list(examples.values())+guides,stats

def text(d):
    return d['title']+' '+d['text']+(' '+d['example'] if d['kind']=='用法' else '')

def build():
    t=time.perf_counter()
    docs,stats=corpus()
    print(stats,flush=True)
    (DATA/'docs.json').write_text(json.dumps(docs,ensure_ascii=False),encoding='utf8')
    encoder=Encoder('embed')
    order=sorted(range(len(docs)),key=lambda i:len(text(docs[i])))
    for start in range(0,len(order),48):
        ids=order[start:start+48]
        v=encoder([text(docs[i]) for i in ids])
        if start==0:
            vectors=np.empty((len(docs),v.shape[1]),dtype='float32')
        vectors[ids]=v
        if start%1200==0:
            print(start,round(time.perf_counter()-t,1),flush=True)
    index=faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    (DATA/'cet.index').write_bytes(faiss.serialize_index(index).tobytes())
    stats.update(dim=index.d,total=index.ntotal,seconds=round(time.perf_counter()-t,2))
    print(stats)

if __name__=='__main__':
    build()
