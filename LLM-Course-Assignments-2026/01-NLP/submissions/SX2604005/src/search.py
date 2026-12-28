"""对照检索与网页共用的 BM25、BGE、RRF 和交叉编码器。"""
import json,re,threading,time
import numpy as np
import bm25s,faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from indexer import text,Encoder,DATA

def terms(s):
    chunks=re.findall(r'[a-z]+(?:-[a-z]+)?|\d+|[一-龥]+',s.casefold())
    return [z for w in chunks for z in ([w] if w.isascii() or len(w)==1 else [w[i:i+2] for i in range(len(w)-1)])]

def order(scores,n=12):
    return [int(i) for i in np.argsort(-scores,kind='stable')[:n] if scores[i]>0]

class Library:
    def __init__(self,baseline=False):
        self.docs=json.loads((DATA/'docs.json').read_text(encoding='utf8'))
        self.ids={d['id']:i for i,d in enumerate(self.docs)}
        self.lines=[text(d) for d in self.docs]
        self.idx=faiss.deserialize_index(np.frombuffer((DATA/'cet.index').read_bytes(),dtype='uint8').copy())
        assert self.idx.ntotal==len(self.docs)
        self.bm=bm25s.BM25()
        self.bm.index([terms(s) for s in self.lines],show_progress=False)
        self.embed=Encoder('embed')
        self.rank=Encoder('rank')
        self.lock=threading.Lock()
        if baseline:
            self.tf=TfidfVectorizer(analyzer='char',ngram_range=(2,4),sublinear_tf=True,dtype=np.float32)
            self.matrix=self.tf.fit_transform(self.lines)

    def methods(self,q):
        with self.lock:
            rows={}
            times={}
            start=time.perf_counter()
            if hasattr(self,'tf'):
                rows['TF-IDF']=order((self.matrix@self.tf.transform([q]).T).toarray().ravel())
                times['TF-IDF']=time.perf_counter()-start
            start=time.perf_counter()
            rows['BM25']=order(self.bm.get_scores(terms(q)))
            times['BM25']=time.perf_counter()-start
            start=time.perf_counter()
            v=self.embed(['为这个句子生成表示以用于检索相关文章：'+q])
            sim,inds=self.idx.search(v,12)
            rows['BGE']=inds[0].tolist()
            times['BGE']=time.perf_counter()-start
            start=time.perf_counter()
            scores={}
            for name in ['BM25','BGE']:
                for pos,i in enumerate(rows[name],1):
                    scores[i]=scores.get(i,0)+1/(60+pos)
            merged=sorted(scores,key=scores.get,reverse=True)
            rows['RRF']=merged
            times['RRF']=times['BM25']+times['BGE']+time.perf_counter()-start
            start=time.perf_counter()
            cand=merged[:8]
            logits=self.rank([(q,self.lines[i]) for i in cand])
            ranked=[cand[i] for i in np.argsort(-logits)]
            rows['Rerank']=ranked
            times['Rerank']=times['RRF']+time.perf_counter()-start
            return rows,times,{i:float(x) for i,x in zip(cand,logits)}

    def search(self,q,prefer=()):
        rows,times,scores=self.methods(q)
        ids=[self.ids[k] for k in prefer if k in self.ids]
        ranked=list(dict.fromkeys(ids+rows['Rerank']))
        result=[self.docs[i] for i in ranked[:max(1,len(ids))]]
        if len(ids)==1 and result[0]['kind']=='词义' and '例句' in q:
            head=result[0]['title']
            candidates=[self.docs[i] for i in ranked if self.docs[i]['title']==head+' 例句']
            if not candidates:
                candidates=[d for d in self.docs if d['title']==head+' 例句']
            if candidates:
                result.append(candidates[0])
        trace=dict(ms=round(times['Rerank']*1000),pinned=bool(ids),
                   results=[dict(title=self.docs[i]['title'],score=round(scores[i],3)) for i in rows['Rerank'][:3]])
        return result,trace

