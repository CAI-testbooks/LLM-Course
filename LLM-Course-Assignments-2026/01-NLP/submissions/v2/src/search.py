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
        self.examples={}
        for i,d in enumerate(self.docs):
            if d['kind']=='用法':
                self.examples.setdefault(d['title'].removesuffix(' 例句'),[]).append(i)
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

    def direct(self,q):
        """单词和明确的复习意图可直接查表。歧义问题交给混合检索。"""
        q=re.sub(r'cet[- ]?[46]', '', q.casefold())
        words=re.findall(r"[a-z]+(?:[-'][a-z]+)*",q)
        if len(words)==1 and words[0] in self.ids:
            w=words[0]
            ex=self.examples.get(w,[])
            if re.search('例句|造句|组.{0,3}句|举个例|用在句',q) and ex:
                return ex[:5],'双语例句'
            if q.strip()==w or re.search('中文|翻译|意思|含义|词义|释义|解释|怎么用|啥意',q):
                return [self.ids[w]]+ex[:4],'词头匹配'
        if words or re.search('分钟|几分|时长|占比|分值|多久|题型|权重|比例|时间|百分|总分',q):
            return [],''
        topics=[k for k,pat in (
            ('选词填空','选词填空|十五选十'),('长篇匹配','长篇匹配|段落匹配|段落配对'),
            ('听力','听力|听写|听不懂|听不清|听录音'),('翻译','翻译|汉译英'),
            ('写作','写作|作文'),('阅读','阅读|读文章'),
            ('背单词','单词|词汇|生词'),('复习计划','考前|冲刺|复习计划')) if re.search(pat,q)]
        if len(topics)==1 and re.search('建议|技巧|训练|练习|怎么|如何|方法|提高|提升|忘|记忆|复习|跟不上|听不|读不|不会|对策|窍门|自学',q):
            return [self.ids[topics[0]+'建议']],'复习建议'
        return [],''

    def methods(self,q,prefer=()):
        with self.lock:
            rows={}
            times={}
            start=time.perf_counter()
            if hasattr(self,'tf'):
                rows['TF-IDF']=order((self.matrix@self.tf.transform([q]).T).toarray().ravel())
                times['TF-IDF']=time.perf_counter()-start
            start=time.perf_counter()
            direct,kind=self.direct(q)
            if prefer:
                direct=list(dict.fromkeys([self.ids[key] for key in prefer if key in self.ids]+direct))
                kind=kind or '对话主题'
            if direct:
                rows['Optimized']=direct
                times['Optimized']=time.perf_counter()-start
                return rows,times,{'route':kind}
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
            rows['Optimized']=ranked
            times['Optimized']=times['RRF']+time.perf_counter()-start
            return rows,times,{i:float(x) for i,x in zip(cand,logits)}

    def search(self,q,prefer=()):
        rows,times,scores=self.methods(q,prefer)
        ranked=rows['Optimized']
        docs=[self.docs[i] for i in ranked[:max(1,len(prefer))]]
        if len(prefer)==1 and '例句' in q and self.examples.get(prefer[0]):
            docs.append(self.docs[self.examples[prefer[0]][0]])
        trace=dict(ms=round(times['Optimized']*1000,2),route=scores.get('route','混合检索与重排'),
                   results=[dict(title=self.docs[i]['title'],score=round(scores[i],3) if i in scores else None)
                            for i in ranked[:3]])
        return docs,trace
