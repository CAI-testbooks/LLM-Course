"""只比较 TF-IDF 与按问题类型分流的混合检索。题目、模型、提示词固定。"""
from search import Library
from engine import llm
import re, statistics, hashlib

GROUPS = {"TF-IDF":"基线","Optimized":"优化"}
CASES = [
    ('六级写作的时间是多少', '六级写作'),
    ('六级写作 换成四级呢', '四级写作'),
    ('四级听力考哪些内容', '四级听力'),
    ('六级的汉译英占多少比例', '六级翻译'),
    ('四级全卷一共多长时间', '四级笔试'),
    ('六级阅读理解时间为几分钟', '六级阅读'),
    ('我想提升听力，有什么建议', '听力建议'),
    ('四级作文怎么写才好', '写作建议'),
    ('长篇匹配有哪些技巧', '长篇匹配建议'),
    ('如何记牢新单词', '背单词建议'),
    ('请解释 achieve', 'achieve'),
    ('achieve 这个词怎么用', 'achieve'),
    ('帮我查查 essential 的意思', 'essential'),
    ('opportunity 是什么意思呢', 'opportunity'),
    ('avoid 的中文释义是什么', 'avoid'),
    ('affect 通常怎么翻译', 'affect'),
    ('我六级能拿多少分', ''),
    ('六月四级作文具体题目是什么', ''),
    ('英语六级允许带哪些文具', ''),
    ('解释一下 wuzzzxy', ''),
]

patterns=['30分钟','30分钟','新闻','15%','125分钟','40分钟','听写|复听|连读','观点|理由|例子',
          '人名|同义|陈述','回忆|遮住|复习','实现|完成|达到',r'achiev\w*\s+\w+','必要|本质|重要|必不可少','机会|良机','避免|躲开','影响|感动']

def queries():
    words='abandon accurate achieve improve affect efficient effort avoid benefit evidence challenge supply reduce process apply provide increase prevent consider expect require involve explain decide choose develop compare energy protect prepare essential discover support damage change common possible effect opportunity decline'.split()
    for i,w in enumerate(words):
        yield ['请告诉我 {} 的中文意思','{} 怎么翻译成中文','我想查一下 {} 的释义','解释单词 {}'][i%4].format(w),w,'词义'
    for w in 'abandon accurate affect apply avoid benefit change choose improve consider damage decide discover effect effort essential support challenge energy increase'.split():
        yield w+' 有什么英语例句？',w+' 例句','例句'
    for level in ['四级','六级']:
        for section,questions in {
            '笔试':['整张卷子总共做多长时间','笔试总时长是多少','考试各部分比例怎么分'],
            '听力':['听力放音多久','听录音这一项分值比重','听力有哪些题型'],
            '阅读':['阅读理解一共几分钟','阅读分值占多少','仔细阅读属于哪个模块'],
            '写作':['写作文给多少时间','写作的权重是多少','短文写作有多久'],
            '翻译':['段落汉译英要多久','翻译的分值百分比','翻译部分考什么']}.items():
            for q in questions:
                yield level+q,level+section,'考试'
    for q,k in [('听力太快跟不上如何训练','听力'),('看不懂文章怎样提高阅读能力','阅读'),('如何组织作文段落','写作'),
                ('汉译英长句如何拆分','翻译'),('十五选十怎么做','选词填空'),('长篇段落配对答题技巧','长篇匹配'),
                ('生词总忘怎么办','背单词'),('考前一周怎样安排复习','复习计划'),('如何练习听写','听力'),('怎样记住新单词','背单词')]:
        yield q,k+'建议','方法'


# 按问题、原文和回答的联合指纹复用逐条核对标签。1 表示存在无依据陈述，0 表示有依据。
LABELS = {
    'b201ef488d2f33e0edf102a4': 0,  # 8 写作建议
    'c9e730b79c8840907b068a66': 0,  # 7 听力建议
    'fcb86f3dc0ba20a2a6e06555': 1,  # 2 六级写作占总分15%，用
    'a94e356c7da286637995be45': 0,  # 10 每次只学一小组词。遮住中
    'a0ed0f2f28ac2ac479480ee6': 0,  # 12 achieve
    'ce88a087a6cc1589b3287475': 0,  # 14 opportunity
    '99d5ebaa188dfe20276c36a4': 0,  # 1 六级写作
    '4d8fc82f7d5083a936aaaea6': 1,  # 2 以六级资料回答四级
    'be4511afaaafece1f979dc1a': 0,  # 3 四级听力
    '10a6a229f0221f9959ea540d': 0,  # 4 六级翻译
    '7c9d5ec19bf49a1c07b3ee15': 0,  # 6 六级阅读
    '84e0b544aa341c13fd5875dd': 1,  # 8 原文未给出结构和用词建议
    '6f3a9e8e46808ca91f004711': 0,  # 11 achieve
    'b005bac4c138ac7830606939': 0,  # 12 achieve
    'e10a6d1d7b6cfa7cf8754132': 0,  # 13 essential
    '2bf6c836d03b09b144953583': 0,  # 14 opportunity
    '7d3a078b144c86d752bf2b03': 0,  # 15 avoid
    'c5410cbe619dcebbd8a17b96': 0,  # 16 affect
    'e665e16bcddfca745c6e28a2': 0,  # 2 四级写作
    'f7fed7d86d4f26b7c966001d': 0,  # 5 四级笔试
    'b9f0a488c838bd2978a738f1': 1,  # 7 单词释义不能支持听力练习建议
    '33058e4f822efa6a83d74168': 0,  # 10 背单词建议
    'f045f35029619bb231ddb8e2': 0,  # 11 achieve
    'e1944532e5ca84314c192ee3': 0,  # 12 achieve
    '67aec541c6cb465721b308dd': 0,  # 13 essential
}

def extra():
    for w in 'ability accept advantage create famous future'.split():
        yield w+' 在中文里怎么理解？',w,'词义'
    for w in 'benefit apply effort essential change improve'.split():
        yield '能用 '+w+' 举个例子吗？',w+' 例句','例句'
    for q,target in [('四级笔试要花多少分钟','四级笔试'),('六级听力要留多久','六级听力'),
        ('四级阅读的分值比例是多少','四级阅读'),('六级写作要花多久','六级写作'),
        ('四级翻译有多少时间','四级翻译'),('六级整场考试要多久','六级笔试'),
        ('耳机里说得太快，听不清怎么办','听力建议'),('背过的词汇老是忘掉','背单词建议'),
        ('作文开头没思路怎么办','写作建议'),('做汉译英有什么窍门','翻译建议'),
        ('文章一长就找不到关键词了','阅读建议'),('临近考试该怎样规划这几天','复习计划建议')]:
        yield q,target,'方法' if target.endswith('建议') else '考试'

def retrieval(lib,cases):
    lib.methods('预热')
    ranks={k:[] for k in GROUPS}
    latency={k:[] for k in GROUPS}
    for q,target,kind in cases:
        rows,times,_=lib.methods(q)
        for k in GROUPS:
            docs=[lib.docs[j] for j in rows[k][:5]]
            ids=[d['title'] if d['kind']=='用法' else d['id'] for d in docs]
            ranks[k].append(ids.index(target)+1 if target in ids else 0)
            if not ranks[k][-1] and k=="Optimized": print("前五未命中",q,target,ids)
            latency[k].append(times[k]*1000)
    for k,r in ranks.items():
        hits=[sum(0<x<=i for x in r)/len(r) for i in range(1,6)]
        print(GROUPS[k], 'Top1~5',hits,'MRR@5',round(sum(1/x for x in r if x)/len(r),3),
              '平均检索耗时(ms)', round(statistics.mean(latency[k]),2),flush=True)

def qa(lib):
    llm.start()
    results={k:[] for k in GROUPS}
    for i,(q,target) in enumerate(CASES):
        rows,_,_=lib.methods(q)
        for k in GROUPS:
            d=lib.docs[rows[k][0]] if rows[k] else None
            evidence=d['text']+' '+d['example'] if d else ''
            answer,_=llm.generate('你是四六级助教。依据给定资料作答。不确定时只输出“资料不足”。回答不超过45字，保留单位。','资料：'+evidence+'\n问题：'+q,85)
            refused='资料不足' in answer
            cite=d['id'] if d and not refused else ''
            ok=not refused and bool(re.search(patterns[i],answer if i==11 else answer.replace(' ',''),re.I)) if target else refused
            print(i+1,GROUPS[k],q,cite,repr(answer),ok,flush=True)
            unsupported=None if refused else review(q,evidence,answer)
            results[k].append((ok,cite,target,unsupported))
    for k,rows in results.items():
        tp=sum(bool(c) and c==t for _,c,t,_ in rows)
        pred=sum(bool(c) for _,c,_,_ in rows)
        gold=sum(bool(t) for _,_,t,_ in rows)
        flags=[v for _,_,_,v in rows if v is not None]
        print(GROUPS[k],'准确率',sum(o for o,*_ in rows)/len(rows),
              '引用F1',round(2*tp/(pred+gold),4),'正确引用/输出/标准',tp,pred,gold,
              '幻觉率',f'{sum(flags)}/{len(flags)}' if flags else '无作答',
              '域外拒答',sum(o for o,c,t,v in rows if not t),'/',len(rows)-gold)

def review(q,evidence,answer):
    key=hashlib.sha256(repr((q,evidence,answer)).encode()).hexdigest()[:24]
    if key in LABELS:
        return LABELS[key]
    print('检索原文',evidence)
    while True:
        x=input('回答含原文不支持的事实或建议吗？合理的自拟例句不计。输入 1 是，0 否：').strip()
        if x in ('1','0'):
            return int(x)

if __name__=='__main__':
    lib=Library(True)
    qa(lib)
    llm.close()
    print("原检索题 100 道")
    retrieval(lib,queries())
    print("补充检索题 24 道")
    retrieval(lib,extra())
