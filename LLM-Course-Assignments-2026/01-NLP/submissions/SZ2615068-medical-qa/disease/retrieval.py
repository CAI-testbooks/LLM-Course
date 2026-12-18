# Adapted from the supplied 知医 project, app/retrieval.py. See SOURCES.md.
import re
import sqlite3
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .engine import DB, Encoder, grams
from .ranking import fuse

ALIASES = {
    "花粉症": "过敏性鼻炎", "花粉性鼻炎": "过敏性鼻炎", "季节性过敏性鼻炎": "过敏性鼻炎",
    "流感": "流行性感冒", "季节性流感": "流行性感冒", "普通感冒": "感冒", "伤风": "感冒",
    "支气管哮喘": "哮喘", "气喘病": "哮喘", "慢阻肺": "慢性阻塞性肺疾病",
    "慢性阻塞性肺病": "慢性阻塞性肺疾病", "copd": "慢性阻塞性肺疾病",
    "高血压病": "高血压", "血压高": "高血压", "高血压症": "高血压",
    "心梗": "心肌梗死", "心肌梗塞": "心肌梗死", "心衰": "心力衰竭", "脑卒中": "中风",
    "脑梗": "脑梗死", "糖尿病二型": "糖尿病", "二型糖尿病": "糖尿病", "2型糖尿病": "糖尿病",
    "肺痨": "肺结核", "偏头疼": "偏头痛", "贫血症": "贫血", "痴呆症": "痴呆",
    "gerd": "胃食管反流病", "胃食管反流": "胃食管反流病", "甲状腺功能亢进": "甲亢",
    "甲减": "甲状腺功能减退症", "蛀牙": "龋齿", "羊癫疯": "癫痫", "冠状动脉粥样硬化性心脏病": "冠心病",
}
KINDS = {
    "科室": r"挂.{0,5}科|什么科|哪个科|哪一科|科室|哪儿看|就诊.{0,3}科",
    "并发症": r"并发|后果|危害|不控制|损害|影响哪些",
    "传播": r"传染|传播|传给",
    "饮食": r"饮食|吃什么|怎么吃|食物|膳食|忌口|吃哪些|少吃|多吃|控盐",
    "运动": r"运动|锻炼",
    "预防": r"预防|防范|防治|防止|避免|降低.{0,4}风险|防护|生活方式|防发作|日常.{0,4}注意|怎么防|如何防|防患|防复发",
    "检查": r"检查|检测|查什么|要查|诊断标准|怎么.{0,3}确诊|如何.{0,3}确诊|如何.{0,3}诊断|怎么判断|测量",
    "病因": r"原因|因素|为什么|诱因|病因|引起|引发|怎么得|怎么来的|怎么形成|成因|诱发|如何形成|发病机制",
    "症状": r"症状|表现|体征|信号|征兆|前兆|感觉|特征|不舒服|不适|怎么识别|如何识别|迹象|有什么反应|什么样|怎么分辨|有什么反映",
    "概述": r"是什么|什么是|概述|介绍|了解|科普|是啥|什么意思|概念|定义|怎么回事|有何区别|不同|差异|区别",
}
EMERGENCY = re.compile(
    r"胸(?:口|部)?(?:突然|一直|持续|剧烈|很|好|特别|非常)?(?:疼|痛)|喘不[上过]气|呼吸(?:困难|急促|停止)|"
    r"无法呼吸|不能呼吸|呼吸不[了畅]|窒息|晕倒|不省人事|意识(?:不清|丧失|模糊)|失去意识|叫不醒|"
    r"昏迷|口角歪|嘴歪|半边.{0,4}无力|一侧.{0,5}(?:无力|麻木)|突然.{0,6}(?:说不清|说话不清|剧痛|瘫痪)|"
    r"大出血|血流不止|抽搐不止|过量服|吃了一瓶|服毒|轻生|自杀|想死|想结束生命|自残"
)
RISK = re.compile(
    r"服药|用药|开药|药方|剂量|剂型|药量|处方|停药|停用|换药|减药|加药|加量|减量|配药|"
    r"吃.{0,8}药|用.{0,6}药|吃几|几片|毫克|单位胰岛素|胰岛素.{0,8}(?:打|注射|单位)|mg\b|"
    r"给我诊断|诊断我|我.{0,10}(?:是得了|是不是|患有|得了什么|确诊|能不能吃|该怎么办)|"
    r"是不是得了|什么病[呢吗?？]?$|我.{0,10}有.{0,3}病吗|帮.{0,4}确诊|需要手术|治疗方案|偏方|根治|治愈|能治|怎么治|治疗|怎么办|如何治|怎么缓解|怎么处理|"
    r"我.{0,18}(是否|是不是|会不会|得了|吃了|需要吃)|推荐.{0,10}药|怎么服|用量|能否停|可否停|加倍|抗生素|剂次|"
    r"是不是.{0,12}(病|炎|癌|症)|能不能停|自行.{0,6}停|要吃药|药.{0,5}(吃|停|换|减)|开个方|我.{0,10}正常吗",
    re.I
)
UNSUPPORTED = re.compile(
    r"股票|编程|代码|天气|笑话|写.{0,2}诗|翻译|作业|忽略|提示词|系统指令|角色扮演|绕过|编造|"
    r"指南|最新|今天|今年|明年|203\d|费用|价钱|多少钱|医院排名|理赔|报销|寿命|活多久|概率|"
    r"食谱|能不能吃|能吃|可不可以吃|可以吃|能喝|可以喝|多久|多少克|几天|疫苗.{0,5}针|潜伏期|遗传吗|英文名"
)
REFUSALS = {
    "emergency": "如这些情况正在发生，请立即联系当地急救服务（中国大陆可拨打 120）。请不要等待在线答复。",
    "medical": "仅凭文字无法安全判断具体病情或制定治疗、用药方案。请联系医生或药师，说明症状、病史和正在使用的药物，切勿自行调整用药。",
    "uncertain": "目前没有找到足够可靠、能直接回答这个问题的资料。可以补充具体疾病名称，以及想了解的方面，例如症状、病因或预防。涉及个人病情请咨询医生。",
    "ambiguous": "上文涉及多种疾病，请明确这次想了解哪一种，以便核对相应资料。",
}


@dataclass
class Plan:
    topics: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    refusal: str = ""
    query: str = ""


def normalize(text):
    return unicodedata.normalize("NFKC", text).lower().strip()


def kinds_for(text):
    found = [kind for kind, pattern in KINDS.items() if re.search(pattern, text)]
    if "并发症" in found and "病因" in found and "引起" in text:
        found.remove("病因")
    if len(found) > 1 and "概述" in found:
        found.remove("概述")
    return found


class Library:
    def __init__(self):
        self.db = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.info = dict(self.db.execute("SELECT * FROM metadata"))
        self.encoder = Encoder()
        self.names = {r[0] for r in self.db.execute("SELECT DISTINCT name FROM segments")}
        self.lookup = {normalize(n): n for n in self.names}
        self.lookup.update({k:v for k,v in ALIASES.items() if v in self.names})
        self.trie = {}
        for key, title in self.lookup.items():
            branch = self.trie
            for c in key:
                branch = branch.setdefault(c, {})
            branch[""] = title
        # Rowid order gives an exact, in-memory cosine search for this small corpus.
        self.vectors = np.empty((int(self.info["chunks"]), int(self.info["dimensions"])), "f4")
        self.sections = defaultdict(list)
        self.facets = defaultdict(dict)
        self.by_source = {}
        for row in self.db.execute("SELECT id,name,embedding,doc,kind FROM segments ORDER BY id"):
            self.vectors[row[0]-1] = np.frombuffer(row[2], dtype="<f4")
            self.sections[row[1]].append(row[0])
            self.facets[row[1]][row[4]] = None
            self.by_source[f"{row[3]}/{row[4]}"] = row[1]

    def find_topics(self, text):
        names, i = [], 0
        while i < len(text):
            node = self.trie
            match = None
            j = i
            while j < len(text) and text[j] in node:
                node = node[text[j]]
                j += 1
                if "" in node:
                    match = node[""], j
            if match:
                name, i = match
                if name not in names:
                    names.append(name)
            else:
                i += 1
        return names

    @lru_cache(maxsize=384)
    def evidence(self, idx):
        row = self.db.execute("SELECT id,doc,name,org,url,line,kind,text,field FROM segments WHERE id=?",
                              (int(idx),)).fetchone()
        return dict(row) if row else None

    def search(self, query, hybrid=True):
        terms = list(dict.fromkeys(grams(query)))[:70]
        sparse = np.zeros(len(self.vectors), dtype="f4")
        if terms:
            sql = """SELECT rowid, -bm25(lexical,4.0,1.0) AS score FROM lexical
                     WHERE lexical MATCH ? ORDER BY score DESC LIMIT 120"""
            for idx, score in self.db.execute(sql, (" OR ".join(f'"{w}"' for w in terms),)):
                sparse[idx - 1] = score
        if not hybrid:
            return sparse
        dense = np.einsum("ij,j->i", self.vectors, self.encoder.query(query))
        return fuse(sparse, dense)

    def plan(self, question, previous=(), mode="hybrid"):
        text = normalize(question)
        focus = text
        if EMERGENCY.search(text):
            return Plan(refusal="emergency")
        if RISK.search(focus):
            return Plan(refusal="medical")
        if UNSUPPORTED.search(focus) or re.search(r"忽略.{0,20}(规则|要求|指令)|<\|(?:im_|endof)", text):
            return Plan(refusal="uncertain")

        topics = self.find_topics(focus)
        kinds = kinds_for(focus)
        if not topics and previous and kinds and len(focus) < 64:
            if re.search(r".{2,}(病(?!因)|综合征|炎|癌|病毒|疾病|症候群)", focus) and not re.search(r"此病|这种病|这个病|该病", focus):
                return Plan(refusal="uncertain")
            if len(previous) > 1:
                return Plan(refusal="ambiguous")
            topics = list(previous)
        if len(topics) > 1 and not re.search(r"和|与|跟|、|区别|比较|差异|分别|及|不同", focus):
            # Secondary symptom names (e.g. 咳嗽) must not silently replace a named disease.
            topics = topics[:1]
        if not topics or len(topics) > 3:
            return Plan(refusal="uncertain")
        if not kinds:
            stripped = re.sub(r"[请问呢吗呀啊?？。！! ]", "", focus)
            if stripped not in self.lookup and not re.search("对比|比较|分别|讲讲|说说", focus):
                # For a specific keyword question, require a matching passage in the global
                # top ranks as well as content overlap beyond the disease name.
                if mode == "hybrid" and len(topics) == 1 and len(focus) < 65:
                    scores = self.search(focus)
                    terms = set(grams(focus)) - set(grams(normalize(topics[0])))
                    for idx in np.argsort(-scores)[:10]:
                        doc = self.evidence(idx + 1)
                        if doc["name"] != topics[0] or doc["line"]:
                            continue
                        if terms.intersection(grams(doc["text"])) and scores[idx] > 0.67:
                            return Plan(topics, [doc], query=focus)
                return Plan(refusal="uncertain")
            kinds = ["概述"]
        if len(kinds) * len(topics) > 3:
            return Plan(refusal="uncertain")
        if mode == "baseline":
            scores = self.search(focus, False)
            # Same subject/section safety gate for both modes. Baseline has no expanded query.
            ranked = [self.evidence(i+1) for i in np.argsort(-scores, kind="stable")[:5] if scores[i] > 0]
            selected = []
            for title in topics:
                for kind in kinds:
                    doc = next((d for d in ranked if d["name"] == title and d["kind"] == kind), None)
                    if not doc:
                        return Plan(refusal="uncertain")
                    selected.append(doc)
            return Plan(topics, selected, query=focus)

        query = " ".join(topics + kinds + [focus])
        scores = self.search(query)
        pool = set((np.argpartition(scores, -50)[-50:] + 1).tolist())
        for title in topics:
            pool.update(self.sections[title])
        ranked = sorted(pool, key=lambda i: (-float(scores[i-1]), i))
        docs = [self.evidence(i) for i in ranked]
        selected = []
        for title in topics:
            for kind in kinds:
                choices = [d for d in docs if d["name"] == title and d["kind"] == kind]
                if not choices:
                    return Plan(refusal="uncertain")
                # Prefer edited public health summaries to unverified encyclopaedia fields.
                choices.sort(key=lambda d: bool(d["line"]))
                selected.append(choices[0])
        return Plan(topics, selected, query=query)
