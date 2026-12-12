"""Select and attribute short passages from locally indexed WHO Chinese fact sheets."""
import re
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from urllib.parse import unquote

from corpus import CACHE, facts
from hybrid import grams
from qa_library import QA_DB, similar_questions

REFERENCE_DB = CACHE / "references.sqlite"
PRIMARY = {unquote(row["url"].split("#")[0]) for row in facts()}
ALIASES = {
    "慢阻肺": "慢性阻塞性肺病", "慢阻肺病": "慢性阻塞性肺病", "贫血": "贫血症", "中风": "卒中",
    "偏头痛": "偏头痛和其他头痛疾病", "肥胖": "肥胖和超重", "超重": "肥胖和超重",
    "骨关节病": "骨关节炎", "流感": "季节性流感", "抑郁症": "抑郁障碍（抑郁症）",
    "高血脂": "血脂异常", "反式脂肪酸": "反式脂肪", "香烟": "烟草与尼古丁",
    "吸烟": "烟草与尼古丁", "运动": "身体活动", "控盐": "减少钠摄入", "食盐": "减少钠摄入",
}
INTENTS = [
    ("表现|症状|体征|迹象|信号", "症状|体征|表现", "症状"),
    ("病因|起因|怎么引起|为什么|成因|原因|风险|危险因素|容易患", "原因|病因|起因|风险|危险|因素", "风险因素和原因"),
    ("影响|并发症|危害|后果", "影响|并发|危害|后果|负担", "影响"),
    ("预防|避免|防范|降低风险", "预防|防控|控制|保护|减少", "预防"),
    ("人数|常见吗|有多少人|多不多|流行率|发病率", "流行|范围|重要事实|关键事实|负担", "流行情况"),
    ("是什么|什么是|概述|介绍|了解|定义|基本知识|怎么回事", "概述|定义|什么是", "概述"),
]


def connect():
    return sqlite3.connect(REFERENCE_DB.as_uri() + "?mode=ro", uri=True)


@lru_cache(maxsize=1)
def catalog():
    if not REFERENCE_DB.exists():
        return {}
    with closing(connect()) as db:
        return {uid: (name, date, url) for uid, name, date, url in
                db.execute("SELECT id,title,date,url FROM source ORDER BY title")}


@lru_cache(maxsize=1)
def counts():
    data = dict(articles=len(catalog()), passages=0, questions=0, references=len(PRIMARY))
    if catalog():
        data["references"] = len(PRIMARY | {unquote(url) for _, _, url in catalog().values()})
        with closing(connect()) as db:
            data["passages"] = db.execute("SELECT count(*) FROM paragraph").fetchone()[0]
    if QA_DB.exists():
        with closing(sqlite3.connect(QA_DB.as_uri() + "?mode=ro", uri=True)) as db:
            data["questions"] = db.execute("SELECT max(id) FROM qa").fetchone()[0] or 0
    return data


def match_title(question):
    by_title = {title: uid for uid, (title, _, _) in catalog().items()}
    titles = {**{a: by_title[t] for a,t in ALIASES.items() if t in by_title}, **by_title}
    key = max((name for name in titles if name in question), key=len, default="")
    return titles.get(key)


def resolve(question, memory, explicit=False):
    """Do not infer a new article merely from a common word in a user's history."""
    uid = match_title(question)
    if uid:
        if not explicit and (unquote(catalog()[uid][2]) in PRIMARY or
                             catalog()[uid][0] in {"酒精", "康复", "健康素养"}):
            return None
        return uid
    if not memory or not memory[-1]:
        return None
    last = memory[-1][-1].rsplit("-", 1)[0]
    if last not in catalog():
        return None
    short = re.sub(r"[？?。！!\s]", "", question)
    remainder = re.sub(r"这个病|这类病|还有|那么|一般|常见|什么|怎么|如何|哪些|可能|可以|"
                       r"症状|体征|病因|起因|原因|预防|危害|后果|影响|风险因素|危险因素|表现|"
                       r"并发症|继续|再说说|概述|防范|展开讲讲|[它那有的是会能吗呢要还些样]", "", short)
    if short and not remainder:
        return last
    return None


def select_passage(question, uid, history_ids, state, select, background=""):
    title, date, url = catalog()[uid]
    state = {**state, "topic": title}
    trace = {"mode": "literature", "article": uid, "retrieved": []}
    suggestions = [f"{title}是什么？", f"{title}有哪些症状？", f"{title}有哪些风险因素？", f"如何预防{title}？"]
    with closing(connect()) as db:
        rows = db.execute("SELECT id, section, body FROM paragraph WHERE article=? ORDER BY id", (uid,)).fetchall()
    previous = {key for turn in history_ids for key in turn}
    continued = bool(re.fullmatch(r"(还有呢|还有吗|继续|展开讲讲|再说说)[？?。]*", question))
    query = title + " " + question
    related = similar_questions(query)
    trace["qa_sources"] = dict(Counter(name for name, _ in related))
    # Similar prompts only reinforce words already in the question. They cannot supply a claim.
    terms = set(grams(question))
    reinforced = set().union(*(terms.intersection(grams(text[:160])) for _, text in related))
    pattern, label = next(((p, label) for key, p, label in INTENTS if re.search(key, question)),
                          ("概述|重要事实", "概述") if question.rstrip("？?。") == title or continued else ("", ""))
    if label == "症状":
        response_topic = "症状"
    elif label == "风险因素和原因":
        response_topic = "风险因素"
    elif label == "概述":
        response_topic = "是什么"
    else:
        response_topic = label
    if response_topic:
        suggestions = [q for q in suggestions if response_topic not in q]
    def score(row):
        key, section, body = row
        common = terms.intersection(grams(section + " " + body))
        value = sum(len(t) + int(t in reinforced) for t in common)
        if pattern and re.search(pattern, section):
            value += 20
        if label and label in body:
            value += 5
        if label == "症状" and re.search(r"(症状|表现|体征).{0,6}(包括|有|为|可见)", body):
            value += 16
        if label == "概述" and re.search(re.escape(title) + "(是|指)", body):
            value += 12
        return value
    # Avoid fragmented list items, action instructions and medication recommendations.
    viable = [row for row in rows if (not continued or row[0] not in previous)
              and not re.search("世卫组织的|世卫组织应|参考|应对措施|治疗|用药|药物|处方", row[1])
              and not re.search(r"剂量|毫克/|服用|处方|注射|药物治疗|^[(（]?\d+[)）.、]", row[2])]
    if label == "概述" and not continued:
        definitions = [row for row in viable if re.search(r"是指|是(?:一种|一类|一组|由|一项)|指的是", row[2][:55])
                       and re.search("概述|定义|事实|什么是", row[1])]
        if definitions:
            viable = definitions
    if label == "症状" and not continued:
        enumerated = [row for row in viable if re.search(pattern, row[1])
                      and re.search(r"(症状|表现|体征).{0,6}(包括|有：|为：)", row[2])]
        if enumerated:
            viable = enumerated
    ranked = sorted(viable, key=score, reverse=True)[:5]
    trace["retrieved"] = [r[0] for r in ranked]
    response = dict(query=question, state=state, sources=[], ids=[], action="insufficient", trace=trace,
                    text="未从这篇资料中找到能直接回答本轮问题的内容。可以换一个角度，或查看其他主题。",
                    suggestions=[q for q in suggestions if q != question][:3])
    if not ranked or (not label and not continued and len(question) > 40):
        return response
    keys = [str(n) for n in range(1, len(ranked) + 1)]
    passages = "\n".join(f"[{k}] {title} · {row[1]}。{row[2]}" for k,row in zip(keys, ranked))
    if background:
        passages = "只读背景材料\n" + background + "\n候选原文\n" + passages
    prompt = "请找出" + title + "的另一个重要事实" if continued else f"资料主题为{title}。{question}"
    selected, tokens = select(prompt, passages, keys)
    trace["prompt_tokens"] = tokens
    if selected not in keys:
        return response
    key, section, text = ranked[keys.index(selected)]
    entry = dict(id=key, title=section, answer=text, document=title, publisher="世界卫生组织",
                 section=section + " · " + date, url=url, excerpt=True)
    response.update(action="answer", ids=[key], sources=[entry], text="以下为公开资料原文节选，仅供查阅。")
    return response
