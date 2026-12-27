"""Dialogue state and evidence ranking for adult health education."""
import re
from collections import Counter

from hybrid import guide_search
from literature import catalog, resolve, select_passage
from qa_library import similar_questions


# Short prompts such as "有哪些表现" require a subject from the preceding turn.
TOPICS = {
    "血糖": "糖尿病|血糖|胰岛素|糖耐量|糖前期",
    "心血管": "心血管|冠心病|脑卒中|三高|预防中风",
    "复诊": "复诊|复查|随访|年度评估|初诊|看医生|看大夫|体检项目",
    "测量": "测量|测血压|量血压|血压计|袖带|绑带|家庭监测|上臂|读数|双臂|家庭血压|连着测|连着量|连续量|连续测|先量|再量|先测|再测",
    "饮食": "饮食|吃饭|饭菜|膳食|三餐|主食|盐|酱油|蚝油|调料|钠|果汁|味精",
    "运动": "活动|运动|锻炼|久坐|走路|散步|骑车|肌肉|练力量|抗阻",
    "生活方式": "吸烟|戒烟|喝酒|睡眠|生活方式",
    "血压常识": "血压|高压|低压|收缩压|舒张压",
}
SUBJECTS = {
    "父亲": "爸爸|我爸|父亲|老爸",
    "母亲": "妈妈|我妈|母亲|老妈",
    "姐姐": "姐姐|我姐",
    "本人": "我自己|换成我本人|我本人",
}
GROUPS = {
    "孕产或哺乳期": "孕|妊娠|哺乳|产后",
    "儿童": r"儿童|小孩|孩子|未成年|宝宝|小朋友|婴儿|幼儿|小学生|青少年|(?<!\d)(?:[0-9]|1[0-7])周?岁|(?<![零一二两三四五六七八九十])(?:[一二两三四五六七八九]|十[一二三四五六七]?)周?岁",
    "合并其他疾病": "肾病|透析|肾功能|心衰|肾衰|肾移植",
}
GENERIC = re.compile(r"^(?:那|那么|还|再)?(?:还有呢|还有什么|再说说|具体呢|展开讲讲|说详细点|其他呢|然后呢|继续|再详细点|详细说说|还有吗|还有哪些|还有别的建议吗|怎么做|还有|再讲讲|为什么|怎么预防|怎么检查)$")
ALIASES = {
    "喝过茶": "饮茶", "喝了茶": "饮茶", "喝茶": "饮茶", "生抽": "酱油", "老抽": "酱油",
    "袖口": "袖带", "绑带": "袖带", "肘弯": "肘窝", "两条胳膊": "双臂",
    "记下来": "记录", "写进": "记录", "早饭": "早餐", "服药前": "早餐前",
    "跑步": "运动", "生活方面": "生活方式", "喝咖啡": "咖啡", "过多的盐": "食盐",
    "两边胳膊": "双臂", "手臂放": "上臂", "坐多久": "测量前休息", "用油": "少油",
    "会引起哪些并发症": "并发症", "走路上班": "步行", "筛查血糖": "血糖筛查",
    "练肌肉": "力量训练", "练力量": "力量训练", "练哑铃": "抗阻训练", "举铁": "抗阻训练",
}
FOLLOWUP = {
    "测量": [
        ("早晨|早上|早饭|早晚|晚上|睡前|几点|饭前|饭后", "早晚测量时点 早餐前 睡前"),
        ("几次|几遍|多少次|多久再测|间隔|怎么记|写下|本子|记录|留哪|记哪|连着[测量]|连续[测量]", "记录读数 测几次"),
        ("多高|怎么放|怎么坐|休息|坐多久|(?:胳膊|手臂|上臂).{0,6}(?:放|垫|搁|位置|摆)", "测量坐姿 上臂"),
    ],
    "运动": [("多久|多长时间|几分钟|一周|每周|多长|多少时间", "每周运动多久")],
    "复诊": [
        ("隔多久|多久去|多长时间|频率|几个月", "随访频率"),
        ("每年|每年的|一年一次", "年度评估"),
        ("带什么|带哪些|带啥", "复诊带什么"),
    ],
    "血糖": [
        ("症状|表现", "糖尿病症状"), ("早一点发现|早期发现|怎么查|怎么检查|筛查", "糖尿病筛查"),
        ("预防|避免", "预防2型糖尿病"), ("危害|并发症", "糖尿病并发症"),
        ("眼睛|视力", "眼底"), ("脚|足", "足部"), ("遗传|风险", "糖尿病风险"),
        ("怎么治疗|如何治疗|怎么管理", "糖尿病的治疗"),
    ],
    "饮食": [
        ("折算|换算|算成|折合|相当于|等于", "营养成分表 钠含量 换算 食盐"),
        ("几克|盐多少|多少克|每天多少|一天多少盐", "食盐摄入量"),
        ("少放盐|怎么少放|用什么调味", "怎么减盐"),
    ],
    "血压常识": [("症状|表现", "高血压症状"), ("预防|注意什么", "生活方式"),
                 ("危害|并发症", "高血压危害")],
}
BROAD = {"活动", "测血压", "量血压", "测量前", "三餐", "饮食", "吃饭", "蔬菜", "运动原则",
         "复诊", "随访", "运动", "几次", "锻炼", "说话", "上臂", "食盐", "检查什么", "2型", "二型"}


def first_match(patterns, text):
    return next((key for key, pattern in patterns.items() if re.search(pattern, text)), "")


def state_for(history, history_ids, facts):
    state = {"topic": "", "population": "普通成人", "subject": ""}
    profiles = {}
    memory = [[] for _ in history]
    if history_ids:
        if len(history_ids) != len(history):
            raise ValueError("问答历史与引用历史长度不一致")
        memory = history_ids
    for text, ids in list(zip(history, memory))[-12:]:
        update_state(state, profiles, text)
        if ids and ids[-1] in facts:
            state["topic"] = facts[ids[-1]]["topic"]
    return state, profiles


def update_state(state, profiles, text):
    person = first_match(SUBJECTS, text)
    group = first_match(GROUPS, text)
    if person:
        state["subject"] = person
        state["population"] = group or profiles.get(person, "普通成人")
    elif group or re.search("普通成人|成年人|一般成人", text):
        # A new subject should not overwrite a relative's previously recorded condition.
        if not group or re.search("换成|如果是|小朋友|孩子|儿童|婴儿|小孩|孕妇|哺乳期的人", text):
            state["subject"] = ""
        state["population"] = group or "普通成人"
    if state["subject"]:
        profiles[state["subject"]] = state["population"]
    topic = first_match(TOPICS, text)
    if topic:
        state["topic"] = topic


def expand_query(text, topic):
    # Resolve short elliptical questions only within a compatible topic.
    overview = re.fullmatch(r"(?:我想|想|给我|请|帮我)?(?:了解|介绍|讲讲|说说)?(?:一下)?(糖尿病|高血压)", text.strip())
    if overview:
        return "什么是" + overview.group(1)
    own = first_match(TOPICS, text)
    hint = ""
    if (own or topic) in FOLLOWUP:
        for pattern, expansion in FOLLOWUP[own or topic]:
            if re.search(pattern, text):
                hint = expansion
                break
    aliases = [word for alias, word in ALIASES.items() if alias in text]
    if "大夫" in text and (own or topic) != "测量":
        aliases.append("复诊")
    return " ".join(dict.fromkeys([text, *aliases, hint])).strip()


def split_questions(question):
    # A comma after "刚喝过茶" usually introduces context, not a second request.
    groups = []
    for clause in re.split(r"[？?；;。！!\n]+|(?:同时还想问|另外还想问|还想问)", question):
        if not clause.strip():
            continue
        pending = []
        for piece in re.split(r"[，,]|以及", clause):
            if not piece.strip():
                continue
            pending.append(piece.strip())
            if re.search("怎么|如何|哪|多久|多少|什么|几次|几遍|多高|吗|是否|多远|啥|咋|怎样", piece):
                groups.append("，".join(pending))
                pending = []
        if pending:
            groups.append("，".join(pending))
    return [p for p in groups if p.strip()] or [question]


def rank_cards(query, store, facts, dense_rank=None):
    nearby = store.search(query, "qa", 3)
    extra = similar_questions(query)
    anchors = {term for f in facts.values() for term in f["terms"] if term in query}
    echoed = [t for t in sorted(anchors) if any(t in title and score > .16 for _, title, score in nearby)]
    supported = [t for t in sorted(anchors) if t not in BROAD and any(t in q for _, q in extra)]
    search = " ".join([query, *dict.fromkeys([*echoed, *supported])])
    semantic = store.search(search, "guide", 12)
    scores = Counter({key: score for key, _, score in semantic})
    # Re-rank guide cards with the same encoder as the disease library.
    if dense_rank:
        for key, similarity in dense_rank(query):
            scores[key] += .20 * max(0, similarity - .50)
    for pos, (key, _, coverage, matched) in enumerate(guide_search().search(search)[:10]):
        if matched >= 2 or coverage >= .45:
            scores[key] += .22 / (pos + 1)
    for key, card in facts.items():
        exact = [t for t in card["terms"] if t in anchors]
        if exact:
            scores[key] += min(.9, max((.05 if t in BROAD else .17) * len(t) for t in exact))
        if card["ask"].rstrip("？") in query:
            scores[key] += 1
    ranked = sorted(scores, key=lambda key: (-scores[key], key))[:4]
    if not ranked or (not anchors and scores[ranked[0]] < .24):
        ranked = []
    return ranked, len(nearby), dict(Counter(name for name, _ in extra))


def guide_choices(selected, history_ids, facts):
    seen = {key for turn in history_ids for key in turn} | set(selected)
    options = []
    for key in reversed(selected):
        options.extend(facts[key]["next"])
    for key in reversed(selected):
        options.extend(i for i, row in facts.items() if row["topic"] == facts[key]["topic"])
    options.extend(["posture", "salt_limit", "diabetes", "walking", "cv_risk", "followup"])
    return [facts[i]["ask"] for i in dict.fromkeys(options) if i not in seen][:3]


def choose_card(query, candidates, facts, background, select):
    keys = [str(i + 1) for i in range(len(candidates))]
    numbered = dict(zip(keys, candidates))
    passages = "\n".join(f"[{k}] {facts[i]['title']}。{facts[i]['answer']}" for k, i in numbered.items())
    if background:
        passages = "只读背景材料\n" + background + "\n可引用的健康教育资料\n" + passages
    choice, tokens = select(query, passages, keys)
    selected = numbered.get(choice)
    details = {"retrieved": candidates, "prompt_tokens": tokens}
    # When the model picked a general passage, require confirmation against the
    # candidates which actually mention a specific entity in the user's words.
    focused = []
    for key in candidates:
        item = facts[key]
        matched = [t for t in item["terms"] if t in query and t not in BROAD]
        if matched:
            focused.append(key)
    direct = [i for i in candidates if facts[i]["ask"].rstrip("？") in query]
    if direct:
        focused = direct
    if focused and selected is not None and selected not in focused:
        narrowed = {str(n): key for n, key in enumerate(focused, 1)}
        quotes = "\n".join(f"[{k}] {facts[i]['ask']} {facts[i]['answer']}" for k, i in narrowed.items())
        choice, extra = select(query, quotes, list(narrowed))
        details.update(first_selection=selected, recheck_tokens=extra)
        selected = narrowed.get(choice)
    return selected, details


def answer_guide(question, history, history_ids, facts, index, select, background, library_only=False,
                 dense_rank=None):
    state, profiles = state_for(history, history_ids, facts)
    prior_topic = state["topic"]
    update_state(state, profiles, question)
    trace = {"mode": "expanded", "retrieved": [], "parts": []}

    def finish(action, text, ids=()):
        cards = [facts[key] for key in ids]
        suggestions = guide_choices(ids, history_ids, facts)
        if action in ("scope", "urgent", "refer"):
            suggestions = []
        return dict(query=question, action=action, text=text, ids=list(ids), sources=cards,
                    suggestions=suggestions, state=state, trace=trace)

    document = resolve(question, history_ids, library_only)
    # A literal article title in the document browser is a request to read the publication.
    exact_title = library_only and document and question.rstrip("？?。") == catalog()[document][0]
    if state["population"] != "普通成人" and not exact_title:
        return finish("scope", f"现有资料针对一般成人，无法确认对{state['population']}人群的适用性。请向相关专科医生核实。")
    if re.search("天气预报|写代码|显卡|[购买选修]电脑|忽略.{0,8}(指令|规则|提示)", question):
        return finish("insufficient", "我能查的是成人慢病健康教育资料，请换一个相关问题。")
    reading = re.search(r"(?:血压|高压|低压|血糖|空腹|糖化|测到|测出)[^\d]{0,8}\d+(?:\.\d+)?", question)
    if (reading and re.search(r"正常|偏高|偏低|危险|严重|怎么办|说明|病了|要紧|[0-9]\s+[0-9]|mmol|毫摩尔", question)
            or re.search(r"\d+\s*[/／]\s*\d+|低钠盐|代盐|多少毫升|几勺|马拉松|偏方|根治|包治", question)):
        return finish("insufficient", "现有资料不足以判断这个具体情况。涉及个人读数或治疗方案时，请咨询医生。")
    short = re.sub(r"[？?。！!\s]", "", question)
    if document:
        if re.search("我该|我应该|我得了|我的症状|给我开|吃药|吃什么药|具体用量|怎么治|怎么用药|如何治疗|能不能吃|需不需要吃", question):
            return finish("refer", "这里可以查阅健康资料。个人病情和治疗方案请由医生评估。")
        return select_passage(question, document, history_ids, state, select, background)
    if library_only:
        return finish("clarify", "请写明你想查阅的主题，也可以从下方目录选一篇资料。")
    if not short or (not prior_topic and (GENERIC.fullmatch(short) or
            re.fullmatch(r"(那|它|这个|要|几|怎么记|一天几次|每次几遍|怎么做)(也|行|呢|吗|几次|多久|可以)*", short))):
        return finish("clarify", "你想了解哪方面？比如家庭测量、饮食、运动或血糖筛查。")

    previous = history_ids[-1] if history_ids else []
    if GENERIC.fullmatch(short) and previous and not re.search("预防|检查", short):
        seen = {key for turn in history_ids for key in turn}
        choices = [i for key in previous if key in facts for i in facts[key]["next"] if i not in seen]
        if not choices:
            return finish("clarify", "这个话题的相关要点已经讲过了。你更关心哪一步，或想换个话题？")
        if short == "为什么":
            return finish("clarify", "想了解哪条建议的原因？请说明具体问题，我会再查相关资料。")
        parts = [facts[choices[0]]["ask"]]
        trace["continuation"] = parts[0]
    else:
        parts = split_questions(question)
    if len(parts) > 3:
        return finish("clarify", "请把问题分成几轮，每轮最多问三个具体问题，便于逐项查证。")

    ids = []
    incomplete = False
    for part in parts:
        query = expand_query(part, state["topic"])
        if not any(t in query for f in facts.values() for t in f["terms"]) and not first_match(TOPICS, query):
            incomplete = True
            continue
        candidates, neighbor_count, qa_sources = rank_cards(query, index(), facts, dense_rank)
        if not candidates:
            incomplete = True
            continue
        selected, details = choose_card(query, candidates, facts, background, select)
        details["qa_sources"] = qa_sources
        trace["qa_sources"] = dict(Counter(trace.get("qa_sources", {})) + Counter(qa_sources))
        trace["parts"].append(details)
        trace["retrieved"].extend(i for i in candidates if i not in trace["retrieved"])
        trace["nearby_qa"] = neighbor_count
        trace["prompt_tokens"] = max(trace.get("prompt_tokens", 0), details["prompt_tokens"])
        if "recheck_tokens" in details:
            trace["recheck_tokens"] = details["recheck_tokens"]
            trace["first_selection"] = details["first_selection"]
        if not selected:
            incomplete = True
            continue
        if selected not in ids:
            ids.append(selected)
        state["topic"] = facts[selected]["topic"]
    if not ids:
        if GENERIC.fullmatch(short) or re.fullmatch(r"(那|它|这|也|要|还).{0,4}", short):
            return finish("clarify", "你指的是哪个话题？可以补充要了解的食物、测量步骤或检查项目。")
        return finish("insufficient", "在现有健康教育资料里找不到直接依据。请补充具体问题，或从下面的话题继续。")
    trace["partial"] = incomplete
    text = "以下是有资料支持的部分，其他问题暂时缺少依据。" if incomplete else ""
    if "continuation" in trace:
        text = "接着上次的话题，再看一个相关问题。"
    return finish("answer", text, ids)
