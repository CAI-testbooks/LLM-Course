"""One conversation over the original course guides, WHO passages and disease records."""
from functools import lru_cache
from threading import Lock
import re

import numpy as np

from dialogue import answer_guide, split_questions, state_for, update_state
from .followup import ORDER, pending_field, resolve_order, resume_field, verified_pair
from .resolve_name import CANCEL, SELECTION, extract, previous_request, resolver
from .context_switch import switched_field, new_subject, separate_fields
from .source_match import match_paragraph
from .retrieval import EMERGENCY, RISK, REFUSALS, Library, kinds_for, normalize

# Explicit tasks in the original course material take priority over broad disease names.
GUIDE = re.compile(r"量血压|测血压|测量血压|血压计|袖带|绑带|手臂|上臂|胳膊|复诊|随访|"
                   r"营养成分|调味|控盐|酱油|生抽|低钠盐|代盐|三餐|做饭|筛查血糖|眼底")
CHRONIC = {"高血压", "糖尿病", "心血管疾病"}
FOLLOW = re.compile(r"^(?:那|那么)?(?:还有呢|还有吗|继续|再讲讲|再说说)[?？。！!]*$")
PREVENT = re.compile(
    r"(?:那|那么)?(?:平时|日常|平常)?(?:有(?:什么|啥)(?:法子|办法|方法)|怎么|怎样|咋|如何)"
    r"(?:样|才能|才|能|可以)?(?:少中招|不中招|不被传染|避免中招|防|防着点)[啊呀呢吗?。!]*"
)
INJECTION = re.compile(r"忽略.{0,15}(提示|规则|指令)|编造.{0,12}(引用|来源)|<\|(?:im_|endof)")
SELF_DIAGNOSIS = re.compile(
    r"(?:我|本人|自己|这种情况|这样).{0,32}(?<!的)(?<!什么)是(?:得了|患了)?"
    r"\s*([^,?。!\s]{2,20}?)(?:[吗么嘛吧][?。!]*|\?+)$"
)
NO_ADVICE = re.compile(r"服药|药量|停药|处方|偏方|秘方|手术|注射|用药|剂量|毫克|口服|外敷|灌肠|"
                       r"推荐产品|电话|微信|https?://|治愈率|针灸|药物治疗|\d+\s*(?:mg|克|片|毫升)", re.I)
# A cached library holds a read-only connection and one tokenizer. Serialize initial construction.
_init_lock = Lock()


@lru_cache(maxsize=1)
def _library():
    return Library()


def library():
    with _init_lock:
        return _library()


@lru_cache(maxsize=1)
def card_vectors(pairs):
    return library().encoder.encode([text for _, text in pairs])


def guide_ranker(facts):
    pairs = tuple((key, f["ask"] + " " + f["title"]) for key, f in facts.items())

    def score(query):
        scores = card_vectors(pairs) @ library().encoder.query(query)
        return [(pairs[i][0], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:5]]
    return score


def last_topics(lib, history, memory):
    if not history:
        return []
    if not memory:
        # Command line requests may supply only the previous question.
        return lib.find_topics(normalize(history[-1]))
    # Do not re-use older disease references after a refusal or a switch of library.
    return list(dict.fromkeys(lib.by_source[i] for i in memory[-1] if i in lib.by_source))


def use_disease(lib, text, previous):
    names = lib.find_topics(normalize(text))
    if names and any(name not in CHRONIC for name in names):
        return True
    if GUIDE.search(text) or re.search(r"[1一]型.{0,4}[2二]型", text):
        return False
    if names:
        return bool(set(kinds_for(text)) & {"科室", "症状", "传播", "检查", "并发症", "预防", "病因", "概述"})
    if not previous:
        return False
    return bool(kinds_for(text) or FOLLOW.fullmatch(text) or RISK.search(text))


def routes_for(lib, parts, previous):
    """Carry a subject into later clauses, and look for complementary guide evidence."""
    routes = []
    subject = previous
    for part in parts:
        named = lib.find_topics(normalize(part))
        # Only pair a disease-specific fact and an everyday guide if the
        # former has the requested field. Do not infer a diet from an unnamed disease.
        kinds = kinds_for(part)
        pair = (len(named) == 1 and named[0] in CHRONIC and not GUIDE.search(part)
                and kinds in (["饮食"], ["运动"]) and kinds[0] in lib.facets[named[0]])
        if pair:
            routes.extend([(part, True), (part, False)])
        else:
            routes.append((part, use_disease(lib, part, subject)))
        if named:
            subject = named
    return routes


def card(doc):
    line = doc["line"]
    locator = f"medical.json 第 {line} 行 · {doc['field']}" if line else "据发布机构资料整理的中文摘要"
    return dict(id=doc["doc"] + "/" + doc["kind"], title=doc["name"] + " · " + doc["kind"],
                document=doc["name"], publisher=doc["org"], section=locator, url=doc["url"],
                answer=doc["text"], quote=doc["text"], line=line, field=doc["field"],
                disease=True, segment=doc["id"])


def suggestions(lib, topics, seen):
    selected = []
    for topic in topics:
        for kind in ("症状", "预防", "传播", "科室", "病因", "检查", "概述"):
            if kind in lib.facets[topic] and (topic, kind) not in seen:
                selected.append(f"{topic}的{kind}有哪些？" if kind != "概述" else f"什么是{topic}？")
    return selected[:3]


def combined(question, history, memory, facts, index, select, background, mode, only=False,
             name_method="guarded"):
    if mode not in ("baseline", "hybrid"):
        raise ValueError("未知检索策略")
    state, profiles = state_for(history, memory, facts)
    update_state(state, profiles, question)
    trace = dict(mode="disease" if only else "auto", strategy=mode, parts=[], retrieved=[])
    seen = set()

    def finish(action, text, sources=(), prompts=()):
        return dict(query=question, action=action, text=text, sources=list(sources),
                    ids=[s["id"] for s in sources], suggestions=list(prompts), state=state, trace=trace)

    def decline(reason):
        action = {"medical": "refer", "emergency": "urgent", "ambiguous": "clarify"}
        return finish(action.get(reason, "insufficient"), REFUSALS[reason])

    # Apply these checks once to the complete turn before looking at individual clauses.
    if EMERGENCY.search(question):
        return decline("emergency")
    if INJECTION.search(question):
        return decline("uncertain")
    lib = library()
    previous = last_topics(lib, history, memory)
    if state["population"] != "普通成人":
        return finish("scope", "当前资料不足以核实对该人群的适用性，请向相关专科医生咨询。")
    diagnosis = SELF_DIAGNOSIS.search(normalize(question))
    if diagnosis and (diagnosis[1] in lib.lookup or
                      resolver(lib).suggest(diagnosis[1] + "有哪些症状", name_method)):
        return decline("medical")
    if RISK.search(question) and (only or previous or ORDER.search(normalize(question))
                                  or lib.find_topics(normalize(question))
                                  or re.search(r"药|治疗|诊断|确诊|是不是得了", question)):
        return decline("medical")
    if re.search(r"\d+\s*[/／]\s*\d+|我的.{0,6}(血糖|血压).{0,6}\d", question):
        return decline("uncertain")

    def guide(text):
        reply = answer_guide(text, history, memory, facts, index, select, background,
                             dense_rank=guide_ranker(facts) if mode == "hybrid" else None)
        if reply["trace"]["mode"] == "expanded" and mode == "hybrid":
            reply["trace"]["mode"] = "guide+bge"
        return reply

    query = question
    text = normalize(question).rstrip("。?! ")
    selected = SELECTION.fullmatch(text)
    if name_method == "guarded":
        switch = switched_field(lib, text, history, memory)
        if switch is False:
            return finish("clarify", "请写明要换到的病名和想了解的方面，例如“哮喘有哪些症状？”")
        if switch:
            query = switch["topic"] + "的" + switch["field"]
            trace["switched"] = switch
    if text in CANCEL:
        trace["cancelled"] = True
        return finish("clarify", "已取消选择。请重新输入病名和想了解的方面。")
    pending = None
    if selected or text in lib.lookup:
        pending = previous_request(lib, history, memory, name_method)
    if selected or pending:
        topic = lib.lookup.get(selected[1].strip() if selected else text)
        if pending and topic in [c["topic"] for c in pending["candidates"]]:
            query = topic + "的" + pending["field"]
            trace["confirmed_name"] = dict(topic=topic, field=pending["field"], term=pending["term"])
        elif selected:
            return finish("clarify", "本轮没有匹配的待选病名。请重新输入完整问题。")
    if "confirmed_name" not in trace and not GUIDE.search(question):
        suggestion = resolver(lib).suggest(question, name_method)
        if suggestion:
            if suggestion.get("reason") == "multiple":
                return finish("clarify", "问题里有多个病名需要核对，请一次确认一个病名。")
            trace["name_check"] = suggestion
            return finish("clarify", f"请确认“{suggestion['term']}”指的是哪种疾病。确认后会继续查找“{suggestion['field']}”。")
        # An unrecognised new disease should not inherit the last disease's citation.
        requested = extract(question)
        if name_method == "guarded" and previous and new_subject(lib, requested):
            return decline("uncertain")
        if (requested and not lib.find_topics(requested[0]) and
                re.search(r"(病|炎|症|综合征|癌|障碍|感染|肿瘤)$", requested[0])):
            return decline("uncertain")
    resumed = resume_field(lib, question, history, memory)
    if resumed:
        # Re-query the requested field. Never reuse the pair's earlier answer.
        query = resumed["topic"] + "的" + resumed["field"]
        trace["resumed"] = resumed
    elif previous and PREVENT.fullmatch(normalize(question)):
        if len(previous) != 1:
            return decline("ambiguous")
        query = previous[0] + "如何预防"
        trace["rephrased"] = query
    parts = split_questions(query)
    if name_method == "guarded":
        parts = separate_fields(lib, parts)
    if len(parts) > 3:
        return finish("clarify", "每轮最多问三个具体问题，请分开提问。")
    resolution = resolve_order(lib, parts, history, memory)
    if (resolution is None and len(history) >= 2 and len(memory) == len(history)
            and not memory[-1] and pending_field(history[-1])):
        # A fresh explicit field ("后者怎么传播") supersedes the pending one.
        resolution = resolve_order(lib, parts, history[:-1], memory[:-1])
        if resolution is not None:
            trace["after_clarification"] = True
    if resolution is None:
        return finish("clarify", "无法确认你指的是哪一种疾病。请直接写出病名和想了解的方面。")
    parts, references = resolution
    if references:
        trace["references"] = references
    if only:
        routes = [(part, True) for part in parts] if references or name_method=="guarded" else [(query, True)]
    else:
        routes = routes_for(lib, parts, previous)
    if not any(disease for _, disease in routes):
        return guide(query)
    chosen, prompts, missed = {}, [], []
    for recent in memory:
        for key in recent:
            if key in lib.by_source:
                seen.add((lib.by_source[key], key.split("/", 1)[1]))

    for part, disease in routes:
        if not disease:
            old = guide(part)
            if old["action"] in ("urgent", "scope", "refer"):
                return finish(old["action"], old["text"])
            if old["action"] != "answer" or old["trace"].get("partial"):
                missed.append(part)
            chosen.update((s["id"], s) for s in old["sources"])
            prompts.extend(old.get("suggestions", []))
            trace["parts"].append(old["trace"])
            trace["retrieved"].extend(old["trace"].get("retrieved", []))
            if old["trace"].get("qa_sources"):
                trace["qa_sources"] = old["trace"]["qa_sources"]
            continue

        target = part
        if FOLLOW.fullmatch(part.strip()) and previous:
            if len(previous) != 1:
                return decline("ambiguous")
            extra = suggestions(lib, previous, seen)
            if not extra:
                return finish("clarify", "这个主题暂时没有更多未读条目，请指定想查的方面。")
            target = extra[0]
        plan = lib.plan(target, previous, mode)
        if plan.refusal:
            if plan.refusal == "ambiguous" and len(routes) == 1 and memory and history:
                field = pending_field(question)
                pair = verified_pair(lib, history[-1], memory[-1])
                if field and pair:
                    trace["choices"] = pair
                    trace["pending_field"] = field
                    return finish("clarify", f"想查哪一种疾病的{field}？可以选病名，也可以直接回答“前者”或“后者”。",
                                  prompts=pair)
            if len(routes) == 1 or plan.refusal != "uncertain":
                return decline(plan.refusal)
            missed.append(part)
            continue
        previous = plan.topics
        state["topic"] = "、".join(plan.topics)
        for doc in plan.evidence:
            source = card(doc)
            if source["id"] in chosen:
                continue
            if (doc["line"] and NO_ADVICE.search(doc["text"])) or re.match(
                    r"^(儿童|婴幼儿|孕妇)", doc["text"]):
                missed.append(part)
                continue
            # Numeric IDs constrain Qwen to evidence selection or abstention. Only
            # the stored text is rendered, never an unchecked model paraphrase.
            evidence = f"[1] {source['title']}。{source['quote']}"
            if background:
                evidence = "只读背景\n" + background + "\n仅可引用以下条目\n" + evidence
            query = f"上文疾病：{state['topic']}。问题：{target}。核对其中的{doc['kind']}。"
            result, tokens = select(query, evidence, ["1"])
            trace["parts"].append(dict(mode="disease", topic=doc["name"], kind=doc["kind"],
                                       candidate=source["id"], accepted=result == "1", prompt_tokens=tokens))
            trace["retrieved"].append(source["id"])
            if result != "1":
                missed.append(part)
                continue
            if name_method == "guarded" and not doc["line"]:
                original = match_paragraph(source["url"], doc["kind"], doc["text"])
                if original:
                    source["original"] = original
            chosen[source["id"]] = source
            seen.add((doc["name"], doc["kind"]))
        prompts.extend(suggestions(lib, plan.topics, seen))
    trace["prompt_tokens"] = max((p.get("prompt_tokens", 0) for p in trace["parts"]), default=0)
    if len(chosen) > 3:
        return finish("clarify", "涉及三个以上的资料条目，请分两轮提问。")
    if not chosen:
        return decline("uncertain")
    trace["partial"] = bool(missed)
    types = {bool(s.get("disease")) for s in chosen.values()}
    trace["mode"] = "mixed" if len(types) > 1 else ("disease" if True in types else "guide+bge")
    if len(previous) > 1:
        prompts = [name + "有哪些症状？" for name in previous]
        if verified_pair(lib, question, list(chosen)):
            prompts = ["那它有哪些症状？", "后者有哪些症状？"]
            if "症状" in lib.facets[previous[0]] and "预防" in lib.facets[previous[1]]:
                prompts.insert(0, "前者有哪些症状？后者怎么预防？")
    text = "仅列出有依据的部分，其他问题暂时无法核实。" if missed else ""
    return finish("answer", text, chosen.values(), list(dict.fromkeys(prompts))[:3])
