"""多轮对话的问题改写：把省略式追问补全成可独立理解的完整问题。

典型场景：
    用户：FDM 打印过程中为什么容易出现翘曲？
    用户：那 SLA 呢？

如果直接拿"那 SLA 呢"去检索和生成，会同时丢掉两样东西：
1. 上一轮的提问意图（"为什么翘曲"），于是答成"SLA 技术介绍"；
2. 明确的工艺对象，于是检索结果混入材料、设备、金属、陶瓷等无关内容。

因此检索之前插入一步改写，把省略的主语和意图补回来，并顺带识别本轮
真正在问哪个工艺，供检索做范围收窄。

改写优先走本地模型；模型不可用或输出不合格时退回规则拼接，保证不阻断问答。
"""

import re

from .config import AUX_MODEL, PROCESS_KEYWORDS, PROCESS_PRIORITY, STRUCTURAL_KEYS, process_label
from .keywords import score_by_key
from .ollama_client import OllamaError, chat

# 只带最近若干轮，避免 prompt 越来越长
MAX_HISTORY_TURNS = 3
# 单条用户发言、单条助手回答的最大截断长度
MAX_USER_CHARS = 300
MAX_ASSISTANT_CHARS = 200
# 改写结果超出这个长度基本是跑偏成回答了
MAX_QUESTION_CHARS = 120

# 只有结构性工艺适合用来收窄检索范围（名单在 processes.json 里用 structural 标记）。
# 材料/缺陷/后处理/设计属于主题标签，命中不等于换了工艺，不参与自动收窄。
FILTERABLE_KEYS = STRUCTURAL_KEYS

# 出现这些词说明依赖上文（指代、省略、对比衔接）
_ANAPHORA = (
    "那", "呢", "这个", "这种", "这类", "它", "该", "上述", "上面", "刚才",
    "换成", "改为", "换成", "还有", "同样", "另外", "对比", "相比", "区别",
)

# 用户说"不要涉及 XX"时的排除短语。它属于回答约束，不该进入检索语句：
# 否则"设备成本"这种词会被当成检索意图，把无关资料捞进来。
_EXCLUDE_RE = re.compile(
    r"(?:不要|别|不用|不必|排除|除了|不提|忽略|避免)"
    r"(?:再|去)?(?:涉及|提到|提|讨论|考虑|包含|谈|写)?\s*"
    r"([^，。；！？\n]{2,24})"
)


def extract_excludes(text):
    """抽取"不要涉及 XX"这类排除项。"""
    if not text:
        return []
    found = []
    for match in _EXCLUDE_RE.finditer(text):
        phrase = match.group(1).strip(" 、，的")
        if phrase and phrase not in found:
            found.append(phrase)
    return found


def strip_excludes(text):
    """去掉排除子句，只留问题本身。"""
    if not text:
        return ""
    cleaned = _EXCLUDE_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ，。、,;；")
    return cleaned or (text or "").strip()

# 自带提问意图的词；都没有就说明只是个名词短语（如"那 SLA 呢"）
_INTENT_WORDS = (
    "为什么", "为何", "怎么", "如何", "是什么", "什么", "哪些", "哪种", "是否",
    "多少", "吗", "影响", "原因", "机理", "原理", "区别", "对比", "优缺点", "能否",
    "可以", "需要", "建议", "推荐", "how", "why", "what", "which", "does", "is",
)

# 改写结果常以"请解释…的具体方法"这类祈使句出现，本身没有疑问词。
# 只按疑问词判断会把它误判成无效输出，进而退回规则拼接、拉低检索质量。
_REQUEST_WORDS = (
    "请", "说明", "解释", "分析", "介绍", "给出", "列出", "简述", "总结",
    "比较", "对比", "讲讲", "梳理", "评估",
)

REWRITE_PROMPT = f"""你是增材制造问答系统的"问题改写器"。用户连续提问时，后一句常省略主语和意图，
例如先问"铅酸电池在低温下为何容量下降？"，接着只问"那充电倍率呢？"。
你的任务是把后一句改写成能脱离对话历史独立理解的完整问题。

规则：
1. 继承上一轮问题的提问意图与关注点，只替换用户新指定的工艺/材料/缺陷等对象。
   上例应改写为：充电倍率如何影响铅酸电池的低温容量？
2. 用户没有换对象时，把"它""这个""该工艺""那种材料"等指代补成具体名词。
3. 用户本轮没有明确提到新的增材制造工艺时，必须沿用上一轮的工艺，不得自行换成其他工艺
   （尤其不得套用本说明里的示例内容）。
4. 只改写问题，不要回答问题、不要罗列资料、不要编造数值、标准号、文献或实验结论。
5. 最新问题本身已完整（自带工艺对象和提问意图）时，原样输出。
6. 只输出改写后的那一句话，不超过 {MAX_QUESTION_CHARS} 字。不要任何前缀、解释、序号或 Markdown。"""


def detect_processes(text):
    """从文本里识别结构性工艺 key，按 processes.json 的 priority 从高到低返回。"""
    if not text:
        return []
    hits = score_by_key(text, {k: PROCESS_KEYWORDS.get(k, []) for k in FILTERABLE_KEYS})
    return sorted(hits, key=lambda k: -PROCESS_PRIORITY.get(k, 0))


def needs_rewrite(question, history=None):
    """判断是否值得改写。问题已完整时跳过，避免多一次模型调用和改写引入的偏差。"""
    q = (question or "").strip()
    if not q:
        return False
    if not [h for h in (history or []) if (h.get("content") or "").strip()]:
        return False
    if len(q) <= 12:
        return True
    if any(mark in q for mark in _ANAPHORA):
        return True
    if detect_processes(q) and not any(w in q.lower() for w in _INTENT_WORDS):
        return True
    return False


def _last_user_question(history, current):
    for item in reversed(history or []):
        if item.get("role") != "user":
            continue
        text = (item.get("content") or "").strip()
        if text and text != current:
            return text
    return ""


def _history_block(history, current):
    items = [h for h in (history or []) if (h.get("content") or "").strip()]
    while items and (items[-1].get("content") or "").strip() == current:
        items.pop()
    items = items[-(MAX_HISTORY_TURNS * 2):]

    lines = []
    for h in items:
        is_user = h.get("role") == "user"
        raw = h.get("content") or ""
        text = strip_excludes(raw) if is_user else raw
        text = re.sub(r"\s+", " ", text).strip()
        limit = MAX_USER_CHARS if is_user else MAX_ASSISTANT_CHARS
        lines.append(f"{'用户' if is_user else '助手'}：{text[:limit]}")
    return "\n".join(lines) or "（无历史）"


def _parse_output(raw):
    """从模型输出里取出改写后的一句话。

    小模型常不守格式：加"完整问题：""序号""引号"或包一层 Markdown，
    这里统一清洗；只认第一条非空行，多余内容一律丢弃。
    """
    text = re.sub(r"```.*?```", "", raw or "", flags=re.S).strip()
    line = ""
    for candidate in text.splitlines():
        candidate = candidate.strip()
        if candidate:
            line = candidate
            break
    line = line.lstrip("-*# ＞>").strip()
    line = re.sub(r"^(完整问题|改写结果|改写后的问题|问题)\s*[:：]\s*", "", line)
    line = line.strip().strip("`\"'“”「」『』 ")
    return line.strip().strip("。").strip()


def _valid(new_question):
    if not new_question:
        return False
    if len(new_question) < 6 or len(new_question) > MAX_QUESTION_CHARS:
        return False
    # 明显在作答而不是在提问
    if new_question.startswith(("答案", "回答", "根据资料", "检索结果", "以下是")):
        return False
    # 改写结果必须还是个"问题"：带疑问词、祈使动词，或问号
    low = new_question.lower()
    has_intent = any(w in low for w in _INTENT_WORDS)
    has_request = any(w in new_question for w in _REQUEST_WORDS)
    has_mark = "？" in new_question or "?" in new_question
    return has_intent or has_request or has_mark


def _strip_process_keywords(text, keys):
    out = text or ""
    for key in keys:
        for kw in PROCESS_KEYWORDS.get(key, []):
            kw = (kw or "").strip()
            if not kw:
                continue
            if kw.isascii():
                out = re.sub(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", "", out, flags=re.I)
            else:
                out = out.replace(kw, "")
    return re.sub(r"\s+", " ", out).strip(" ，。、,;；")


def _fallback(original, prev_question):
    """模型不可用时的规则改写。

    把上一轮问题里的旧工艺名去掉，只留追问意图，再换成本轮工艺，
    避免把 FDM 的字样带进 SLA 的检索语句里。
    """
    keys = detect_processes(original)
    if not keys:
        return f"请结合上文继续回答：{original}（上一轮问题：{prev_question}）"

    names = "、".join(process_label(k) for k in keys)
    intent = _strip_process_keywords(strip_excludes(prev_question), detect_processes(prev_question))
    if len(intent) < 4:
        intent = strip_excludes(prev_question)
    return f"请针对 {names}，回答同一个问题：{intent}（本轮追问：{strip_excludes(original)}）"


def _rewrite_conflict(original, new_question, prev):
    """改写结果是否凭空换了工艺。

    3B 模型常把 prompt 示例里的工艺抄进来（行例"那 SLA 呢"），或者保留上一轮的
    旧工艺。规则：
    - 本轮原话点名了工艺：改写结果必须包含它；且不得夹带上一轮有、本轮没有的其他工艺
    - 本轮原话没点名工艺：若改写结果出现了工艺，必须是上一轮出现过的
    """
    new_keys = detect_processes(new_question)
    orig_keys = detect_processes(original)
    prev_keys = detect_processes(prev)
    if orig_keys:
        if not any(k in new_keys for k in orig_keys):
            return True
        if any(k in new_keys and k not in orig_keys for k in prev_keys):
            return True
        return False
    if new_keys and prev_keys and not any(k in new_keys for k in prev_keys):
        return True
    return False


def rewrite_question(question, history=None, enabled=True, hint=""):
    """把省略式追问改写成完整问题。

    返回 dict：
        question   —— 用于检索与生成的最终问题
        original   —— 用户原话
        rewritten  —— 是否真的改写过
        process    —— 识别到的工艺 key（None 表示不限定）
        reason     —— 改写方式（模型改写 / 规则回退 / 无需改写 / 无可用历史 …）
    """
    original = (question or "").strip()
    info = {
        "question": original,
        "original": original,
        "rewritten": False,
        "process": None,
        "reason": "",
    }
    if not original:
        info["reason"] = "空问题"
        return info

    prev = _last_user_question(history, original)
    if not enabled:
        info["process"] = (detect_processes(original) or [None])[0]
        info["reason"] = "改写已关闭"
        return info
    if not prev:
        info["process"] = (detect_processes(original) or [None])[0]
        info["reason"] = "无可用历史"
        return info
    if not needs_rewrite(original, history):
        info["process"] = (detect_processes(original) or [None])[0]
        info["reason"] = "问题已完整"
        return info

    if hint:
        context = f"会话状态（早于下列历史的既有结论，优先采信）：\n{hint}\n\n对话历史：\n{_history_block(history, original)}"
    else:
        context = f"对话历史：\n{_history_block(history, original)}"

    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"{context}\n\n最新问题：{original}"},
    ]

    error = ""
    try:
        raw = chat(messages, model=AUX_MODEL, temperature=0.0)
    except OllamaError as e:
        raw, error = "", str(e)

    new_question = _parse_output(raw)
    if _valid(new_question):
        if _rewrite_conflict(original, new_question, prev):
            # 模型改写凭空换了工艺，退回规则改写（保留上一轮意图与本轮对象）
            new_question = _fallback(original, prev)
            info["reason"] = "规则回退（改写工艺与上文冲突）"
        else:
            info["reason"] = "模型改写" if new_question != original else "问题已完整"
    else:
        new_question = _fallback(original, prev)
        info["reason"] = "规则回退" + (f"（{error}）" if error else "（模型输出不合格）")

    info["question"] = new_question
    info["rewritten"] = new_question != original
    # 顺序很重要：先看本轮原话，再看改写结果。
    # 改写结果里可能残留上一轮的工艺名，会被误判成旧工艺。
    info["process"] = (
        (detect_processes(original) or [None])[0]
        or (detect_processes(new_question) or [None])[0]
    )
    return info
