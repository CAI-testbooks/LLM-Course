"""会话状态：把多轮对话里"应该被记住的东西"显式存下来。

为什么不用 history 重推：
1. history 长度有限。改写只带最近 3 轮，问到第 5 轮时第 1 轮的工艺名早已被截掉，
   于是"那翘曲呢？"这种追问会被当成全新话题，跨工艺资料混进来。
2. 每轮都让 3B 模型从对话里重新推断"当前在聊哪个工艺"，等于把确定性信息
   交给一个不稳定的组件。工艺名是可以直接匹配出来的，不该靠推断。

状态只存三样：当前工艺、当前话题、用户提出的排除项。
"""

from .config import PROCESS_KEYWORDS, STRUCTURAL_KEYS, process_label
from .keywords import match_count
from .rewrite import detect_processes, extract_excludes, strip_excludes

_MAX_EXCLUDE = 6
_FOCUS_CHARS = 80


def new_state(process=None):
    return {"process": process, "focus": "", "exclude": [], "turns": 0}


def update_state(state, question, rewrite_result=None):
    """用一轮问答更新状态，返回新字典（不改原对象，便于 Streamlit 比较）。"""
    st = dict(state or new_state())
    st["turns"] = int(st.get("turns") or 0) + 1
    st["exclude"] = list(st.get("exclude") or [])

    # 工艺：本轮原话里出现就覆盖，否则沿用上一轮；改写结果作为次选
    detected = detect_processes(question or "")
    process = detected[0] if detected else (rewrite_result or {}).get("process")
    if process:
        st["process"] = process

    # 话题：优先记录改写后的完整问题，它比用户短句更有信息量；
    # 排除项另存，不能混进话题（否则会被当成检索意图）
    focus = strip_excludes((rewrite_result or {}).get("question") or question or "")
    if focus:
        st["focus"] = focus[:_FOCUS_CHARS]

    adds = [x for x in extract_excludes(question or "") if x not in st["exclude"]]
    if adds:
        st["exclude"] = (st["exclude"] + adds)[:_MAX_EXCLUDE]
    return st


def from_turns(turns):
    """由历史用户发言快速重建状态（不调用模型，只做关键词匹配）。"""
    st = new_state()
    for turn in turns or []:
        st = update_state(st, turn)
    return st


_CONTINUATION = ("那", "呢", "它", "这个", "该", "这种", "还有", "另外", "换成")


def can_inherit_process(state_process, question):
    """判断本轮能否沿用上一轮的工艺。

    只有"看起来是延续"的追问才允许沿用：问句短，或带明确指代/衔接词，
    且没有提到别的结构性工艺。否则用户其实换了话题，硬套旧工艺会把检索
    引到错误方向（例如"SLA…"之后问"那金属激光打印呢"，被拉回 SLA）。
    """
    if not state_process:
        return False
    q = (question or "").strip()
    if not q:
        return False
    for key in STRUCTURAL_KEYS:
        if key == state_process:
            continue
        if match_count(q, PROCESS_KEYWORDS.get(key, [])):
            return False
    return len(q) <= 12 or any(mark in q for mark in _CONTINUATION)


def state_hint(state, include_exclude=False):
    """压缩成几行，供改写 prompt 使用，比塞整段 history 更省 token。

    默认不带排除项：排除项是"回答时别说什么"，对"把问题补全"没有帮助，
    带上去反而会让小模型把状态回显成输出，导致改写失败退回规则拼接。
    """
    if not state:
        return ""
    parts = []
    if state.get("process"):
        parts.append(f"当前工艺：{process_label(state['process'])}")
    if state.get("focus"):
        parts.append(f"当前话题：{state['focus']}")
    if include_exclude and state.get("exclude"):
        parts.append("用户要求排除：" + "、".join(state["exclude"]))
    return "\n".join(parts)
