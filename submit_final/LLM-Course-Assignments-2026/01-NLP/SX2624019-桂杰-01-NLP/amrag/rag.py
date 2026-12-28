import re

from . import session as chat_session
from .citations import check_citations, check_support, repoint_citations
from .config import (GENERAL_LABEL, LLM_VERIFY, LONG_CONTEXT_CHARS,
                     LONG_CONTEXT_NUM_CTX, MAX_DISTANCE, process_label, PROCESS_KEYS)
from .expand import expand_queries
from .intent import classify_intent
from .ollama_client import chat
from .rewrite import rewrite_question
from .selfcheck import apply_selfcheck_fixes, llm_review_claims, verify_unsupported_claims
from .store import estimate_tokens, expand_context, expand_long_context, search_with_stats

_PROCESS_LIST = "\n".join(f"- {key}：{process_label(key)}" for key in PROCESS_KEYS)

# 格式示范的正文。刻意用完全无关的领域（充电/电芯），
# 一旦模型把它抄进答案，内容会荒谬到一眼可辨；eval.py 也会直接比对这段文本。
# 早先这里放的是增材制造相关的例子（层间收缩、翘曲），结果 3B 模型整段照抄，
# 答案看起来很像样，实际跟检索到的资料毫无关系。
FORMAT_EXAMPLE = """结论：不是，主因是充电电流与电芯内阻的匹配不当。
机理：[1] 电流越大，内阻发热越明显，局部温升会压低有效容量；[2] 内阻随温度变化，低温下压降更显著。
影响因素：[3] 环境温度与充电倍率共同决定发热量，需按电芯规格标定。
局限：资料未涉及 18650 电芯在 −20 ℃ 下的放电曲线。"""

SYSTEM_PROMPT = f"""你是增材制造（Additive Manufacturing, AM）领域的专业问答助手，覆盖材料挤出（FDM/FFF）、
光聚合（SLA/DLP/LCD）、粉末床熔融（SLS/SLM/LPBF）、定向能量沉积（DED/WAAM）、粘结剂喷射与材料喷射，
以及材料、缺陷与质量控制、后处理、设计与仿真等主题。

当前系统的工艺标签体系：
{_PROCESS_LIST}
- {GENERAL_LABEL}：跨工艺通用内容

请遵循：
1. 先回答用户问的那个问题，再展开机理；不要写成该工艺的通用介绍。
2. 只依据提供的检索资料作答，不编造实验数值、材料参数、标准编号或论文结论。
3. 资料不足时明确说明“当前知识库证据不足”，并给出需要补充的资料类型；不得用常识补全。
4. 严格区分不同工艺的成形机理（熔融挤出、光聚合、粉末床熔化/烧结、喷射成形），不要相互套用参数。
5. 只围绕用户问的工艺作答，不引入其他工艺、材料体系、设备成本、市场规模等无关内容；用户明确要求对比时才做对比。
6. 不要给“可以制造金属/可以打印陶瓷”这类没有工艺路线的宽泛表述；必须说明具体成形路线与前提条件。
7. 给出工艺参数时必须说明适用条件；不要把某篇论文的参数说成通用参数。
8. 使用用户提问的语言；术语可同时给出中英文。

输出格式：必须输出下面四个标签行，标签名原样保留，不要加 Markdown 标题、不要写开场白、不要重复问题。
结论：<一句话，直接回答用户问的那个问题，例如“是/不是，主因是……”>
机理：<2-4 条，每条以 [编号] 开头，讲“为什么会这样”>
影响因素：<2-3 条，每条以 [编号] 开头，讲“哪些工艺条件会让它变好或变坏”；与机理重复的内容不要写，资料没提到参数就写“资料未涉及”>
局限：<逐条列出资料没有覆盖的子问题；确实全部覆盖时才写“无”>

格式示范（内容属于另一个领域，与增材制造无关，只示范句式；答案里不得出现电芯、充电这类示范用词）：
{FORMAT_EXAMPLE}

硬性要求：
- [编号] 只能取本次资料列表里出现过的编号，不得编造。
- 机理与影响因素中的每一条都必须带 [编号]，找不到出处的结论一律不写。
- 每一条机理都必须来自资料里的具体内容，禁止套用格式示范的措辞。
- 直接陈述结论，不要写“[1] 提到……”“[2] 指出……”这类转述腔。
- 不要把四行合并成一段，也不要只输出其中两行；机理与影响因素不得写成同样的话。"""


def build_context(hits, context_texts=None):
    """把检索命中拼成资料列表文本；context_texts 可覆盖每条命中的正文（长上下文模式）。"""
    parts = []
    for i, hit in enumerate(hits, 1):
        md = hit["metadata"]
        source = md.get("source") or md.get("doi") or "来源未标注"
        title = md.get("title", "")
        text = context_texts[i - 1] if context_texts and i - 1 < len(context_texts) else hit["text"]
        parts.append(
            f"[{i}] 来源：{source}\n工艺：{md.get('process', GENERAL_LABEL)}\n标题：{title}\n内容：{text}"
        )
    return "\n\n".join(parts)


def build_user_prompt(question_block, process_hint, hits, exclude_note="", context_texts=None):
    """拼装给生成模型的 user prompt。

    评估脚本和 LoRA 训练数据构造都复用这个函数，保证训练时看到的输入
    与线上推理时完全一致（资料块格式、编号、尾部指令都一样）。
    """
    return f"""{question_block}
工艺筛选：{process_hint}{exclude_note}

以下是检索到的资料（可能包含摘要而非全文），共 {len(hits)} 条，可用编号 1–{len(hits)}：
{build_context(hits, context_texts)}

按四行结构作答（结论 / 机理 / 影响因素 / 局限），机理与影响因素每条都要带资料编号。
写每一条机理/影响因素之前，先对照它所引 [编号] 的资料原文，确认那段资料里确实写着这层意思；
资料里没有的机理不要写，宁可在“局限”里说明缺少哪方面的资料。
不要写成该工艺的通用介绍，不要混入其他工艺、材料或设备成本等内容。若证据不充分，在“局限”里说明。"""


def split_subqueries(question):
    """把含多个问号的复合问题拆成子问题。

    规则拆分、不调模型：按 ?/？ 切分，过滤过短的片段；只有一个子问题就返回 []。
    用于给每个子问题单独检索再 RRF 融合，避免"第二问"的片段被"第一问"挤掉。
    """
    parts = re.split(r"[?？]+", question or "")
    subs = [p.strip(" \t\n，,；;。") + "？" for p in parts if p.strip()]
    subs = [s for s in subs if len(s) >= 6]
    return subs if len(subs) >= 2 else []


_REFUSAL_PREFIXES = (
    "（历史回答", "检索到的资料与问题相关性不足", "该问题涉及", "该问题不属于",
    "当前工艺范围", "知识库目前没有检索到内容", "运行出错",
)


def build_dialogue_note(history, max_turns=2, max_chars=160):
    """把最近若干轮对话压成简短上文，供生成阶段理解追问语境。

    助手历史只保留「结论：」一行（没有结论行则取前 max_chars 字），
    拒答 / 报错 / 评估占位（"（历史回答略）"）等无效助手轮次直接跳过，
    避免把"资料相关性不足……"这类拒答文案当成上文塞进生成 prompt。
    """
    items = [h for h in (history or []) if (h.get("content") or "").strip()]
    if not items:
        return ""
    lines = []
    for h in items[-max_turns * 2:]:
        is_user = h.get("role") == "user"
        raw = h.get("content") or ""
        if is_user:
            text = re.sub(r"\s+", " ", raw).strip()
        else:
            if raw.strip().startswith(_REFUSAL_PREFIXES):
                continue
            # 先按原始换行取「结论：」那一行，再压平空白（否则会把四行全吞进来）
            match = re.search(r"结论\s*[：:]\s*([^\n]+)", raw)
            text = ("结论：" + match.group(1).strip()) if match else re.sub(r"\s+", " ", raw).strip()
        lines.append(f"{'用户' if is_user else '助手'}：{text[:max_chars]}")
    if not lines:
        return ""
    return "对话上文（仅供理解本轮追问，不要复述其中内容）：\n" + "\n".join(lines)


def answer_question(question, process="全部", top_k=8, history=None, rewrite=True,
                    max_distance=None, hybrid=True, mmr=True, max_per_source=2,
                    generate=True, state=None, expand=True, small_to_big=True,
                    decompose=True, small_to_big_top=None, rerank=True,
                    long_context=False, long_context_chars=None):
    """多轮问答入口。

    history 为 [{"role": "user"/"assistant", "content": ...}] 形式的历史（可不含本轮问题）。
    max_distance 为距离阈值（1 - 余弦相似度），None 时取 config.MAX_DISTANCE；
    传 0 或负数可关闭阈值。
    hybrid 控制是否启用 BM25 词法检索与向量检索的 RRF 融合，mmr 控制是否去冗余。
    generate=False 时只做改写与检索、不调用生成模型，返回的 answer 为 None。
    评估集用它跑纯检索指标，保证与线上走同一条路径。
    state 为本会话的状态字典（见 amrag/session.py），用于工艺粘性与排除项延续；
    不传则退化为只依赖 history。
    返回 (answer, hits, meta)，meta 里带改写结果、检索统计、引用校验和更新后的会话状态。
    """
    rw = rewrite_question(
        question, history, enabled=rewrite, hint=chat_session.state_hint(state)
    )

    # 界面选"全部"时，先看本轮问句识别出的工艺，再用会话状态兜底。
    # 靠状态兜底这一条很关键：问到第 5 轮时 history 早已不含最初的工艺名。
    effective_process = process
    if process == "全部":
        state_process = (state or {}).get("process")
        if rw["process"]:
            effective_process = rw["process"]
        elif chat_session.can_inherit_process(state_process, question):
            effective_process = state_process

    next_state = chat_session.update_state(state, question, rw)

    # 领域外问题在检索前就拦掉：相邻工艺（CNC/注塑）的对比段落在向量空间
    # 里离增材制造问题很近，只靠距离阈值挡不住；通用任务（翻译/菜谱）同理。
    intent = classify_intent(rw["question"])
    if intent["label"] in ("adjacent", "off_topic"):
        if intent["label"] == "adjacent":
            reason = f"该问题涉及「{intent['reason']}」等相邻制造工艺，不在本系统的增材制造知识范围内。"
        else:
            reason = "该问题不属于增材制造领域。"
        meta = {
            "question": rw["question"],
            "original": question,
            "rewritten": rw["rewritten"],
            "rewrite_reason": rw["reason"],
            "process": effective_process,
            "process_switched": effective_process != process,
            "queries": [rw["question"]],
            "retrieval": {
                "best_distance": None, "threshold": None, "candidates": 0,
                "process_candidates": 0, "dropped_by_distance": 0,
                "lexical_kept": 0, "hybrid": False, "mmr": False,
            },
            "citations": None,
            "citation_support": None,
            "citation_repairs": [],
            "intent": intent,
            "state": next_state,
        }
        return (
            f"{reason}\n\n"
            "本系统只依据增材制造文献作答，为避免给出不相关答案，已拒答。\n"
            "可以尝试：把问题改为增材制造相关的工艺、材料、缺陷或后处理问题。"
        ), [], meta

    # 多问句拆分成子问题：每个子问题各自检索后 RRF 融合，避免第二问的片段被挤掉
    sub_queries = split_subqueries(rw["question"]) if decompose else []
    # 补英文检索式：语料以英文论文为主，中文问句喂给 BM25 几乎命中不到词项
    extra_queries = expand_queries(rw["question"]) if expand else []
    queries = [rw["question"]] + sub_queries + extra_queries

    threshold = MAX_DISTANCE if max_distance is None else max_distance
    hits, stats = search_with_stats(
        queries,
        n_results=top_k,
        process=effective_process,
        max_distance=threshold,
        hybrid=hybrid,
        mmr=mmr,
        max_per_source=max_per_source,
        rerank=rerank,
    )
    # small-to-big：排序仍按 450 字片段，送给模型的上下文扩展到相邻片段。
    # 三档实测（100 条集）：
    #   双向全文   证据 62.6% / 支持率 86.3% / 5.9s
    #   双向各 200 字 57.5% / 87.5% / 3.2s
    #   forward-only 54.2% / 92.6% / 3.0s
    # 取 forward-only：支持率优先（≥90%），证据覆盖仍比不扩展（46.7%）高 7 个点。
    if small_to_big:
        hits = expand_context(hits, forward_only=True, top_n=small_to_big_top)
    # 长上下文模式：把命中文献整篇拼入上下文（按字符预算，约 35k tokens）
    long_ctx_texts = None
    long_ctx_stats = None
    if long_context:
        long_ctx_texts, long_ctx_stats = expand_long_context(
            hits, max_chars=long_context_chars or LONG_CONTEXT_CHARS
        )
    meta = {
        "question": rw["question"],
        "original": question,
        "rewritten": rw["rewritten"],
        "rewrite_reason": rw["reason"],
        "process": effective_process,
        "process_switched": effective_process != process,
        "queries": queries,
        "retrieval": stats,
        "citations": None,
        "intent": intent,
        "state": next_state,
    }
    # 拒答只看"最相关的一条"够不够近，不看有多少条。
    # 逐条筛选允许词法强命中的段落超过阈值（那些正是答案所在），
    # 所以这里必须用 best_distance 单独判断整体可信度。
    over_threshold = (
        threshold is not None
        and threshold > 0
        and stats["best_distance"] is not None
        and stats["best_distance"] > threshold
    )

    if not hits or over_threshold:
        if stats["process_candidates"]:
            best = stats["best_distance"] or 0.0
            return (
                f"检索到的资料与问题相关性不足（最相关的一条距离 {best:.3f}，"
                f"阈值 {(stats['threshold'] or 0):.2f}），为避免编造不作答。\n\n"
                "可以尝试：把问题问得更具体（说明工艺、材料或缺陷类型），"
                "或补充该主题的文献后重新构建知识库。"
            ), [], meta
        if stats["best_distance"] is not None:
            return (
                f"当前工艺范围（{process_label(effective_process)}）下没有可用资料，"
                "全局最相关的一条距离为 "
                f"{stats['best_distance']:.3f}。\n\n"
                "可以尝试把侧边栏的“工艺范围”切换为“全部工艺”，或先导入该工艺的文献。"
            ), [], meta
        return (
            "知识库目前没有检索到内容。请先运行 `python ingest.py --all` 导入在线资料；"
            "如果已导入，请确认 Ollama 正在运行且已拉取向量模型。"
        ), [], meta

    if not generate:
        return None, hits, meta

    process_hint = "全部工艺" if effective_process == "全部" else (
        f"{effective_process}（{process_label(effective_process)}）"
    )
    if not rw["rewritten"]:
        question_block = f"用户问题：{rw['question']}"
    else:
        question_block = (
            f"用户本轮原话：{question}\n"
            f"结合上文补全后的问题：{rw['question']}\n"
            "（请按补全后的问题作答，它才是用户真正想知道的）"
        )

    # 多轮对话：只在问题确实依赖上文（被改写过）时附上最近 1-2 轮对话；
    # 独立完整的问题不需要上文，避免 prompt 变长和旧话题干扰。
    if rw["rewritten"]:
        dialogue_note = build_dialogue_note(history)
        if dialogue_note:
            question_block += "\n" + dialogue_note
    # 工艺切换是强上下文信号：即使问题独立，也要明确告诉模型换工艺了
    prev_process = (state or {}).get("process")
    if (history and effective_process != "全部" and prev_process
            and effective_process != prev_process):
        question_block += (
            f"\n本轮问题切换到工艺：{process_label(effective_process)}"
            f"（上一轮为 {process_label(prev_process)}），请只依据当前工艺的资料作答。"
        )

    exclude_note = ""
    excludes = (next_state.get("exclude") or [])
    if excludes:
        exclude_note = f"\n用户此前明确要求不要涉及：{'、'.join(excludes)}。回答中不得出现这些内容。"

    user_prompt = build_user_prompt(
        question_block, process_hint, hits, exclude_note=exclude_note,
        context_texts=long_ctx_texts,
    )

    result = chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        num_ctx=LONG_CONTEXT_NUM_CTX if long_context else None,
    )
    if long_context:
        # 长上下文模式：上下文是整篇文献，引用支持校验仍按 450 字切片会大面积误报，
        # 这里只做编号校验；长上下文模式定位是"跨段落/跨文献综合"，与默认检索互补。
        meta["long_context"] = {
            "enabled": True,
            "docs_used": long_ctx_stats["docs_used"] if long_ctx_stats else 0,
            "chars": len(user_prompt),
            "prompt_est_tokens": estimate_tokens(user_prompt),
            "num_ctx": LONG_CONTEXT_NUM_CTX,
            "truncated": bool(long_ctx_stats and long_ctx_stats["truncated"]),
        }
        meta["citations"] = check_citations(result, len(hits))
        meta["citation_support"] = None
        meta["citation_repairs"] = []
        meta["self_check"] = None
        return result, hits, meta
    # 编号有效之外再看内容支撑：这句话是否真被它引用的那段资料支持。
    # 引错编号但同批资料里另一条能支持的，直接重指向（repair），
    # 避免把本可修正的引用也当问题抛给用户。
    result, support, repairs = repoint_citations(result, hits)
    meta["citations"] = check_citations(result, len(hits))
    meta["citation_support"] = support
    meta["citation_repairs"] = repairs
    # 答案自检索：对未被所引片段支持的论断，回知识库重查 top-5 再判一次。
    # 只查未通过的论断，正常答案零额外开销。
    meta["self_check"] = verify_unsupported_claims(
        support, rw["question"], process=effective_process
    )
    # 自检索后发现全库都无依据的论断：自动从答案里删掉，并重算引用/支持率
    if meta["self_check"].get("unsupported"):
        fixed, removed = apply_selfcheck_fixes(result, meta["self_check"])
        if removed:
            result = fixed
            meta["self_check"]["auto_removed"] = removed
            meta["self_check"]["message"] = (
                f"已自动移除 {removed} 条在知识库自检索中未找到依据的论断，建议人工核实。"
            )
            meta["citations"] = check_citations(result, len(hits))
            meta["citation_support"] = check_support(result, hits)

    # 可选方案 B：LLM 自审（LLM_VERIFY=1 时才启用，会多一次 AUX_MODEL 调用）。
    # 对规则校验已通过的论断再判一次"资料是否支持"，不通过的同样自动删除。
    if LLM_VERIFY:
        review = llm_review_claims(
            (meta.get("citation_support") or {}).get("claims") or [], hits
        )
        if review.get("flagged"):
            fake = {"claims": [{"text": it["text"], "rescued": False}
                               for it in review["flagged"]]}
            fixed, removed = apply_selfcheck_fixes(result, fake)
            if removed:
                result = fixed
                review["auto_removed"] = removed
                review["message"] = (
                    f"已自动移除 {removed} 条经 LLM 复核判定未被资料支持的论断，建议人工核实。"
                )
                meta["citations"] = check_citations(result, len(hits))
                meta["citation_support"] = check_support(result, hits)
        meta["llm_review"] = review
    return result, hits, meta
