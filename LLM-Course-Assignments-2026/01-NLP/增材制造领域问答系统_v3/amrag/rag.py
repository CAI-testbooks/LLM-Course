from . import session as chat_session
from .citations import check_citations
from .config import GENERAL_LABEL, MAX_DISTANCE, process_label, PROCESS_KEYS
from .expand import expand_queries
from .ollama_client import chat
from .rewrite import rewrite_question
from .store import search_with_stats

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


def answer_question(question, process="全部", top_k=5, history=None, rewrite=True,
                    max_distance=None, hybrid=True, mmr=True, max_per_source=2,
                    generate=True, state=None, expand=True):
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

    # 补英文检索式：语料以英文论文为主，中文问句喂给 BM25 几乎命中不到词项
    extra_queries = expand_queries(rw["question"]) if expand else []
    queries = [rw["question"]] + extra_queries

    threshold = MAX_DISTANCE if max_distance is None else max_distance
    hits, stats = search_with_stats(
        queries,
        n_results=top_k,
        process=effective_process,
        max_distance=threshold,
        hybrid=hybrid,
        mmr=mmr,
        max_per_source=max_per_source,
    )
    next_state = chat_session.update_state(state, question, rw)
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

    context_parts = []
    for i, hit in enumerate(hits, 1):
        md = hit["metadata"]
        source = md.get("source") or md.get("doi") or "来源未标注"
        title = md.get("title", "")
        context_parts.append(
            f"[{i}] 来源：{source}\n工艺：{md.get('process', GENERAL_LABEL)}\n标题：{title}\n内容：{hit['text']}"
        )
    context = "\n\n".join(context_parts)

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

    exclude_note = ""
    excludes = (next_state.get("exclude") or [])
    if excludes:
        exclude_note = f"\n用户此前明确要求不要涉及：{'、'.join(excludes)}。回答中不得出现这些内容。"

    user_prompt = f"""{question_block}
工艺筛选：{process_hint}{exclude_note}

以下是检索到的资料（可能包含摘要而非全文），共 {len(hits)} 条，可用编号 1–{len(hits)}：
{context}

按四行结构作答（结论 / 机理 / 影响因素 / 局限），机理与影响因素每条都要带资料编号。
不要写成该工艺的通用介绍，不要混入其他工艺、材料或设备成本等内容。若证据不充分，在“局限”里说明。"""

    result = chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])
    meta["citations"] = check_citations(result, len(hits))
    return result, hits, meta
