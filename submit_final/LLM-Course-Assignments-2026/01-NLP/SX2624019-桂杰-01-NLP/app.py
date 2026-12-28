import time

import streamlit as st

from amrag import session as chat_session
from amrag.chatlog import log_feedback, log_interaction
from amrag.config import EMBED_MODEL, LLM_MODEL, MAX_DISTANCE, PROCESS_KEYS, process_label
from amrag.ollama_client import OllamaError, check_ollama
from amrag.rag import answer_question
from amrag.store import get_collection

if "chat_state" not in st.session_state:
    st.session_state.chat_state = chat_session.new_state()

st.set_page_config(page_title="增材制造领域智能问答", page_icon="🧪", layout="wide")
st.title("🧪 增材制造领域智能问答系统")
st.caption("本地 Ollama 大模型 + BGE-M3 向量检索 + ChromaDB + 在线公开知识源")

with st.sidebar:
    st.header("系统设置")
    options = ["全部"] + PROCESS_KEYS
    process = st.selectbox(
        "工艺范围",
        options,
        format_func=lambda k: "全部工艺" if k == "全部" else f"{k} · {process_label(k)}",
    )
    top_k = st.slider("检索资料数量", 2, 10, 8)
    rewrite = st.checkbox("多轮问题改写", value=True, help="把“那 SLA 呢”这类省略追问补全成完整问题后再检索")
    expand = st.checkbox("检索式扩展", value=True, help="额外生成英文检索式一起检索；语料以英文论文为主时明显提升术语命中")
    rerank = st.checkbox("交叉编码器重排", value=True, help="需在 .env 配置 RERANK_MODEL；未配置或加载失败时自动跳过")
    long_context = st.checkbox(
        "长上下文模式（>32k tokens）", value=False,
        help="把命中文献整篇拼入上下文（约 35k tokens，num_ctx=40960），较慢；该模式仅做引用编号校验",
    )
    hybrid = st.checkbox("混合检索（BM25+向量）", value=True, help="词法检索与向量检索做 RRF 融合，提升术语匹配")
    mmr = st.checkbox("结果去冗余（MMR）", value=True, help="避免 top-k 全来自同一篇文档的相邻段落")
    distance = st.slider(
        "拒答阈值（向量距离）",
        0.30,
        0.90,
        min(max(MAX_DISTANCE, 0.30), 0.90),
        0.05,
        help="最近一条资料的距离超过该值就判定证据不足并拒答，不再送入模型。调大放宽，调小更严格。",
    )
    st.markdown("---")
    st.write(f"**生成模型：** `{LLM_MODEL}`")
    st.write(f"**向量模型：** `{EMBED_MODEL}`")
    st.caption(f"工艺标签共 {len(PROCESS_KEYS)} 个，可在 `amrag/processes.json` 中增删。")
    if st.button("检查本地 Ollama"):
        try:
            info = check_ollama()
            names = [m.get("name") for m in info.get("models", [])]
            st.success("Ollama 连接正常")
            st.write("已安装模型：", names)
        except OllamaError as e:
            st.error(str(e))
    try:
        st.metric("知识库记录数", get_collection().count())
    except Exception:
        st.metric("知识库记录数", "不可用")

    st.markdown("---")
    st.caption("当前会话状态")
    st.write(f"**话题：** {st.session_state.chat_state.get('focus') or '（尚未开始）'}")
    st.write(f"**工艺：** {process_label(st.session_state.chat_state['process']) if st.session_state.chat_state.get('process') else '（未确定）'}")
    if st.session_state.chat_state.get("exclude"):
        st.write(f"**排除：** {'、'.join(st.session_state.chat_state['exclude'])}")
    if st.button("清空会话"):
        st.session_state.history = []
        st.session_state.chat_state = chat_session.new_state()
        st.session_state.last_record = None
        st.session_state.fb_done = set()
        st.rerun()

st.info(
    "首次使用：先安装 Ollama 并执行 `ollama pull qwen2.5:3b`、`ollama pull bge-m3`，"
    "再运行 `python ingest.py --all` 建立索引。"
)

if "history" not in st.session_state:
    st.session_state.history = []

def render(text):
    """答案用「结论/机理/影响因素/局限」四行结构，单换行会被 Markdown 合并成一段，
    这里补两个空格强制换行。"""
    st.markdown((text or "").replace("\n", "  \n"))


for item in st.session_state.history:
    with st.chat_message(item["role"]):
        render(item["content"])

question = st.chat_input("例如：FDM 打印翘曲的主要原因？ / How does post-curing affect SLA resin properties?")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("正在检索本地知识库并调用本地模型……"):
            started = time.time()
            try:
                answer, sources, meta = answer_question(
                    question,
                    process=process,
                    top_k=top_k,
                    history=st.session_state.history[:-1],
                    rewrite=rewrite,
                    max_distance=distance,
                    hybrid=hybrid,
                    mmr=mmr,
                    state=st.session_state.chat_state,
                    expand=expand,
                    rerank=rerank,
                    long_context=long_context,
                )
                st.session_state.chat_state = meta["state"]
                if meta["rewritten"]:
                    st.caption(f"结合上文改写为：{meta['question']}　（{meta['rewrite_reason']}）")
                if meta["process_switched"]:
                    st.caption(f"检索范围已收窄到：{process_label(meta['process'])}")
                render(answer)
                long_ctx = meta.get("long_context") or {}
                if long_ctx.get("enabled"):
                    st.caption(
                        f"长上下文模式：拼接 {long_ctx.get('docs_used')} 篇文献，"
                        f"prompt 约 {long_ctx.get('prompt_est_tokens')} tokens"
                        f"（num_ctx={long_ctx.get('num_ctx')}）"
                    )
                repairs = meta.get("citation_repairs") or []
                if repairs:
                    st.caption(
                        f"已自动校正 {len(repairs)} 处引用编号："
                        + "；".join(f"{r['from']}→[{r['to']}]" for r in repairs)
                    )
                check = meta["citations"]
                if check and not check["ok"]:
                    st.warning(check["message"])
                support = meta.get("citation_support") or {}
                if support.get("bad"):
                    st.warning(support.get("message") or "存在弱支撑引用，建议人工核实。")
                    with st.expander("查看弱支撑引用"):
                        for cl in support.get("claims") or []:
                            if cl.get("status") == "supported":
                                continue
                            st.markdown(
                                f"- 引用 [{cl.get('best_id')}]：{cl.get('text')} "
                                f"（{cl.get('reason')}，相似度 {cl.get('score')}）"
                            )
                self_check = meta.get("self_check") or {}
                if self_check.get("unsupported"):
                    st.warning(self_check.get("message") or "部分论断自检索未找到依据，建议人工核实。")
                    with st.expander("查看自检索未通过的论断"):
                        for item in self_check.get("claims") or []:
                            if item.get("rescued"):
                                continue
                            st.markdown(
                                f"- {item.get('text')}（原引用 [{item.get('cited_id')}]："
                                f"{item.get('reason')}；自检索未找到支持片段）"
                            )
                elif self_check.get("rescued"):
                    st.caption(self_check.get("message"))
                llm_review = meta.get("llm_review") or {}
                if llm_review.get("flagged"):
                    st.warning(llm_review.get("message") or "LLM 复核发现弱支持论断，建议人工核实。")
                    with st.expander("查看 LLM 复核标出的论断"):
                        for item in llm_review.get("flagged") or []:
                            st.markdown(
                                f"- 引用 [{item.get('cited_id')}]：{item.get('text')}"
                            )
                if sources:
                    with st.expander("查看检索来源"):
                        ret = meta["retrieval"]
                        if ret["dropped_by_distance"]:
                            st.caption(
                                f"另有 {ret['dropped_by_distance']} 条候选因距离超过 "
                                f"{ret['threshold']:.2f} 被丢弃。"
                            )
                        for i, hit in enumerate(sources, 1):
                            md = hit["metadata"]
                            st.markdown(f"**[{i}] {md.get('title') or md.get('source') or '未命名来源'}**")
                            st.caption(
                                f"工艺：{process_label(md.get('process'))} · "
                                f"类型：{md.get('source_type', 'unknown')} · "
                                f"距离：{hit['distance']:.4f}"
                            )
                            st.write((hit["text"] or "")[:1800])
                st.session_state.history.append({"role": "assistant", "content": answer})
                # 交互日志：写入 data/logs/interactions.jsonl，失败不影响主流程
                try:
                    rec_id = log_interaction(
                        answer, sources, meta, question,
                        seconds=time.time() - started,
                    )
                    st.session_state.last_record = {"id": rec_id, "question": question}
                except Exception:
                    pass
            except Exception as e:
                st.error(f"运行出错：{e}")
                try:
                    log_interaction(
                        None, [], {}, question,
                        seconds=time.time() - started, error=str(e),
                    )
                except Exception:
                    pass

last = st.session_state.get("last_record")
fb_done = st.session_state.setdefault("fb_done", set())
if last and last.get("id") and last["id"] not in fb_done:
    st.caption("这次回答对你有帮助吗？反馈会用于后续人工复核与评估集回流。")
    col_up, col_down = st.columns(2)
    rating = None
    if col_up.button("👍 有帮助", key=f"fb_up_{last['id']}"):
        rating = "up"
    if col_down.button("👎 没帮助", key=f"fb_down_{last['id']}"):
        rating = "down"
    if rating:
        try:
            log_feedback(last["id"], rating)
        except Exception:
            pass
        fb_done.add(last["id"])
        st.rerun()
