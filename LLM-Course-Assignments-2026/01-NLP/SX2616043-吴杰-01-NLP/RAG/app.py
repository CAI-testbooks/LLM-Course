# -*- coding: utf-8 -*-
"""Gradio 中文 Web 界面：多轮对话 + 可展开的真实英文引用来源。

启动：
    python app.py
    python app.py --server-port 7861 --share
"""

from __future__ import annotations

import argparse
import html
import sys

import gradio as gr

from config import DEFAULT_TOP_K, MAX_NEW_TOKENS
from rag_chat import ECGRAGChat, IndexMissingError

DISCLAIMER = (
    "> **本系统仅用于课程教学与研究演示，不构成医疗诊断或治疗建议。**\n"
    "> 回答基于英文心电临床病历文本检索生成，仅供参考，任何临床决策请遵循执业医师判断。"
)

_chat_engine: ECGRAGChat | None = None


def get_engine() -> ECGRAGChat:
    """全局只加载一次模型（Gradio 队列并发上限为 1，避免重复加载占满资源）。"""
    global _chat_engine
    if _chat_engine is None:
        _chat_engine = ECGRAGChat(group="main", top_k=DEFAULT_TOP_K,
                                  retrieval_mode="hybrid", load_llm=True)
    return _chat_engine


def render_sources(result: dict) -> str:
    """把真实检索到的英文 chunk 渲染为可展开的引用区域。"""
    sources = result.get("sources", [])
    cited = result.get("cited", [])
    if not sources:
        msg = "本轮未检索到参考资料"
        if result.get("use_rag"):
            msg += "（或当前为直接回答模式）"
        return f"<p style='color:#666'>{html.escape(msg)}</p>"

    score_label = "RRF 融合分" if result.get("retrieval_mode") == "hybrid" else "相似度"
    parts = [f"<p><b>本轮检索到 {len(sources)} 条英文资料</b>；"
             f"检索模式：{result.get('retrieval_mode', 'dense')}；"
             f"模型合法引用：{('、'.join('#%d' % i for i in cited)) or '无'}</p>"]
    expansion = result.get("query_expansion") or {}
    if expansion.get("matched"):
        terms = "；".join(f"{m['zh']} → {m['en']}" for m in expansion["matched"])
        parts.append(
            "<p style='color:#555;font-size:13px'><b>查询扩展</b>（中文术语 → 英文检索词）："
            f"{html.escape(terms)}</p>"
        )
    for s in sources:
        mark = "【已引用】" if s["index"] in cited else "【未引用】"
        parts.append(
            "<details style='margin:6px 0;border:1px solid #ddd;border-radius:6px;padding:8px'>"
            f"<summary style='cursor:pointer'>{mark} <b>#{s['index']}</b> "
            f"　{s['source_file']}　记录 {s['source_index']}　chunk {s['chunk_index']}　"
            f"字段 {s['field_type']}　{score_label} {s['score']}</summary>"
            f"<div style='margin-top:8px;color:#555;font-size:12px'>chunk_id: {s['chunk_id']}</div>"
            "<pre style='white-space:pre-wrap;word-break:break-word;background:#f7f7f7;"
            f"padding:8px;border-radius:4px;font-size:13px'>{html.escape(s['text'])}</pre>"
            "</details>"
        )
    return "".join(parts)


def respond(message: str, chat_history: list, use_rag: bool, top_k: int):
    """发送按钮回调。空输入直接提示，不触发检索。"""
    message = (message or "").strip()
    if not message:
        return "", chat_history, "<p style='color:#c00'>请输入问题后再发送（空输入不会触发检索）。</p>"

    engine = get_engine()
    history = [
        {"role": m.get("role", "user"), "content": m.get("content", "")}
        for m in (chat_history or []) if isinstance(m, dict)
    ]
    chat_history = list(chat_history or [])
    chat_history.append({"role": "user", "content": message})

    try:
        result = engine.answer(message, history=history, use_rag=bool(use_rag),
                               top_k=int(top_k), max_new_tokens=MAX_NEW_TOKENS)
        answer = result["answer"]
        if result.get("warnings"):
            answer += "\n\n（提示：" + "；".join(result["warnings"]) + "）"
        chat_history.append({"role": "assistant", "content": answer})
        return "", chat_history, render_sources(result)
    except Exception as exc:  # noqa: BLE001
        err = f"<p style='color:#c00'>本轮调用失败：{html.escape(str(exc))}</p>"
        chat_history.append({"role": "assistant", "content": f"调用失败：{exc}"})
        return "", chat_history, err


def clear_all():
    return [], "", "<p style='color:#666'>对话已清空。</p>"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="心电专科 RAG 中文问答系统") as demo:
        gr.Markdown("# 心电专科领域中文问答系统（RAG）")
        gr.Markdown(DISCLAIMER)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="对话窗口", height=460)
                msg = gr.Textbox(label="请输入中文问题", placeholder="例如：这份心电图提示左心室肥厚，意味着什么？",
                                 lines=2, max_lines=4)
                with gr.Row():
                    send = gr.Button("发送", variant="primary")
                    clear = gr.Button("清空对话")
                with gr.Row():
                    use_rag = gr.Checkbox(value=True, label="启用检索增强（取消勾选为直接回答基线）")
                    top_k = gr.Slider(minimum=1, maximum=8, value=DEFAULT_TOP_K, step=1,
                                      label="检索条数 top_k")
            with gr.Column(scale=2):
                with gr.Accordion("引用来源（检索到的英文 chunk）", open=True):
                    sources_html = gr.HTML("<p style='color:#666'>提问后在此展示引用来源。</p>")
                gr.Markdown(
                    "说明：回答末尾的【引用：#N】编号可在上方列表中一一对应到英文原文；"
                    "若模型判断资料不足，会按固定拒答文本回复。"
                )

        send.click(respond, inputs=[msg, chatbot, use_rag, top_k],
                   outputs=[msg, chatbot, sources_html])
        msg.submit(respond, inputs=[msg, chatbot, use_rag, top_k],
                   outputs=[msg, chatbot, sources_html])
        clear.click(clear_all, inputs=None, outputs=[chatbot, msg, sources_html])
    return demo


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="心电专科 RAG 中文问答 Gradio 界面")
    parser.add_argument("--server-name", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860, help="端口，默认 7860")
    parser.add_argument("--share", action="store_true", help="生成 Gradio 临时公网链接")
    args = parser.parse_args(argv)

    try:
        get_engine()
    except IndexMissingError as exc:
        print(f"[错误] {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 初始化失败：{exc}")
        return 3

    demo = build_demo()
    demo.queue(default_concurrency_limit=1, max_size=32)
    demo.launch(server_name=args.server_name, server_port=args.server_port,
                share=args.share, show_error=True, inbrowser=False,
                theme=gr.themes.Soft())
    return 0


if __name__ == "__main__":
    sys.exit(main())
