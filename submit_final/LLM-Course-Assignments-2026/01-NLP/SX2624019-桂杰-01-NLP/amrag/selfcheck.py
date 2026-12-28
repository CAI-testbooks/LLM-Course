"""答案自检索校验（self-RAG 式事后核验）。

check_support 只对照「本次送进 prompt 的资料」；如果某条论断不被所引片段支持，
可能是编造（幻觉），也可能是知识库别处有依据、只是本次没检索到。本模块把
未通过的论断拿回知识库重新检索 top-5，再用更严格的规则判一次：
- 语义相似度 >= 0.62（比 check_support 的 0.55 更高：这里是拿论断去比对
  「任意检索片段」，实测编造论断也能碰到 0.57 的片段，0.55 会误 rescue）
- 论断里的所有度量值都必须出现在候选片段中（check_support 只要求任一命中，
  参考文献编号 [50]、页码 300 之类容易造成假阳性）
- 通过则标记 rescued（记录来源），否则标记 unsupported（界面告警）

只对 check_support 未通过的论断发起检索：多数答案全部通过时没有额外开销。
"""

import re

from .citations import _NUM_RE, _clean_claim, _dot, _measure_values, _normalize
from .store import search_with_stats

# 自检 rescue 的阈值比 SUPPORT_THRESHOLD(0.55) 更严，原因见模块说明
RESCUE_THRESHOLD = 0.62

LLM_VERIFY_PROMPT = """你是严谨的事实核查员。下面每条论断都标注了它所引用的资料片段，请判断论断的核心意思是否被该资料支持。
判定标准：
- 资料明确表达了论断的意思 → 是
- 资料没有提到、意思相反、或论断加入了资料里没有的细节/数字 → 否
逐行输出结论，格式严格为：编号 是  或  编号 否（例如：1 是）。不要解释、不要输出其他内容。

{items}"""


def _num_ok_all(text, chunk_text):
    """论断里所有度量值都必须在片段里找到（没有度量值则通过）。"""
    measures = _measure_values(text)
    if not measures:
        return True
    chunk_nums = []
    for m in _NUM_RE.finditer(chunk_text or ""):
        try:
            chunk_nums.append(float(m.group(0)))
        except ValueError:
            pass
    return all(
        any(abs(v - cv) <= max(abs(v), 1.0) * 1e-3 for cv in chunk_nums)
        for v in measures
    )


def verify_unsupported_claims(support, question, process="全部", top_k=5, threshold=None):
    """对 check_support 未通过的论断做知识库自检索复核。

    support  —— check_support() 返回的 dict
    question —— 改写后的完整问题（作为检索上下文）
    top_k    —— 自检索取的候选数（太小时正确片段可能排不进来：实测 top-3
                最高余弦 0.52，top-5 才找到 0.66 的依据）
    返回 dict：
        checked / rescued / unsupported —— 数量统计
        claims   —— 每条被检查论断的明细（text、cited_id、错因、是否 rescue、找到的来源）
        message  —— 可直接展示给用户的提示
    """
    threshold = RESCUE_THRESHOLD if threshold is None else threshold
    claims = [c for c in (support or {}).get("claims") or []
              if c.get("status") != "supported"]
    result = {"checked": len(claims), "rescued": 0, "unsupported": 0,
              "claims": [], "message": ""}
    if not claims:
        return result

    from .ollama_client import embed_texts

    for c in claims:
        claim_text = c.get("text") or ""
        query = f"{question} {claim_text}".strip()
        try:
            hits, _stats = search_with_stats(
                [question, query], n_results=top_k, process=process,
                max_distance=None, hybrid=True, mmr=False, rerank=False,
            )
        except Exception:
            hits = []
        rescued_by = None
        if hits:
            texts = [(h.get("text") or "") for h in hits]
            try:
                vecs = [_normalize(v) for v in embed_texts([claim_text] + texts)]
                cv = vecs[0]
                ranked = sorted(
                    ((_dot(cv, v), i) for i, v in enumerate(vecs[1:])), reverse=True
                )
            except Exception:
                ranked = []
            for score, i in ranked:
                if score >= threshold and _num_ok_all(claim_text, texts[i]):
                    md = hits[i].get("metadata") or {}
                    rescued_by = {
                        "score": round(score, 3),
                        "source": md.get("source") or md.get("title") or "",
                        "distance": hits[i].get("distance"),
                    }
                    break
        result["claims"].append({
            "text": claim_text,
            "reason": c.get("reason") or "",
            "cited_id": c.get("best_id"),
            "cited_score": c.get("score"),
            "rescued": rescued_by is not None,
            "found": rescued_by,
        })
        if rescued_by is not None:
            result["rescued"] += 1
        else:
            result["unsupported"] += 1

    if result["unsupported"]:
        result["message"] = (
            f"有 {result['unsupported']} 条论断在知识库自检索中未找到依据，"
            "可能为无据推断，建议人工核实。"
        )
    elif result["rescued"]:
        result["message"] = (
            f"有 {result['rescued']} 条弱支撑论断在知识库其他资料中找到了依据。"
        )
    return result


def apply_selfcheck_fixes(answer, self_check):
    """把自检索后仍无依据（unsupported）的论断从句子里删掉，返回 (新答案, 删除条数)。

    只处理「机理 / 影响因素」块（标签行 + 续行，按 ；; 切分，与 extract_claims 口径一致）：
    - 删掉对应分句，其余分句保留
    - 整个块全被删光时保留标签写成「资料未涉及。」，维持四行结构
    - 同一标签的多行（标签行 + 续行）合并成一行输出
    - 「结论」「局限」不动（局限本身就是说明缺什么）
    """
    claims = (self_check or {}).get("claims") or []
    bad = {it.get("text") for it in claims if not it.get("rescued") and it.get("text")}
    if not bad or not answer:
        return answer, 0

    out_lines = []
    removed = 0
    cur_label = None
    cur_kept = []
    collecting = False

    def _take_segments(body):
        nonlocal removed
        kept = []
        for seg in re.split(r"[；;]", body):
            seg = seg.strip()
            if not seg:
                continue
            if _clean_claim(seg) in bad:
                removed += 1
                continue
            kept.append(seg)
        return kept

    def _flush():
        nonlocal collecting, cur_kept
        if collecting:
            if cur_kept:
                out_lines.append(f"{cur_label}：{'；'.join(cur_kept)}")
            else:
                out_lines.append(f"{cur_label}：资料未涉及。")
        collecting = False
        cur_kept = []

    for raw in answer.splitlines():
        line = raw.strip()
        if not line:
            continue
        label, body = None, None
        for lab in ("结论", "机理", "影响因素", "局限"):
            if line.startswith(lab + "：") or line.startswith(lab + ":"):
                label, body = lab, line[len(lab) + 1:]
                break
        if label is not None:
            _flush()
            cur_label = label
            if label in ("机理", "影响因素"):
                collecting = True
                cur_kept = _take_segments(body)
            else:
                out_lines.append(line)
        elif collecting:
            cur_kept.extend(_take_segments(line))
        else:
            out_lines.append(line)
    _flush()
    return "\n".join(out_lines), removed


def llm_review_claims(claims, hits, model=None, max_chunk_chars=450, max_claim_chars=160):
    """用 AUX_MODEL 对「规则校验已通过」的论断做一次事实一致性复核（方案 B）。

    批处理：整份答案的论断放进一次模型调用，要求逐行输出「编号 是/否」。
    模型不可用、输出解析不出任何结论时返回空结果（不误杀）。
    返回 {"checked": n, "flagged": [{text, cited_id, score, verdict}], "message": ""}
    """
    items = []
    target = []
    hits = list(hits or [])
    for c in claims or []:
        if c.get("status") != "supported":
            continue
        cid = c.get("best_id")
        if not cid:
            ids = c.get("ids") or []
            cid = ids[0] if ids else None
        if not cid or not (1 <= cid <= len(hits)):
            continue
        target.append(c)
        text = (hits[cid - 1].get("text") or "")[:max_chunk_chars]
        items.append(
            f"{len(target)}. 论断：{(c.get('text') or '')[:max_claim_chars]}\n"
            f"   所引资料：[{cid}] {text}"
        )
    result = {"checked": len(target), "flagged": [], "message": ""}
    if not target:
        return result

    try:
        from .config import AUX_MODEL
        from .ollama_client import chat

        raw = chat(
            [{"role": "user", "content": LLM_VERIFY_PROMPT.format(items="\n".join(items))}],
            model=model or AUX_MODEL,
            temperature=0.0,
        )
    except Exception:
        return result

    verdicts = {}
    for line in (raw or "").splitlines():
        m = re.match(r"^\s*(\d+)\s*[.、:：]?\s*(是|否)\b", line.strip())
        if m:
            verdicts[int(m.group(1))] = (m.group(2) == "否")
    if not verdicts:
        return result

    for i, c in enumerate(target, 1):
        if verdicts.get(i):
            result["flagged"].append({
                "text": c.get("text"),
                "cited_id": c.get("best_id"),
                "score": c.get("score"),
            })
    if result["flagged"]:
        result["message"] = (
            f"LLM 复核发现 {len(result['flagged'])} 条论断可能未被所引资料支持，建议人工核实。"
        )
    return result
