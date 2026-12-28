"""引用校验。

第一层 check_citations：核对答案里的编号是否在送入 prompt 的资料范围内。
第二层 check_support：核对"被引用的那条资料是否真的支持这句话"。编号有效
不等于内容支撑——小模型常把一句正确的资料编号配给另一句无关论断，甚至在
没有依据时补一句结论再挂上合法编号。

只做校验，不改写答案——静默删改编号会让读者以为那句话有出处。
"""

import re

# [1] 【1】 [1,2] [1-3] [1、2] 都能识别；括号内最多 3 位数字，
# 因此 "[2024]" 这类年份天然不会命中。
_CITE_RE = re.compile(r"[\[【]\s*(\d{1,3}(?:\s*[-–~,，、]\s*\d{1,3})*)\s*[\]】]")
_RANGE_RE = re.compile(r"(\d{1,3})\s*[-–~]\s*(\d{1,3})")
_SPLIT_RE = re.compile(r"[,，、]")
_MAX_RANGE_SPAN = 20


def parse_citation_ids(text):
    """抽取文本中的所有引用编号，去重并保持出现顺序。"""
    ids = []
    for match in _CITE_RE.finditer(text or ""):
        for part in _SPLIT_RE.split(match.group(1)):
            part = part.strip()
            if not part:
                continue
            rng = _RANGE_RE.fullmatch(part)
            if rng:
                start, end = int(rng.group(1)), int(rng.group(2))
                if start <= end and end - start <= _MAX_RANGE_SPAN:
                    ids.extend(range(start, end + 1))
                continue
            if part.isdigit():
                ids.append(int(part))

    seen, ordered = set(), []
    for i in ids:
        if i <= 0 or i in seen:
            continue
        seen.add(i)
        ordered.append(i)
    return ordered


def check_citations(answer, source_count):
    """核对答案里的引用编号是否都在 1..source_count 范围内。

    返回 dict：
        cited         —— 有效的引用编号（升序）
        invalid       —— 越界的引用编号
        missing       —— 1..source_count 中从未被引用的编号
        has_citation  —— 答案里是否出现了引用编号
        ok            —— 有引用且无越界
        message       —— 可直接展示给用户的提示，无问题时为 ""
    """
    source_count = max(int(source_count or 0), 0)
    ids = parse_citation_ids(answer)
    cited = sorted(i for i in ids if 1 <= i <= source_count)
    invalid = sorted(i for i in ids if i > source_count)
    missing = [i for i in range(1, source_count + 1) if i not in cited]

    if invalid:
        message = (
            f"答案引用了不存在的资料编号 {invalid}，当前仅提供 {source_count} 条资料，"
            "相关语句的出处需要人工核实。"
        )
    elif not ids:
        message = "答案未标注任何引用编号，无法追溯出处。"
    else:
        message = ""

    return {
        "cited": cited,
        "invalid": invalid,
        "missing": missing,
        "has_citation": bool(ids),
        "ok": bool(cited) and not invalid,
        "message": message,
    }


# ---------------------------------------------------------------------------
# 第二层：论断级支持性校验
# ---------------------------------------------------------------------------

_SUPPORT_LABELS = ("机理", "影响因素")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
# 只把「带单位或百分号」的数字视为实验数据。"资料1提到""64/109"这类编号不算。
_MEASURE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:%|％|mm|cm|μm|µm|um|nm|Pa|kPa|MPa|GPa|℃|°C|°\s*C|°|K|s\b|min|h\b|W\b|kW|rpm|Hz|kHz)"
)
# 论断与所引片段的跨语言余弦相似度阈值。
# 阈值用于把"明显不相关"的引用挑出来，宁松勿严（误杀合法答案的代价更高）。
SUPPORT_THRESHOLD = 0.55


def _measure_values(text):
    """提取度量值里的数字（浮点）。"""
    vals = []
    for m in _MEASURE_RE.finditer(text or ""):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            pass
    return vals


def _normalize(vec):
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec] if norm else list(vec)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _clean_claim(text):
    return _CITE_RE.sub("", text).strip(" ：:；;。，,")


def extract_claims(answer):
    """抽出答案里带引用编号、且按格式要求必须带编号的论断。

    只收「机理」「影响因素」两类标签下的论断（含其换行续行，续行通常以 [n] 开头）。
    「局限」行的内容是"资料未涉及……"，本身就不该被要求有资料支持，
    把它算进来会凭空拉低支持率。

    返回列表，每项 {"label", "text", "ids"}；text 去掉编号后的句子。
    """
    claims = []
    current = None  # 当前所处的标签
    for raw in (answer or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        body, label_found = None, None
        for label in ("结论", "机理", "影响因素", "局限"):
            if line.startswith(label + "：") or line.startswith(label + ":"):
                label_found = label
                body = line[len(label) + 1:]
                break
        if label_found is not None:
            current = label_found
        else:
            body = line  # 无标签的行视为上一标签的续行
        if current not in _SUPPORT_LABELS or body is None:
            continue
        for seg in re.split(r"[；;]", body):
            seg = seg.strip()
            if not seg:
                continue
            ids = parse_citation_ids(seg)
            if ids:
                claims.append({
                    "label": current,
                    "text": _clean_claim(seg),
                    "ids": ids,
                    "raw": seg,
                })
    return claims


def _num_ok(text, chunk_text):
    """论断里的度量值是否能在片段里找到（没有度量值则视为通过）。"""
    measures = _measure_values(text)
    if not measures:
        return True
    chunk_nums = []
    for m in _NUM_RE.finditer(chunk_text or ""):
        try:
            chunk_nums.append(float(m.group(0)))
        except ValueError:
            pass
    return any(
        abs(v - cv) <= max(abs(v), 1.0) * 1e-3
        for v in measures for cv in chunk_nums
    )


def check_support(answer, hits, threshold=None, embedder=None):
    """判断带引用的论断是否被其所引用的片段支持。

    判定两件事：
    1. 语义：论断与所引片段的跨语言向量余弦 >= threshold（BGE-M3 中英可对齐）
    2. 数字：论断里出现的数字至少要有一个在所引片段里出现（防止编造实验数值）

    返回 dict：
        claims     —— 每条论断的明细（含 score / best_id / status / reason）
        total      —— 带引用的论断数
        supported  —— 被支持的条数
        support_rate —— supported / total（无论断时为 None）
        bad        —— 不被支持的论断列表（精简版）
        message    —— 可直接展示给用户的提示，无问题时为 ""
    """
    threshold = SUPPORT_THRESHOLD if threshold is None else threshold
    claims = extract_claims(answer)
    hits = list(hits or [])
    if not claims:
        return {
            "claims": [], "total": 0, "supported": 0, "support_rate": None,
            "bad": [], "message": "",
        }
    if not hits:
        return {
            "claims": [], "total": len(claims), "supported": 0,
            "support_rate": 0.0, "bad": [], "message": "没有检索资料可供核对引用。",
        }

    # small-to-big 下每条资料的 text 可能是多个片段拼起来的，直接用拼合后的长文本
    # 算余弦会被稀释（实测支持率 90.8% → 88.1%）。这里按片段分别算、取最高分。
    claim_texts = [c["text"] for c in claims]
    hit_parts = []
    for h in hits:
        parts = h.get("parts")
        if isinstance(parts, (list, tuple)) and parts:
            hit_parts.append([str(p) for p in parts])
        else:
            hit_parts.append([h.get("text", "")])
    flat_parts = [p for ps in hit_parts for p in ps]
    texts = claim_texts + flat_parts
    try:
        if embedder is None:
            from .ollama_client import embed_texts as embedder
        vecs = [_normalize(v) for v in embedder(texts)]
    except Exception:
        return {
            "claims": [], "total": len(claims), "supported": 0,
            "support_rate": None, "bad": [],
            "message": "引用支持性校验未执行（向量服务不可用）。",
        }

    n_claims = len(claims)
    claim_vecs = vecs[:n_claims]
    part_vecs = vecs[n_claims:]
    hit_vecs = []  # 每条资料对应一组片段向量
    k = 0
    for ps in hit_parts:
        hit_vecs.append(part_vecs[k:k + len(ps)])
        k += len(ps)

    details, bad, repair = [], [], []
    for c, cv in zip(claims, claim_vecs):
        scores = []
        for i in c["ids"]:
            if 1 <= i <= len(hit_vecs):
                vs = hit_vecs[i - 1]
                scores.append((max((_dot(cv, v) for v in vs), default=0.0), i))
        if not scores:
            details.append({**c, "score": 0.0, "best_id": None,
                            "status": "unsupported", "reason": "引用了不存在的编号"})
            bad.append(c["text"][:40])
            continue
        score, best_id = max(scores)
        cited_num_ok = _num_ok(c["text"], hits[best_id - 1].get("text", ""))
        ok = (score >= threshold) and cited_num_ok
        reason = ""
        if not ok:
            reason = (
                "与所引片段语义相似度偏低" if score < threshold
                else "度量值在所引片段中找不到"
            )
        # 在所有资料里找最佳匹配：若论断其实被另一条资料支持，
        # 说明只是"编号配错"，可以通过重指向（repoint）修回来
        all_scores = [
            (max((_dot(cv, v) for v in vs), default=0.0), idx)
            for idx, vs in enumerate(hit_vecs, 1)
        ]
        alt_score, alt_id = max(all_scores)
        repairable = (not ok) and (
            alt_score >= threshold and _num_ok(c["text"], hits[alt_id - 1].get("text", ""))
        )
        details.append({**c, "score": round(score, 3), "best_id": best_id,
                        "status": "supported" if ok else "unsupported", "reason": reason,
                        "alt_id": alt_id if repairable else None,
                        "alt_score": round(alt_score, 3)})
        if not ok:
            bad.append(c["text"][:40])
        if repairable:
            repair.append(f"[{best_id}]->[{alt_id}]")

    supported = sum(1 for d in details if d["status"] == "supported")
    total = len(details)
    message = ""
    if bad:
        message = f"有 {len(bad)} 条带引用的论断与其所引资料关联较弱，建议人工核实。"
    return {
        "claims": details,
        "total": total,
        "supported": supported,
        "support_rate": (supported / total) if total else None,
        "bad": bad,
        "repairable": len(repair),
        "repairs": repair,
        "message": message,
    }


def _replace_citation(seg, alt_id):
    """把段落里的引用编号替换成 [alt_id]。连续多个编号只保留一个。"""
    new = _CITE_RE.sub(f"[{alt_id}]", seg)
    return re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", new)


def repoint_citations(answer, hits, threshold=None, embedder=None):
    """把「引错了编号」的论断重指向真正支持它的那条资料。

    只在两种条件同时成立时改：
    1. 当前所引编号对应的片段不支持该论断（语义相似度不足或度量值对不上）
    2. 同一批资料里有另一条能支持它（check_support 的 alt_id）

    改完重新跑一遍支持性校验，返回 (新答案, 新校验结果, 修正列表)。
    没有可修正项时原样返回。
    """
    support = check_support(answer, hits, threshold=threshold, embedder=embedder)
    claims = support.get("claims") or []
    if not claims:
        return answer, support, []

    new_answer = answer or ""
    repairs = []
    for cl in claims:
        if cl.get("status") == "supported":
            continue
        alt_id, raw = cl.get("alt_id"), cl.get("raw")
        if not alt_id or not raw:
            continue
        new_seg = _replace_citation(raw, alt_id)
        if new_seg == raw or raw not in new_answer:
            continue
        new_answer = new_answer.replace(raw, new_seg, 1)
        repairs.append({
            "from": cl.get("ids"),
            "to": alt_id,
            "text": cl.get("text", "")[:40],
        })

    if not repairs:
        return answer, support, []

    new_support = check_support(new_answer, hits, threshold=threshold, embedder=embedder)
    new_support["repairs"] = repairs
    return new_answer, new_support, repairs

