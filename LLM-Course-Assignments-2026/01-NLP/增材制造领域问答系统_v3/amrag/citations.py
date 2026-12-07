"""引用编号校验。

生成模型会在答案里写 [1]、[2]，但小模型的编号经常对不上：写了 [4] 却只提供
3 条资料，或者干脆一个编号都不给。这里把答案里的编号抽出来，跟实际送入
prompt 的资料条数核对，供界面提示"哪条引用是假的"。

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
