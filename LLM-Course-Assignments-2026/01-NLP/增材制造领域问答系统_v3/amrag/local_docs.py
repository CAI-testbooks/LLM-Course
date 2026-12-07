"""本地文档解析与切块：把 documents/ 下的 PDF/TXT/MD 转成可入库的知识条目。

目录名可以直接作为工艺标签（如 documents/FDM/xxx.pdf），
目录名不在工艺配置里时，退回按正文关键词推断。
"""

import os
import re

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENTS_DIR,
    GENERAL_LABEL,
    PROCESS_KEYWORDS,
    PROCESS_KEYS,
    PROCESS_PRIORITY,
    STRUCTURAL_KEYS,
)
from .keywords import score_by_key
from .online_sources import infer_process

SUPPORTED_EXTS = {".pdf", ".txt", ".md"}


def _read_pdf(path):
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("缺少 pypdf 依赖，请执行：pip install pypdf") from e

    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(pages)


def _read_plain(path):
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, LookupError):
            continue
    return ""


def read_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return _read_pdf(path)
    if ext in (".txt", ".md"):
        return _read_plain(path)
    return ""


def clean_text(text):
    text = text.replace("\x00", " ")
    # PDF 抽取会把一句话拆成多行：英文断行补空格，中文断行直接拼接。
    text = re.sub(r"(?<=[A-Za-z0-9,;:\)\]%])\n(?=[A-Za-z0-9\(\[])", " ", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff，。、；：])\n(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[ \t\u3000]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _cut_references(text):
    """截掉文末参考文献，减少无检索价值的向量化开销。"""
    for marker in ("\nReferences\n", "\nREFERENCES\n", "\nBibliography\n", "\n参考文献\n"):
        idx = text.rfind(marker)
        if idx > len(text) * 0.55:
            return text[:idx]
    return text


def _looks_like_text(chunk):
    """过滤字体解码失败产生的 gid 编号等无效片段。"""
    if "gid0" in chunk and chunk.count("gid") > 5:
        return False
    alnum = sum(1 for ch in chunk if ch.isalnum())
    return alnum / max(len(chunk), 1) >= 0.3


def split_text(text, size=None, overlap=None):
    """按字符长度切块，尽量在段落/句子边界断开。"""
    size = size or CHUNK_SIZE
    overlap = overlap or CHUNK_OVERLAP
    text = clean_text(text)
    if not text:
        return []

    chunks = []
    start, total = 0, len(text)
    while start < total:
        end = min(start + size, total)
        if end < total:
            window = text[start:end]
            cut = max(
                window.rfind("\n"),
                window.rfind("。"),
                window.rfind("！"),
                window.rfind("？"),
                window.rfind(". "),
                window.rfind("; "),
            )
            if cut > size * 0.5:
                end = start + cut + 1
        chunk = text[start:end].strip()
        if len(chunk) >= 60 and _looks_like_text(chunk):
            chunks.append(chunk)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _process_from_path(rel_path):
    """目录名命中工艺配置时直接采用，保证 documents/FDM 下的内容一定标成 FDM。"""
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    for part in parts[:-1]:
        lowered = part.lower()
        for key in PROCESS_KEYS:
            if lowered == key.lower() or key.lower() in lowered:
                return key
    return None


def _keyword_scores(text, keys):
    """统计文本命中各工艺关键词的个数（英文按词边界，中文按子串）。"""
    return score_by_key(text, {k: PROCESS_KEYWORDS.get(k, []) for k in keys})


def tag_chunk(chunk, doc_process, doc_tags):
    """按片段内容判定工艺，返回 (主标签, 标签列表)。

    文档级打标的问题是：一篇 SLA 综述里既有光固化收缩，也有 SLM 对比段落和
    陶瓷、金属材料介绍，整篇都标成 SLA，于是"SLA 翘曲"检索照样会把讲金属的
    段落捞回来。这里逐片段判定，规则是：

    1. 目录指定的工艺在本段正文里出现 → 信任目录，用它作主标签
       （documents/SLA 下的内容不因个别段落没提"光固化"就被改判）。
    2. 目录工艺没出现，但出现了别的结构性工艺 → 改判为该工艺
       （SLA 综述里的 SLM 对比段落不应被 SLA 检索命中）。
    3. 正文没提任何结构性工艺 → 继承目录工艺；目录也没给就用文档级推断结果。

    主题标签（材料/缺陷/后处理/设计）只作为附加标签，不参与主标签竞争。
    """
    struct_scores = _keyword_scores(chunk, STRUCTURAL_KEYS)
    theme_keys = [k for k in PROCESS_KEYS if k not in STRUCTURAL_KEYS]
    theme_scores = _keyword_scores(chunk, theme_keys)

    if doc_process in struct_scores:
        primary = doc_process
    elif struct_scores:
        primary = sorted(
            struct_scores.items(), key=lambda kv: (-kv[1], -PROCESS_PRIORITY.get(kv[0], 0))
        )[0][0]
    elif doc_process:
        primary = doc_process
    else:
        primary = doc_tags[0] if doc_tags else GENERAL_LABEL

    tags = [primary]
    others = sorted(
        (k for k in struct_scores if k != primary),
        key=lambda k: (-struct_scores[k], -PROCESS_PRIORITY.get(k, 0)),
    )
    tags.extend(others)
    tags.extend(
        k for k, _ in sorted(theme_scores.items(), key=lambda kv: -kv[1])
        if k not in tags
    )
    if not tags:
        tags = [GENERAL_LABEL]
    return primary, tags


def collect_local(root=None, max_chunks_per_file=None):
    """遍历文档目录，返回可直接交给 store.add_documents 的记录列表。"""
    root = root or DOCUMENTS_DIR
    if not os.path.isdir(root):
        print(f"[WARN] 文档目录不存在：{root}")
        return []

    records = []
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            ext = os.path.splitext(name)[1].lower()
            if ext not in SUPPORTED_EXTS:
                continue

            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root)
            try:
                text = read_document(path)
            except Exception as e:
                print(f"[WARN] 解析失败 {rel}：{e}")
                continue

            chunks = split_text(_cut_references(text))
            if not chunks:
                print(f"[WARN] 未提取到文本（可能是扫描件，需要 OCR）：{rel}")
                continue
            if max_chunks_per_file:
                chunks = chunks[:max_chunks_per_file]

            doc_proc = _process_from_path(rel)
            if not doc_proc:
                doc_proc, doc_tags = infer_process(text[:5000])
            else:
                doc_tags = [doc_proc]

            title = os.path.splitext(name)[0]
            primary_counts = {}
            for idx, chunk in enumerate(chunks, 1):
                primary, tags = tag_chunk(chunk, doc_proc, doc_tags)
                primary_counts[primary] = primary_counts.get(primary, 0) + 1
                records.append({
                    "text": f"Title: {title}\nChunk: {idx}/{len(chunks)}\n\n{chunk}",
                    "source": f"local:{rel}#{idx}",
                    "metadata": {
                        "process": primary,
                        "process_primary": primary,
                        "process_all": ",".join(tags) if tags else primary,
                        "source_type": "local_document",
                        "title": title,
                        "path": rel,
                        "chunk": idx,
                        "chunks_total": len(chunks),
                    },
                })
            detail = "、".join(f"{k}:{v}" for k, v in sorted(
                primary_counts.items(), key=lambda kv: -kv[1]))
            print(f"[OK] {rel}: {len(chunks)} 段，主工艺 {detail}")

    return records


if __name__ == "__main__":
    # 独立进程入口：把解析结果导出为 JSON。
    # pypdf 与向量库的 C 扩展在同一进程会触发段错误，所以解析必须单独跑。
    import json
    import sys

    out_path = sys.argv[1] if len(sys.argv) > 1 else "local_docs.json"
    root_dir = sys.argv[2] if len(sys.argv) > 2 else None
    parsed = collect_local(root_dir)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, ensure_ascii=False)
    print(f"已导出 {len(parsed)} 段到 {out_path}")
