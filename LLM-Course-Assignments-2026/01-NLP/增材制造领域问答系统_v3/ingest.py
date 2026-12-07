import argparse
import json
import os
import subprocess
import sys
import tempfile


from amrag.config import PROCESS_KEYS, process_label
from amrag.local_docs import _process_from_path, tag_chunk
from amrag.ollama_client import check_ollama
from amrag.online_sources import collect_online, infer_process
from amrag.store import (
    add_documents,
    get_collection,
    iter_documents,
    reset_collection,
    update_metadata,
)


def _collect_local_via_subprocess(documents_dir=None):
    """在独立子进程里解析 PDF：pypdf 与向量库的 C 扩展同进程会导致段错误。"""
    project_root = os.path.dirname(os.path.abspath(__file__))
    out_file = os.path.join(tempfile.gettempdir(), "amrag_local_docs.json")
    cmd = [sys.executable, "-m", "amrag.local_docs", out_file]
    if documents_dir:
        cmd.append(documents_dir)
    result = subprocess.run(cmd, cwd=project_root)
    if result.returncode != 0:
        print(f"[WARN] 文档解析子进程异常退出（代码 {result.returncode}）")
        return []
    if not os.path.exists(out_file):
        return []
    with open(out_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_processes(values):
    if not values:
        return None
    name_to_key = {process_label(k): k for k in PROCESS_KEYS}
    normalized = []
    for v in values:
        v = v.strip()
        if v in PROCESS_KEYS:
            normalized.append(v)
        elif v in name_to_key:
            normalized.append(name_to_key[v])
        else:
            raise SystemExit(f"未知工艺：{v}。可选：{', '.join(PROCESS_KEYS)}")
    return normalized


def _print_dist(title, counter):
    total = sum(counter.values()) or 1
    items = sorted(counter.items(), key=lambda kv: -kv[1])
    print(title)
    for key, num in items:
        print(f"  {str(key):<10}{num:>7}  ({num / total * 100:5.1f}%)")


def retag():
    """按当前 processes.json 重算全部记录的工艺标签。

    只改 metadata，不动文本与向量，所以不需要调用 embedding，几秒完成。
    调过 processes.json 的 keywords 之后应该跑一次，否则库里的标签还是旧规则的。

    文档级先验的取法与建库时保持一致：先看目录名，目录名不是工艺时就按正文
    关键词推断。注意不能用库里现有的 process 当先验——那是旧规则的产物，
    错了一次就会被一直沿用下去。
    """
    groups = {}
    for doc_id, document, meta in iter_documents():
        # document 前两行是建库时加的 "Title: …\\nChunk: i/n"，打标要用正文
        body = document.split("\n\n", 1)[-1]
        key = meta.get("path") or meta.get("title") or doc_id
        groups.setdefault(key, {"meta": meta, "items": []})["items"].append((doc_id, body, meta))

    if not groups:
        print("向量库为空，无需重算。")
        return

    updates = []
    before, after = {}, {}
    changed = 0

    for group in groups.values():
        head = group["meta"]
        path = head.get("path") or ""
        doc_proc = _process_from_path(path) if path else None
        if not doc_proc:
            sample = "".join(body for _, body, _ in group["items"])[:5000]
            doc_proc = infer_process(sample)[0]

        for doc_id, body, meta in group["items"]:
            primary, tags = tag_chunk(body, doc_proc, [doc_proc])
            old_proc = meta.get("process")
            before[old_proc] = before.get(old_proc, 0) + 1
            after[primary] = after.get(primary, 0) + 1
            if primary != old_proc or ",".join(tags) != meta.get("process_all"):
                changed += 1

            meta["process"] = primary
            meta["process_primary"] = primary
            meta["process_all"] = ",".join(tags)
            updates.append((json.dumps(meta, ensure_ascii=False), doc_id))

    updated = update_metadata(updates)
    print(f"已重算 {updated} 条记录的工艺标签，其中 {changed} 条发生变化。\n")
    _print_dist("重算前：", before)
    print()
    _print_dist("重算后：", after)


def main():
    parser = argparse.ArgumentParser(description="在线采集增材制造领域知识并写入本地 ChromaDB")
    parser.add_argument("--hf", action="store_true", help="流式读取 Hugging Face 数据集")
    parser.add_argument("--openalex", action="store_true", help="从 OpenAlex 获取论文元数据和摘要")
    parser.add_argument("--local", action="store_true", help="导入 documents 目录下的 PDF/TXT/MD")
    parser.add_argument("--documents", default=None, metavar="DIR", help="自定义文档目录")
    parser.add_argument("--all", action="store_true", help="启用全部来源（HF + OpenAlex + 本地文档）")
    parser.add_argument("--hf-limit", type=int, default=300, help="每个 HF 配置最多读取多少条")
    parser.add_argument("--openalex-per-query", type=int, default=30, help="每个检索式获取多少篇论文")
    parser.add_argument(
        "--process",
        action="append",
        metavar="KEY",
        help="只采集指定工艺（OpenAlex 检索式按工艺过滤，可重复使用），例如 --process FDM --process SLA",
    )
    parser.add_argument("--list-processes", action="store_true", help="列出当前配置的工艺标签后退出")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="先清空现有向量库再导入。改过 CHUNK_SIZE 或打标规则后必须用它，否则新旧块会重复共存",
    )
    parser.add_argument(
        "--retag",
        action="store_true",
        help="只按当前 processes.json 重算工艺标签，不重新向量化（调过 keywords 后用，几秒钟）",
    )
    args = parser.parse_args()

    if args.list_processes:
        for key in PROCESS_KEYS:
            print(f"{key:<9}{process_label(key)}")
        return

    if args.retag:
        retag()
        return

    use_hf = args.hf or args.all
    use_openalex = args.openalex or args.all
    use_local = args.local or args.all
    if not (use_hf or use_openalex or use_local):
        use_hf = use_openalex = use_local = True

    only_processes = _normalize_processes(args.process)
    if only_processes:
        print(f"仅采集工艺：{', '.join(only_processes)}")

    check_ollama()

    if args.reset:
        removed = reset_collection()
        print(f"已清空向量库：删除 {removed} 条旧记录。")

    records = []
    if use_local:
        print("开始解析本地文档……")
        local_records = _collect_local_via_subprocess(args.documents)
        if only_processes:
            local_records = [
                r for r in local_records
                if r["metadata"].get("process") in only_processes
            ]
        print(f"本地文档得到 {len(local_records)} 段。")
        records.extend(local_records)

    if use_hf or use_openalex:
        print("开始在线采集；首次调用可能需要下载本地模型。")
        records.extend(collect_online(
            hf_limit=args.hf_limit,
            openalex_per_query=args.openalex_per_query,
            use_hf=use_hf,
            use_openalex=use_openalex,
            only_processes=only_processes,
        ))

    seen, unique = set(), []
    for r in records:
        key = (r["source"], r["text"][:500])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    records = unique
    print(f"采集到 {len(records)} 条候选记录，开始向量化并写入本地数据库……")
    if records:
        count = add_documents(records)
        print(f"完成：写入/更新 {count} 条记录。")
    else:
        print("没有采集到可用记录。请检查网络、数据集 ID、配置名或 OpenAlex 请求。")
    print("当前知识库记录数：", get_collection().count())


if __name__ == "__main__":
    main()
