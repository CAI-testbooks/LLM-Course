import argparse
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from .knowledge_graph import RELATIONS, build_graph, neighborhood, open_graph
from .qa import ModelError, ask
from .retrieval import RANKERS, search
from .store import OFFICIAL_PORTAL, build, graph, open_database, stats

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATABASE = ROOT / "data" / "legal.sqlite3"
DEFAULT_GRAPH = ROOT / "data" / "knowledge.sqlite3"
DEFAULT_DATASET = ROOT / "data" / "chinese-law-dataset"
DEFAULT_MODEL = "qwen2.5:3b"
DEFAULT_OLLAMA = "http://127.0.0.1:11434"


def bounded_limit(value):
    number = int(value)
    if not 1 <= number <= 20:
        raise argparse.ArgumentTypeError("范围为 1–20")
    return number


def positive_seconds(value):
    seconds = int(value)
    if seconds < 1:
        raise argparse.ArgumentTypeError("超时秒数须大于 0")
    return seconds


def parser():
    cli = argparse.ArgumentParser(prog="python -m legal_rag", description="中国大陆法条检索、图谱与问答")
    cli.add_argument("--db", type=Path, default=DEFAULT_DATABASE, help="SQLite 文件路径")
    commands = cli.add_subparsers(dest="command", required=True)
    index = commands.add_parser("build", help="导入现行法条，构建全文索引与引用图谱")
    index.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="包含 laws 子目录的数据集根目录")
    commands.add_parser("stats", help="统计独立法条与引用关系")
    query = commands.add_parser("search", help="检索法条")
    query.add_argument("--graph", action="store_true", help="补充被明确引用的法条")
    article_graph = commands.add_parser("graph", help="输出指定法条的归属与引用邻居")
    article_graph.add_argument("article_id")
    kg_build = commands.add_parser("kg-build", help="从已有索引构建独立的法律知识图谱")
    kg_show = commands.add_parser("kg-show", help="查询图谱节点的入边、出边和证据")
    for command in (kg_build, kg_show):
        command.add_argument("--graph-db", type=Path, default=DEFAULT_GRAPH, help="知识图谱 SQLite 路径")
    kg_show.add_argument("node", help="带类型的节点 ID，例如 concept:押金")
    kg_show.add_argument("--relation", choices=RELATIONS)
    kg_show.add_argument("--limit", type=bounded_limit, default=10)
    kg_show.add_argument("--offset", type=int, default=0, help="跳过前几条关系")
    qa = commands.add_parser("ask", help="使用本地 Ollama 生成带法条引用的回答")
    qa.add_argument("--no-graph", action="store_true", help="仅使用直接检索结果")
    qa.add_argument("--model", default=os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL)
    qa.add_argument("--ollama-url", default=os.getenv("OLLAMA_HOST") or DEFAULT_OLLAMA)
    qa.add_argument("--timeout", type=positive_seconds, default=120, help="Ollama 请求超时秒数")
    for command in (query, qa):
        command.add_argument("question")
        command.add_argument("--limit", type=bounded_limit, default=6)
        command.add_argument("--ranker", choices=RANKERS, default="bm25",
                             help="全文检索排序算法，默认为 bm25")
        command.add_argument("--json", action="store_true", help="输出 JSON")
    return cli


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def print_source(source, number, excerpt):
    labels = {"exact": "精确条号", "keyword": "关键词", "citation": "图谱引用"}
    date = f"｜施行 {source['effective']}" if source["effective"] else ""
    print(f"[{number}] {source['title']} {source['display_number']}｜{labels[source['match']]}{date}")
    if excerpt:
        print(excerpt)
    print(f"    {source['id']}  {source['source_url']}")


def print_answer(result):
    if result["insufficient"]:
        print("已检索的法条不足以支持回答。可以补充争议类型、时间或具体事实后重试。")
    for section in result["sections"]:
        numbers = "".join(f"[{number}]" for number in dict.fromkeys(section["citations"]))
        print(f"{section['text'].strip()} {numbers}\n")
    for source in result["sources"]:
        print_source(source, source["number"], source["excerpt"])
    if result["sources"]:
        print(f"官方核验入口  {OFFICIAL_PORTAL}")


def main():
    args = parser().parse_args()
    try:
        if args.command == "kg-build":
            print_json(build_graph(args.db, args.graph_db))
            return 0
        if args.command == "kg-show":
            with closing(open_graph(args.graph_db)) as db:
                print_json(neighborhood(db, args.node, args.relation, args.limit, args.offset))
            return 0
        if args.command == "build":
            build(args.dataset, args.db)
        with closing(open_database(args.db)) as db:
            if args.command in {"build", "stats"}:
                print_json(stats(db))
            elif args.command == "graph":
                print_json(graph(db, args.article_id))
            elif args.command == "search":
                hits = search(db, args.question, args.limit, args.graph, ranker=args.ranker)
                if args.json:
                    print_json(hits)
                elif hits:
                    for number, hit in enumerate(hits, 1):
                        print_source(hit, number, hit["body"])
                    print(f"官方核验入口  {OFFICIAL_PORTAL}")
                else:
                    print("未找到匹配的法条")
            elif args.command == "ask":
                base_url = args.ollama_url if "://" in args.ollama_url else f"http://{args.ollama_url}"
                result = ask(db, args.question, args.model, base_url,
                             args.timeout, args.limit, not args.no_graph, ranker=args.ranker)
                if args.json:
                    print_json({**result, "official_portal": OFFICIAL_PORTAL})
                else:
                    print_answer(result)
    except (OSError, ValueError, KeyError, sqlite3.Error, ModelError) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
