"""Extract WHO Chinese fact sheets locally. Commit only metadata and paragraph fingerprints."""
import hashlib
import json
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote

from lxml import html

from corpus import CACHE, RESULTS, ROOT, facts, write_json
from download_library import FOLDER, fetch

REFERENCE_DB = CACHE / "references.sqlite"
MANIFEST = ROOT / "sources" / "who.json"


def compact(text):
    return " ".join(text.replace("\u200b", "").replace("\u200e", "").split()).strip()


def extract(content):
    tree = html.fromstring(content.decode("utf8"))
    body = tree.xpath('//article[contains(@class,"sf-detail-body-wrapper")]')[0]
    date = tree.xpath('//span[@class="timestamp"]/text()')
    title = compact(tree.xpath("//h1")[0].text_content())
    if not re.search("[一-鿿]", title):
        raise ValueError("Expected a Chinese source")
    # Short bullet items lose their meaning if indexed without the sentence introducing them.
    for listing in body.xpath(".//ul|.//ol"):
        intro = listing.getprevious()
        if intro is None or intro.tag != "p" or not compact(intro.text_content()).endswith(("：", ":")):
            continue
        if listing.xpath(".//ul|.//ol"):
            continue
        lines = [compact(item.text_content()) for item in listing.xpath("./li")]
        together = " ".join([compact(intro.text_content()), *lines])
        if lines and len(together) <= 240:
            intro.clear()
            intro.text = together
            listing.drop_tree()
    # Section headings may be paragraphs with only a <strong> tag. Avoid double-counting nested lists.
    section = "概述"
    seen = set()
    paragraphs = []
    for node in body.iter("h2", "h3", "h4", "p", "li", "strong", "div"):
        if node.tag in ("li", "div") and node.xpath(".//p|.//li|.//h2|.//h3|.//h4|.//div"):
            continue
        text = compact(node.text_content())
        if not text:
            continue
        if node.tag in ("h2", "h3", "h4") or (
                len(text) <= 40 and not re.search("[。；，]", text)
                and (node.tag == "strong" or node.xpath("./strong") and
                     text == compact(node.xpath("./strong")[0].text_content()))):
            section = text
            if re.match("参考文献|参考资料|参考书目|脚注|致谢|参考链接", section):
                break
            continue
        if node.tag == "strong" or len(text) < 15 or len(re.findall("[一-鿿]", text)) < 8:
            continue
        if re.search(r"https?://|www\.|@|^更多信息|^相关阅读|^相关文章|^相关新闻", text):
            continue
        # Keep sentences together. Do not truncate a dose or other numeric statement mid-sentence.
        part = ""
        for sentence in re.split(r"(?<=[。！？])", text):
            if part and len(part) + len(sentence) > 240:
                if len(part) >= 15 and part not in seen:
                    paragraphs.append((section, part))
                    seen.add(part)
                part = ""
            part += sentence
        if 15 <= len(part) <= 550 and part not in seen:
            paragraphs.append((section, part))
            seen.add(part)
    if not paragraphs:
        raise ValueError(f"No text extracted from {title}")
    digest = hashlib.sha256(json.dumps(paragraphs, ensure_ascii=False).encode()).hexdigest()
    return title, compact(date[0]) if date else "", paragraphs, digest


def read_source(item):
    url = item["url"]
    if not url.startswith("https://www.who.int/zh/news-room/fact-sheets/detail/"):
        raise ValueError("Unexpected document host")
    tag = hashlib.sha256(url.encode()).hexdigest()[:14]
    path = FOLDER / (tag + ".html")
    if not path.exists():
        time.sleep(.6)
        pending = path.with_suffix(".part")
        fetch(url, pending)
        pending.replace(path)
    title, date, paragraphs, digest = extract(path.read_bytes())
    return dict(id="WHO-" + tag, title=title, date=date, url=url, sha256=digest, chunks=len(paragraphs)), paragraphs


def source_directory(entries, stats):
    """Publish titles and links for review. Source text stays in the local cache."""
    lines = [
        "# 医疗领域 RAG 问答系统 · 资料目录", "",
        f"共 {stats['unique_sources']} 份不同资料。国家卫生健康委文件按页引用，"
        f"另有 {stats['who_articles']} 篇世界卫生组织中文实况报道，"
        f"在本机切分出 {stats['paragraphs']:,} 个可检索段落。"
        f"精选要点中用到的 {stats['shared_sources']} 篇世卫组织资料已在下表列出，只计一次。", "",
        "## 国家卫生健康委", "",
    ]
    pdfs = {row["document"]:row["url"].split("#")[0] for row in facts()
            if row["url"].startswith("https://www.nhc.gov.cn/")}
    lines.extend(f"- [{title}]({url})" for title,url in pdfs.items())
    lines += ["", "## 世界卫生组织", "",
              "标题链接到发布机构的中文原文。日期取自网页，段落数按本地清洗后保留的内容统计。"
              "对应的标题、地址、时间及正文指纹见 [清单](./who.json)。", "",
              "| 编号 | 资料标题 | 页面日期 | 段落 |", "|---:|---|---|---:|"]
    for i, row in enumerate(entries, 1):
        url = row["url"].replace("(", "%28").replace(")", "%29")
        lines.append(f"| {i} | [{row['title']}]({url}) | {row['date']} | {row['chunks']} |")
    lines += ["", "材料版权归原发布方。此处列出索引用元数据和原文链接，"
              "使用时请查阅各来源的许可条件及[世卫组织版权说明](https://www.who.int/zh/about/policies/publishing/copyright)。"]
    (MANIFEST.parent/"README.md").write_text("\n".join(lines)+"\n", encoding="utf8")


def build(manifest=MANIFEST, initial=False):
    FOLDER.mkdir(parents=True, exist_ok=True)
    sources = json.loads(Path(manifest).read_text("utf8"))
    entries, changes, seen = [], [], set()
    pending = CACHE / f"references-{os.getpid()}.tmp"
    with ThreadPoolExecutor(3) as pool, closing(sqlite3.connect(pending)) as db:
        db.executescript("""
          CREATE TABLE source(id TEXT PRIMARY KEY, title TEXT, date TEXT, url TEXT, digest TEXT);
          CREATE TABLE paragraph(id TEXT PRIMARY KEY, article TEXT, section TEXT, body TEXT);
          CREATE INDEX by_source ON paragraph(article);
        """)
        for expected, (metadata, pieces) in zip(sources, pool.map(read_source, sources)):
            key = metadata["id"]
            if metadata["sha256"] in seen:
                continue
            seen.add(metadata["sha256"])
            if not initial and metadata["sha256"] != expected["sha256"]:
                changes.append(key)
            db.execute("INSERT INTO source VALUES (?,?,?,?,?)",
                       (key, metadata["title"], metadata["date"], metadata["url"], metadata["sha256"]))
            db.executemany("INSERT INTO paragraph VALUES (?,?,?,?)",
                           ((f"{key}-{n:03}", key, s, text) for n,(s,text) in enumerate(pieces,1)))
            entries.append(metadata)
        db.commit()
        paragraphs, chars = db.execute("SELECT count(*),sum(length(body)) FROM paragraph").fetchone()
        assert paragraphs == sum(row["chunks"] for row in entries)
        assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)
    if initial:
        write_json(MANIFEST, entries)
    if changes:
        write_json(CACHE / "changed-references.json", entries)
        raise ValueError(f"{len(changes)} WHO sources have changed. Review .cache/changed-references.json before updating the manifest.")
    pending.replace(REFERENCE_DB)
    index = {unquote(row["url"]) for row in entries}
    curated = {unquote(row["url"].split("#")[0]) for row in facts()}
    stats = dict(who_articles=len(index), paragraphs=paragraphs, characters=chars, curated_sources=len(curated),
                 shared_sources=len(curated & index), unique_sources=len(index | curated),
                 database_bytes=REFERENCE_DB.stat().st_size)
    print(stats, flush=True)
    write_json(RESULTS / "references.json", stats)
    source_directory(entries, stats)


if __name__ == "__main__":
    build()
