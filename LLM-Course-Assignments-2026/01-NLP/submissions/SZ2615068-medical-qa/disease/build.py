# Adapted from the supplied 知医 project, scripts/build.py. See SOURCES.md.
"""python -m disease.build    Build a local SQLite BGE + FTS5 index atomically."""
import html
import json
import os
from urllib.request import urlopen
import re
import sqlite3
import time
import unicodedata

from .engine import DB, RAW, CURATED, SOURCE, MODEL, VOCAB, Encoder, digest, grams


BGE = "https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781/"
ASSETS = [
    (RAW, SOURCE.replace("github.com", "raw.githubusercontent.com").replace("/blob/", "/"),
     "268f8e824df0ca49e6dcd98c95babf1db04fef0b89b9483854bb637586d1e49d"),
    (MODEL, BGE + "onnx/model_quantized.onnx", "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc"),
    (VOCAB, BGE + "tokenizer.json", "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"),
]


def prepare():
    DB.parent.mkdir(exist_ok=True, parents=True)
    for path, url, sha in ASSETS:
        if path.exists() and digest(path) == sha:
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        print("下载并校验", path.name, flush=True)
        with urlopen(url, timeout=180) as stream, tmp.open("wb") as out:
            while chunk := stream.read(1024*1024):
                out.write(chunk)
        if digest(tmp) != sha:
            raise ValueError(f"{path.name} 校验失败，请核对下载来源")
        tmp.replace(path)


def clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(str(text or "")))
    text = re.sub(r"<[^>]*>|[\x00-\x1f\u200b\ufeff]|\s+", "", text)
    return text.strip(",、;。:：")


def split(text, limit=150):
    """Keep whole sentences. Never concatenate across records or fields."""
    block = ""
    for sentence in re.split(r"(?<=[。！？])", text):
        if not sentence or len(sentence) > limit or re.search(
            r"药|处方|用量|毫克|mg|偏方|治疗方案|疗程|治愈率|[%‰]|http|广告|秘方|咨询热线|推荐|本站|医院专家|"
            r"切除|手术|注射|服用|外敷|口服|输液|抗生素|灌肠|探查术|推拿|针灸|民间|中医验方|每日\d|每次\d", sentence, re.I
        ):
            continue
        if len(block + sentence) > limit:
            if block:
                yield block
            block = ""
        block += sentence
    if block:
        yield block


def items(values):
    result = []
    for v in values or []:
        v = clean(v)
        if (2 <= len(v) < 30 and not re.search(r"…|\.\.|^其他|不详|暂无|宜吃|^无$|衣玉品|要利琴|情绪性感冒|岳军|鼻端出火", v)):
            result.append(v)
    return "、".join(list(dict.fromkeys(result))[:10])


def records():
    seen = set()
    with RAW.open(encoding="utf-8") as raw:
        for line, string in enumerate(raw, 1):
            doc = json.loads(string)
            name = clean(doc["name"])
            if len(name) < 2 or name in seen:
                continue
            seen.add(name)
            shared = (f"kg-{line}", name, "中文医疗知识图谱", f"{SOURCE}#L{line}", line)
            for key, kind in [("desc", "概述"), ("cause", "病因"), ("prevent", "预防")]:
                text = clean(doc.get(key))
                # The encyclopaedia contains noisy long lists. Index only coherent introductory passages.
                for part in split(text):
                    part = re.sub(r"^(\d+[,、.]|[一二三]、)", "", part)
                    if len(part) >= 16 and not re.search(r"尚无|详见|如下|点击|抗生素|激素治疗|静脉注射|偏方|口服|治愈|每日\d|每次\d|[一二三四五六七八九]克", part):
                        yield (*shared, kind, part.rstrip("。") + "。", key)
                        break
            for key, kind in [("symptom", "症状"), ("check", "检查"), ("cure_department", "科室")]:
                value = items(doc.get(key))
                if value:
                    yield (*shared, kind, value + "。", key)

    if CURATED.exists():
        for doc in json.loads(CURATED.read_text(encoding="utf-8")):
            for kind, text in doc["facts"].items():
                yield (doc["id"], doc["name"], doc.get("org", "世界卫生组织"), doc["url"], 0, kind, text, kind)


def build():
    prepare()
    start = time.monotonic()
    rows = list(records())
    if len({row[0] for row in rows}) < 5000:
        raise ValueError("知识图谱不完整")
    tmp = DB.with_suffix(".building")
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.executescript("""
        CREATE TABLE segments(id INTEGER PRIMARY KEY, doc TEXT, name TEXT, org TEXT, url TEXT,
                              line INTEGER, kind TEXT, text TEXT, field TEXT, embedding BLOB);
        CREATE INDEX topics ON segments(name,kind);
        CREATE VIRTUAL TABLE lexical USING fts5(title,body, tokenize='unicode61');
        CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
    """)
    encoder = Encoder(threads=min(os.cpu_count() or 4, 6))
    # Length buckets minimize padding. Keep the original row ids for reproducibility.
    texts = [f"{x[1]} {x[5]} {x[6]}" for x in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    old = sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True) if DB.exists() else None
    model_hash = digest(MODEL) + digest(VOCAB)
    cache = {}
    if old:
        if dict(old.execute("SELECT * FROM metadata")).get("encoder") == model_hash:
            cache = {(a,b,c): v for a,b,c,v in old.execute("SELECT name,kind,text,embedding FROM segments")}
        old.close()
    for offset in range(0, len(order), 48):
        ids = order[offset:offset+48]
        missing = [i for i in ids if (rows[i][1], *rows[i][5:7]) not in cache]
        if missing:
            vectors = encoder.encode([texts[i] for i in missing])
            for i, vec in zip(missing, vectors):
                cache[rows[i][1], *rows[i][5:7]] = vec.astype("<f4").tobytes()
        for i in ids:
            row = rows[i]
            vec = cache[row[1], *row[5:7]]
            db.execute("INSERT INTO segments VALUES(?,?,?,?,?,?,?,?,?,?)", (i+1, *row, vec))
            db.execute("INSERT INTO lexical(rowid,title,body) VALUES(?,?,?)",
                       (i+1, " ".join(grams(row[1]) + [row[5]]), " ".join(grams(row[6]))))
        if offset % 2400 == 0:
            print(f"{offset}/{len(rows)}  {time.monotonic()-start:.1f}s", flush=True)
    stats = dict(documents=len({r[0] for r in rows}), topics=len({r[1] for r in rows}),
                 curated=len({r[0] for r in rows if not r[4]}), chunks=len(rows),
                 source_sha256=digest(RAW), extra_sha256=digest(CURATED) if CURATED.exists() else "",
                 encoder=model_hash, dimensions=len(vec)//4)
    db.executemany("INSERT INTO metadata VALUES(?,?)", stats.items())
    db.execute("INSERT INTO lexical(lexical) VALUES('optimize')")
    db.commit()
    db.close()
    tmp.replace(DB)
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    build()
