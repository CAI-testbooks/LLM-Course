import json
import zipfile
from pathlib import Path
from collections import Counter

path = Path("data/raw/OpenQTS/OpenQTS.zip")
member = "output/all_poems.json"

with zipfile.ZipFile(path) as z:
    obj = json.loads(z.read(member).decode("utf-8-sig"))

if isinstance(obj, list):
    records = obj
elif isinstance(obj, dict):
    for key in ("data", "records", "poems", "items"):
        if isinstance(obj.get(key), list):
            records = obj[key]
            break
    else:
        records = list(obj.values())
else:
    raise ValueError("Unknown JSON root type")

print("=" * 65)
print("OPENQTS STRUCTURE DIAGNOSTIC")
print("=" * 65)

print("Root type:", type(obj).__name__)
print("Record count:", len(records))

key_counts = Counter()
author_types = Counter()
title_types = Counter()

for rec in records:
    if isinstance(rec, dict):
        key_counts.update(rec.keys())
        author_types[type(rec.get("author")).__name__] += 1
        title_types[type(rec.get("title")).__name__] += 1

print("\nTop-level record keys:")
for k, v in key_counts.most_common():
    print(k, ":", v)

print("\nAuthor field types:", dict(author_types))
print("Title field types:", dict(title_types))

print("\n========== FIRST THREE RECORDS ==========")

for rec in records[:3]:
    print(json.dumps(
        rec, ensure_ascii=False, indent=2
    )[:2500])

print("\n========== TARGET TITLE MATCHES ==========")

matches = []

for i, rec in enumerate(records):
    if not isinstance(rec, dict):
        continue

    title = str(rec.get("title") or "")

    if "江行" in title or "無題" in title or "无题" in title:
        matches.append((i, rec))

print("Title candidates:", len(matches))

for i, rec in matches[:60]:
    print("-" * 50)
    print("INDEX:", i)
    print("UID:", rec.get("uid"))
    print("AUTHOR:", repr(rec.get("author")))
    print("TITLE:", repr(rec.get("title")))
    print("POEM:", str(rec.get("poem") or "")[:250])

print("\n========== AUTHOR MATCHES ==========")

author_matches = []

for i, rec in enumerate(records):
    if not isinstance(rec, dict):
        continue

    author = str(rec.get("author") or "")

    if "錢起" in author or "钱起" in author:
        author_matches.append((i, rec))

print("Qian Qi records:", len(author_matches))

for i, rec in author_matches[:20]:
    print(
        i,
        "|", repr(rec.get("author")),
        "|", repr(rec.get("title")),
        "|", rec.get("uid")
    )

print("\nOriginal data: READ ONLY")
print("=" * 65)
