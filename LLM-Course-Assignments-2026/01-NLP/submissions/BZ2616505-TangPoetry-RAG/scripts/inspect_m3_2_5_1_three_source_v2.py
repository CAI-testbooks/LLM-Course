import json
import csv
import re
import hashlib
import zipfile
import unicodedata

from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
from datetime import datetime

ROOT = Path.cwd()

P239 = ROOT / "data/raw/chinese-poetry/御定全唐詩/json/239.json"
P712 = ROOT / "data/raw/chinese-poetry/御定全唐詩/json/712.json"
OPENQTS = ROOT / "data/raw/OpenQTS/OpenQTS.zip"

OUT = ROOT / "data/processed/v1_1/reports"
OUT.mkdir(parents=True, exist_ok=True)

TITLE = "江行無題一百首"
EXPECTED = 100

def norm(s):
    return unicodedata.normalize("NFKC", str(s or "")).strip()

def records_from_json(obj):
    if isinstance(obj, list):
        return list(enumerate(obj))

    if isinstance(obj, dict):
        if "author" in obj and "title" in obj:
            return [(0, obj)]

        for key in ("data", "records", "poems", "items"):
            if isinstance(obj.get(key), list):
                return list(enumerate(obj[key]))

    raise ValueError("Unsupported JSON structure.")

def make_entry(number, text, source_index, uid=None):
    if isinstance(text, list):
        raw = "\n".join(str(x) for x in text if x is not None)
    else:
        raw = str(text or "")

    nfc = "".join(
        c for c in unicodedata.normalize("NFC", raw)
        if not c.isspace()
    )

    nfkc = "".join(
        c for c in unicodedata.normalize("NFKC", raw)
        if not c.isspace()
    )

    return {
        "poem_no": number,
        "source_index": source_index,
        "uid": uid,
        "text": raw,
        "nfc_text": nfc,
        "nfkc_text": nfkc,
        "nfc_sha256": hashlib.sha256(
            nfc.encode("utf-8")
        ).hexdigest() if nfc else "",
        "nfkc_sha256": hashlib.sha256(
            nfkc.encode("utf-8")
        ).hexdigest() if nfkc else ""
    }

def load_collection(path, expected_author):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    records = records_from_json(obj)

    matches = [
        (idx, rec)
        for idx, rec in records
        if isinstance(rec, dict)
        and norm(rec.get("author")) == norm(expected_author)
        and norm(rec.get("title")) == norm(TITLE)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{path.name}: expected one collection, "
            f"found {len(matches)}"
        )

    idx, rec = matches[0]
    paragraphs = rec.get("paragraphs")

    if not isinstance(paragraphs, list):
        raise ValueError("paragraphs must be a list.")

    if len(paragraphs) != EXPECTED:
        raise RuntimeError(
            f"{path.name}: expected 100, found {len(paragraphs)}"
        )

    entries = [
        make_entry(i, text, idx)
        for i, text in enumerate(paragraphs, 1)
    ]

    return {
        "source": path.name,
        "author": expected_author,
        "title": TITLE,
        "count": len(entries),
        "entries": entries
    }

def uid_key(item):
    uid = str(item[1].get("uid") or "")
    numbers = re.findall(r"\d+", uid)
    return tuple(int(x) for x in numbers) or (item[0],)

def load_openqts(path):
    with zipfile.ZipFile(path) as z:
        obj = json.loads(
            z.read("output/all_poems.json").decode("utf-8-sig")
        )

    if not isinstance(obj, list):
        raise ValueError("OpenQTS root must be a list.")

    candidates = []

    for idx, rec in enumerate(obj):
        if not isinstance(rec, dict):
            continue

        author = rec.get("author") or {}

        if isinstance(author, dict):
            author_name = (
                author.get("canonical")
                or author.get("recorded")
                or ""
            )
        else:
            author_name = str(author)

        if (
            norm(author_name) == norm("錢起")
            and norm(rec.get("title")) == norm(TITLE)
        ):
            candidates.append((idx, rec))

    print("\nOpenQTS exact author/title matches:", len(candidates))

    if len(candidates) != EXPECTED:
        print("First 20 matching UIDs:")

        for _, rec in candidates[:20]:
            print(
                rec.get("uid"),
                rec.get("author"),
                rec.get("title")
            )

        raise RuntimeError(
            f"Expected exactly 100 OpenQTS records, "
            f"found {len(candidates)}. Stop for review."
        )

    candidates.sort(key=uid_key)

    uids = [rec.get("uid") for _, rec in candidates]

    if None in uids or len(set(uids)) != EXPECTED:
        raise RuntimeError("Missing or duplicate OpenQTS UID.")

    entries = [
        make_entry(
            i,
            rec.get("poem"),
            idx,
            rec.get("uid")
        )
        for i, (idx, rec) in enumerate(candidates, 1)
    ]

    print("First UID:", uids[0])
    print("Last UID:", uids[-1])

    return {
        "source": "OpenQTS/all_poems.json",
        "author": "錢起",
        "title": TITLE,
        "count": len(entries),
        "entries": entries
    }

def compare(A, B):

    def build_map(entries, field):
        result = defaultdict(list)

        for x in entries:
            if x[field]:
                result[x[field]].append(x)

        return result

    a_nfc = build_map(A["entries"], "nfc_sha256")
    b_nfc = build_map(B["entries"], "nfc_sha256")

    a_nfkc = build_map(A["entries"], "nfkc_sha256")
    b_nfkc = build_map(B["entries"], "nfkc_sha256")

    def pairs(ma, mb):
        result = set()

        for h in set(ma) & set(mb):
            for x in ma[h]:
                for y in mb[h]:
                    result.add((x["poem_no"], y["poem_no"]))

        return result

    strict = pairs(a_nfc, b_nfc)
    nfkc = pairs(a_nfkc, b_nfkc)
    nfkc_only = nfkc - strict

    matched_a = {x for x, y in nfkc}
    matched_b = {y for x, y in nfkc}

    unmatched_a = [
        x for x in A["entries"]
        if x["poem_no"] not in matched_a
    ]

    unmatched_b = [
        x for x in B["entries"]
        if x["poem_no"] not in matched_b
    ]

    positional = []

    for i in range(EXPECTED):
        x = A["entries"][i]
        y = B["entries"][i]

        positional.append({
            "poem_no": i + 1,
            "nfc_equal": x["nfc_text"] == y["nfc_text"],
            "nfkc_equal": x["nfkc_text"] == y["nfkc_text"],
            "similarity": round(
                SequenceMatcher(
                    None, x["nfkc_text"], y["nfkc_text"]
                ).ratio(), 4
            ),
            "text_a": x["text"],
            "text_b": y["text"]
        })

    near = []

    for x in unmatched_a:
        scores = []

        for y in unmatched_b:
            ratio = SequenceMatcher(
                None, x["nfkc_text"], y["nfkc_text"]
            ).ratio()

            if ratio >= 0.75:
                scores.append((ratio, y))

        for ratio, y in sorted(
            scores, key=lambda z: z[0], reverse=True
        )[:3]:
            near.append({
                "poem_no_a": x["poem_no"],
                "poem_no_b": y["poem_no"],
                "similarity": round(ratio, 4),
                "text_a": x["text"],
                "text_b": y["text"]
            })

    strict_rows = []

    for x, y in sorted(strict):
        left = A["entries"][x - 1]
        right = B["entries"][y - 1]

        strict_rows.append({
            "poem_no_a": x,
            "poem_no_b": y,
            "uid_b": right["uid"],
            "text_a": left["text"],
            "text_b": right["text"],
            "same_sequence": x == y
        })

    nfkc_rows = []

    for x, y in sorted(nfkc_only):
        nfkc_rows.append({
            "poem_no_a": x,
            "poem_no_b": y,
            "text_a": A["entries"][x-1]["text"],
            "text_b": B["entries"][y-1]["text"]
        })

    return {
        "summary": {
            "source_a": A["source"],
            "source_b": B["source"],
            "nfc_exact_pairs": len(strict),
            "nfkc_exact_pairs": len(nfkc),
            "nfkc_only_pairs": len(nfkc_only),
            "same_position_nfc": sum(
                x["nfc_equal"] for x in positional
            ),
            "same_position_nfkc": sum(
                x["nfkc_equal"] for x in positional
            ),
            "unmatched_a": len(unmatched_a),
            "unmatched_b": len(unmatched_b),
            "near_match_candidates": len(near)
        },
        "strict_matches": strict_rows,
        "nfkc_only": nfkc_rows,
        "positional": positional,
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "near_matches": near
    }

def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

print("=" * 65)
print("M3.2.5.1 THREE-SOURCE COMPARISON V2")
print("=" * 65)

collections = {
    "239": load_collection(P239, "錢起"),
    "712": load_collection(P712, "錢珝"),
    "OpenQTS": load_openqts(OPENQTS)
}

for name, c in collections.items():
    print(
        name, "|", c["author"],
        "|", c["count"], "poems"
    )

pairs_to_compare = [
    ("239_vs_712", "239", "712"),
    ("239_vs_OpenQTS", "239", "OpenQTS"),
    ("712_vs_OpenQTS", "712", "OpenQTS")
]

results = {}

for name, a, b in pairs_to_compare:
    results[name] = compare(collections[a], collections[b])

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

report = {
    "report_type": "M3.2.5.1 Three-Source Comparison V2",
    "generated_at": now.isoformat(),
    "collection_counts": {
        k: {
            "author": v["author"],
            "count": v["count"],
            "source": v["source"]
        }
        for k, v in collections.items()
    },
    "comparisons": results,
    "simplified_traditional_conversion_applied": False,
    "nfc_nfkc_are_not_simplified_traditional_conversion": True,
    "automatic_author_decisions": False,
    "source_files_modified": False
}

json_path = OUT / f"m3_2_5_1_three_source_v2_{stamp}.json"

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

for name, result in results.items():
    write_csv(
        OUT / f"m3_2_5_1_{name}_matches_v2_{stamp}.csv",
        result["strict_matches"]
    )

    write_csv(
        OUT / f"m3_2_5_1_{name}_nfkc_only_v2_{stamp}.csv",
        result["nfkc_only"]
    )

    write_csv(
        OUT / f"m3_2_5_1_{name}_positions_v2_{stamp}.csv",
        result["positional"]
    )

    write_csv(
        OUT / f"m3_2_5_1_{name}_near_v2_{stamp}.csv",
        result["near_matches"]
    )

    print("\n==========", name, "==========")
    print(json.dumps(
        result["summary"], ensure_ascii=False, indent=2
    ))

print("\nJSON:", json_path)
print("Original source files: NOT MODIFIED")
print("Automatic author decisions: NONE")
print("=" * 65)
