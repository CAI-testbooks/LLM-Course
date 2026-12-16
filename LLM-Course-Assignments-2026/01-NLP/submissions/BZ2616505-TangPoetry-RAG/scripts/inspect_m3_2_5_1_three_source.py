import json
import csv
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

def meta_norm(value):
    return unicodedata.normalize(
        "NFKC", str(value or "")
    ).strip()

def records_from_json(obj):
    if isinstance(obj, list):
        return list(enumerate(obj))

    if isinstance(obj, dict):
        if "author" in obj and "title" in obj:
            return [(0, obj)]

        for key in ("data", "records", "poems", "items"):
            if isinstance(obj.get(key), list):
                return list(enumerate(obj[key]))

    raise ValueError("Unsupported JSON root structure.")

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
    if not path.exists():
        raise FileNotFoundError(path)

    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    records = records_from_json(obj)

    candidates = [
        (idx, rec)
        for idx, rec in records
        if isinstance(rec, dict)
        and meta_norm(rec.get("author")) == meta_norm(expected_author)
        and meta_norm(rec.get("title")) == meta_norm(TITLE)
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"{path.name}: expected one collection record, "
            f"found {len(candidates)}"
        )

    source_index, rec = candidates[0]
    paragraphs = rec.get("paragraphs")

    if not isinstance(paragraphs, list):
        raise ValueError(f"{path.name}: paragraphs is not a list.")

    if len(paragraphs) != EXPECTED:
        raise ValueError(
            f"{path.name}: expected {EXPECTED} poems, "
            f"found {len(paragraphs)}"
        )

    entries = [
        make_entry(i, text, source_index)
        for i, text in enumerate(paragraphs, 1)
    ]

    return {
        "source": path.name,
        "author": rec.get("author"),
        "title": rec.get("title"),
        "record_index": source_index,
        "count": len(entries),
        "entries": entries
    }

def load_openqts(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with zipfile.ZipFile(path) as z:
        member = "output/all_poems.json"

        if member not in z.namelist():
            raise FileNotFoundError(member)

        obj = json.loads(z.read(member).decode("utf-8-sig"))

    records = records_from_json(obj)

    candidates = [
        (idx, rec)
        for idx, rec in records
        if isinstance(rec, dict)
        and meta_norm(rec.get("author")) == meta_norm("錢起")
        and meta_norm(rec.get("title")) == meta_norm(TITLE)
    ]

    if len(candidates) != EXPECTED:
        raise RuntimeError(
            f"OpenQTS expected {EXPECTED} records, "
            f"found {len(candidates)}"
        )

    entries = [
        make_entry(
            i, rec.get("poem"),
            source_index,
            rec.get("uid")
        )
        for i, (source_index, rec) in enumerate(candidates, 1)
    ]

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
            value = x[field]
            if value:
                result[value].append(x)
        return result

    a_nfc = build_map(A["entries"], "nfc_sha256")
    b_nfc = build_map(B["entries"], "nfc_sha256")
    a_nfkc = build_map(A["entries"], "nfkc_sha256")
    b_nfkc = build_map(B["entries"], "nfkc_sha256")

    def get_pairs(ma, mb):
        pairs = set()
        for h in set(ma) & set(mb):
            for x in ma[h]:
                for y in mb[h]:
                    pairs.add((x["poem_no"], y["poem_no"]))
        return pairs

    strict_pairs = get_pairs(a_nfc, b_nfc)
    compatible_pairs = get_pairs(a_nfkc, b_nfkc)
    compatible_only = compatible_pairs - strict_pairs

    matched_a = {x for x, y in compatible_pairs}
    matched_b = {y for x, y in compatible_pairs}

    unmatched_a = [
        x for x in A["entries"]
        if x["poem_no"] not in matched_a
    ]
    unmatched_b = [
        x for x in B["entries"]
        if x["poem_no"] not in matched_b
    ]

    strict_rows = []
    for x, y in sorted(strict_pairs):
        left = A["entries"][x-1]
        right = B["entries"][y-1]
        strict_rows.append({
            "source_a": A["source"],
            "poem_no_a": x,
            "source_b": B["source"],
            "poem_no_b": y,
            "text": left["text"],
            "same_sequence": x == y
        })

    compatible_rows = []
    for x, y in sorted(compatible_only):
        compatible_rows.append({
            "poem_no_a": x,
            "poem_no_b": y,
            "text_a": A["entries"][x-1]["text"],
            "text_b": B["entries"][y-1]["text"]
        })

    positional = []
    for i in range(1, EXPECTED + 1):
        x = A["entries"][i-1]
        y = B["entries"][i-1]

        positional.append({
            "poem_no": i,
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

    summary = {
        "source_a": A["source"],
        "source_b": B["source"],
        "nfc_exact_pairs": len(strict_pairs),
        "nfkc_exact_pairs": len(compatible_pairs),
        "compatibility_only_pairs": len(compatible_only),
        "same_position_nfc": sum(
            x["nfc_equal"] for x in positional
        ),
        "same_position_nfkc": sum(
            x["nfkc_equal"] for x in positional
        ),
        "unmatched_a": len(unmatched_a),
        "unmatched_b": len(unmatched_b),
        "near_match_candidates": len(near)
    }

    return {
        "summary": summary,
        "strict_matches": strict_rows,
        "compatibility_only": compatible_rows,
        "positional": positional,
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "near_matches": near
    }

print("=" * 65)
print("M3.2.5.1 THREE-SOURCE COLLECTION COMPARISON")
print("=" * 65)

collections = {
    "239": load_collection(P239, "錢起"),
    "712": load_collection(P712, "錢珝"),
    "OpenQTS": load_openqts(OPENQTS)
}

for name, c in collections.items():
    print(
        name, "|", c["author"],
        "|", c["count"], "poems",
        "| source index:", c.get("record_index", "N/A")
    )

pairs = [
    ("239_vs_712", "239", "712"),
    ("239_vs_OpenQTS", "239", "OpenQTS"),
    ("712_vs_OpenQTS", "712", "OpenQTS")
]

results = {}

for name, a, b in pairs:
    results[name] = compare(collections[a], collections[b])

now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

report = {
    "report_type": "M3.2.5.1 Three-Source Collection Comparison",
    "generated_at": now.isoformat(),
    "collection_counts": {
        k: {
            "author": v["author"],
            "count": v["count"],
            "source": v["source"],
            "record_index": v.get("record_index")
        }
        for k, v in collections.items()
    },
    "comparisons": results,
    "automatic_author_decisions": False,
    "source_files_modified": False
}

json_path = OUT / f"m3_2_5_1_three_source_{stamp}.json"
json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

for name, result in results.items():
    write_csv(
        OUT / f"m3_2_5_1_{name}_matches_{stamp}.csv",
        result["strict_matches"]
    )
    write_csv(
        OUT / f"m3_2_5_1_{name}_near_{stamp}.csv",
        result["near_matches"]
    )
    write_csv(
        OUT / f"m3_2_5_1_{name}_positions_{stamp}.csv",
        result["positional"]
    )

    print("\n", name)
    print(json.dumps(
        result["summary"], ensure_ascii=False, indent=2
    ))

print("\nJSON:", json_path)
print("Original source files: NOT MODIFIED")
print("Automatic author decisions: NONE")
print("=" * 65)
