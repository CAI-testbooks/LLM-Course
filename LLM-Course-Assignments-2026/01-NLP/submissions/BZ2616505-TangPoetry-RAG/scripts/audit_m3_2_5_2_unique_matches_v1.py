import json
import csv
import hashlib
import unicodedata

from pathlib import Path
from collections import defaultdict
from difflib import SequenceMatcher
from datetime import datetime

ROOT = Path.cwd()
REPORT_DIR = ROOT / "data/processed/v1_1/reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

reports = sorted(
    REPORT_DIR.glob("m3_2_5_1_three_source_v2_*.json"),
    key=lambda p: p.stat().st_mtime
)

if not reports:
    raise FileNotFoundError("V2 report not found.")

report_path = reports[-1]
report = json.loads(report_path.read_text(encoding="utf-8"))

comparisons = report["comparisons"]

def get_texts(comparison, side):
    rows = comparisons[comparison]["positional"]
    return [str(x[f"text_{side}"] or "") for x in rows]

# Recover all three original sequences from the positional comparisons.
s239 = get_texts("239_vs_OpenQTS", "a")
openqts_1 = get_texts("239_vs_OpenQTS", "b")

s712 = get_texts("712_vs_OpenQTS", "a")
openqts_2 = get_texts("712_vs_OpenQTS", "b")

s239_check = get_texts("239_vs_712", "a")
s712_check = get_texts("239_vs_712", "b")

def norm(text):
    return "".join(
        c for c in unicodedata.normalize("NFC", text)
        if not c.isspace()
    )

def verify(a, b, name):
    if len(a) != 100 or len(b) != 100:
        raise RuntimeError(f"{name}: record count error.")

    if any(norm(x) != norm(y) for x, y in zip(a, b)):
        raise RuntimeError(f"{name}: source sequence inconsistency.")

verify(s239, s239_check, "239")
verify(s712, s712_check, "712")
verify(openqts_1, openqts_2, "OpenQTS")

sources = {
    "239": s239,
    "712": s712,
    "OpenQTS": openqts_1
}

def fingerprint(text):
    value = norm(text)
    if not value:
        return ""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def make_index(texts):
    result = defaultdict(list)
    for i, text in enumerate(texts, 1):
        key = fingerprint(text)
        if key:
            result[key].append(i)
    return result

def write_csv(path, rows, fields):
    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

print("=" * 65)
print("M3.2.5.2 UNIQUE MATCH AND DUPLICATE AUDIT")
print("=" * 65)
print("Input:", report_path.name)

# 1. Internal duplicate audit
internal_duplicates = []

indexes = {
    name: make_index(texts)
    for name, texts in sources.items()
}

for name, idx in indexes.items():
    for key, positions in idx.items():
        if len(positions) > 1:
            internal_duplicates.append({
                "source": name,
                "poem_numbers": positions,
                "duplicate_count": len(positions),
                "text": sources[name][positions[0]-1],
                "fingerprint": key
            })

# 2. Pairwise one-to-one audit
pairs = [
    ("239_vs_712", "239", "712"),
    ("239_vs_OpenQTS", "239", "OpenQTS"),
    ("712_vs_OpenQTS", "712", "OpenQTS")
]

all_summaries = []
all_exact = []
all_ambiguous = []
all_unmatched = []
all_near = []

for pair_name, a_name, b_name in pairs:

    A = sources[a_name]
    B = sources[b_name]

    ia = indexes[a_name]
    ib = indexes[b_name]

    common = set(ia) & set(ib)

    exact = []
    ambiguous = []

    for key in common:
        apos = ia[key]
        bpos = ib[key]

        if len(apos) == 1 and len(bpos) == 1:
            x, y = apos[0], bpos[0]

            exact.append({
                "comparison": pair_name,
                "poem_no_a": x,
                "poem_no_b": y,
                "same_position": x == y,
                "text": A[x-1],
                "review_status": "UNREVIEWED"
            })
        else:
            ambiguous.append({
                "comparison": pair_name,
                "poem_numbers_a": apos,
                "poem_numbers_b": bpos,
                "count_a": len(apos),
                "count_b": len(bpos),
                "text": A[apos[0]-1],
                "review_status": "UNREVIEWED"
            })

    unmatched_a = [
        i for i, text in enumerate(A, 1)
        if fingerprint(text) not in ib
    ]

    unmatched_b = [
        i for i, text in enumerate(B, 1)
        if fingerprint(text) not in ia
    ]

    near = []

    for x in unmatched_a:
        candidates = []

        for y in unmatched_b:
            score = SequenceMatcher(
                None,
                norm(A[x-1]),
                norm(B[y-1])
            ).ratio()

            if score >= 0.75:
                candidates.append((score, y))

        for score, y in sorted(
            candidates, reverse=True
        )[:3]:
            near.append({
                "comparison": pair_name,
                "poem_no_a": x,
                "poem_no_b": y,
                "similarity": round(score, 4),
                "text_a": A[x-1],
                "text_b": B[y-1],
                "review_status": "UNREVIEWED"
            })

    summary = {
        "comparison": pair_name,
        "common_fingerprint_groups": len(common),
        "unique_one_to_one_matches": len(exact),
        "same_position_matches": sum(
            x["same_position"] for x in exact
        ),
        "reordered_matches": sum(
            not x["same_position"] for x in exact
        ),
        "ambiguous_duplicate_groups": len(ambiguous),
        "unmatched_a": len(unmatched_a),
        "unmatched_b": len(unmatched_b),
        "near_match_candidates": len(near)
    }

    all_summaries.append(summary)
    all_exact.extend(exact)
    all_ambiguous.extend(ambiguous)
    all_near.extend(near)

    for i in unmatched_a:
        all_unmatched.append({
            "comparison": pair_name,
            "source": a_name,
            "poem_no": i,
            "text": A[i-1],
            "review_status": "UNREVIEWED"
        })

    for i in unmatched_b:
        all_unmatched.append({
            "comparison": pair_name,
            "source": b_name,
            "poem_no": i,
            "text": B[i-1],
            "review_status": "UNREVIEWED"
        })

    print("\n", pair_name)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

# 3. Save report
now = datetime.now().astimezone()
stamp = now.strftime("%Y%m%d_%H%M%S")

result = {
    "report_type": "M3.2.5.2 Unique Match Audit",
    "generated_at": now.isoformat(),
    "input_report": report_path.name,
    "source_counts": {
        k: len(v) for k, v in sources.items()
    },
    "comparison_summaries": all_summaries,
    "internal_duplicates": internal_duplicates,
    "unique_exact_matches": all_exact,
    "ambiguous_groups": all_ambiguous,
    "unmatched_records": all_unmatched,
    "near_match_candidates": all_near,
    "normalization": "NFC plus whitespace removal",
    "simplified_traditional_conversion": False,
    "automatic_author_decisions": False,
    "automatic_work_merging": False,
    "source_files_modified": False
}

json_path = REPORT_DIR / f"m3_2_5_2_unique_audit_{stamp}.json"

json_path.write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

write_csv(
    REPORT_DIR / f"m3_2_5_2_summary_{stamp}.csv",
    all_summaries,
    list(all_summaries[0].keys())
)

write_csv(
    REPORT_DIR / f"m3_2_5_2_internal_duplicates_{stamp}.csv",
    internal_duplicates,
    ["source", "poem_numbers", "duplicate_count", "text", "fingerprint"]
)

write_csv(
    REPORT_DIR / f"m3_2_5_2_unique_matches_{stamp}.csv",
    all_exact,
    ["comparison", "poem_no_a", "poem_no_b",
     "same_position", "text", "review_status"]
)

write_csv(
    REPORT_DIR / f"m3_2_5_2_ambiguous_{stamp}.csv",
    all_ambiguous,
    ["comparison", "poem_numbers_a", "poem_numbers_b",
     "count_a", "count_b", "text", "review_status"]
)

write_csv(
    REPORT_DIR / f"m3_2_5_2_unmatched_{stamp}.csv",
    all_unmatched,
    ["comparison", "source", "poem_no", "text", "review_status"]
)

write_csv(
    REPORT_DIR / f"m3_2_5_2_near_matches_{stamp}.csv",
    all_near,
    ["comparison", "poem_no_a", "poem_no_b",
     "similarity", "text_a", "text_b", "review_status"]
)

print("\n========== FINAL ==========")
print("Internal duplicate groups:", len(internal_duplicates))
print("Unique exact matches:", len(all_exact))
print("Ambiguous groups:", len(all_ambiguous))
print("Near match candidates:", len(all_near))
print("JSON:", json_path)
print("Original source files: NOT MODIFIED")
print("Automatic decisions: NONE")
print("=" * 65)
