import json
import csv
import hashlib
import unicodedata

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path.cwd()
V1 = ROOT / "data/processed/v1"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

SOURCE_REPORT = REPORT_DIR / (
    "m3_2_5_1_three_source_v2_20261214_193121.json"
)

AUDIT_REPORT = REPORT_DIR / (
    "m3_2_5_2_unique_audit_20261214_195809.json"
)

# ==================================================
# 1. SOURCE CONFIGURATION
# ==================================================

SOURCE_CONFIG = {
    "239": {
        "dataset_id": "chinese_poetry_b2",
        "source_file_path":
            "data/raw/chinese-poetry/御定全唐詩/json/239.json",
        "fragment_field": "paragraphs"
    },

    "712": {
        "dataset_id": "chinese_poetry_b2",
        "source_file_path":
            "data/raw/chinese-poetry/御定全唐詩/json/712.json",
        "fragment_field": "paragraphs"
    },

    "OpenQTS": {
        "dataset_id": "openqts",
        "source_file_path":
            "data/raw/OpenQTS/OpenQTS.zip!/output/all_poems.json",
        "fragment_field": "poem"
    }
}

def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def read_jsonl(path):
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def nfc_hash(text):
    normalized = "".join(
        c for c in unicodedata.normalize(
            "NFC", str(text or "")
        )
        if not c.isspace()
    )

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest() if normalized else ""

def source_key_from_label(label):

    label = str(label).replace("\\", "/")

    if label == "239.json":
        return "239"

    if label == "712.json":
        return "712"

    if label == "OpenQTS/all_poems.json":
        return "OpenQTS"

    raise RuntimeError(
        f"Unknown M3.2.5.1 source label: {label}"
    )

def author_string(value):

    if isinstance(value, dict):
        return str(
            value.get("recorded")
            or value.get("canonical")
            or ""
        )

    return str(value or "")

def extract_record_author(rec):

    extracted = rec.get("extracted_fields") or {}

    author = (
        extracted.get("author_value_as_recorded")
        or extracted.get("author_name_as_recorded")
        or (rec.get("source_payload") or {}).get("author")
    )

    return author_string(author)

# ==================================================
# 2. INPUT VALIDATION
# ==================================================

for p in [
    SOURCE_REPORT,
    AUDIT_REPORT,
    V1 / "source_records.jsonl",
    V1 / "source_occurrences.jsonl",
    V1 / "text_versions.jsonl"
]:
    if not p.exists():
        raise FileNotFoundError(p)

source_report = load_json(SOURCE_REPORT)
audit_report = load_json(AUDIT_REPORT)

if audit_report.get("input_report") != SOURCE_REPORT.name:
    raise RuntimeError(
        "M3.2.5.2 input_report does not match M3.2.5.1."
    )

candidates = audit_report.get(
    "near_match_candidates", []
)

if len(candidates) != 145:
    raise RuntimeError(
        f"Expected 145 candidates, got {len(candidates)}."
    )

comparisons = source_report.get("comparisons", {})

print("=" * 70)
print("M3.2.5.3 SOURCE-LINKED REVIEW BUILD V2")
print("=" * 70)

print("Candidates:", len(candidates))

# ==================================================
# 3. RESOLVE ORIGINAL M3.2.5.1 ENTRIES
# ==================================================

requests = {}

for i, candidate in enumerate(candidates, 1):

    comparison = candidate["comparison"]

    if comparison not in comparisons:
        raise RuntimeError(
            f"Comparison missing: {comparison}"
        )

    comp = comparisons[comparison]

    # CORRECT STRUCTURE:
    # source_a / source_b are inside summary.

    summary = comp.get("summary")

    if not isinstance(summary, dict):
        raise RuntimeError(
            f"Missing comparison summary: {comparison}"
        )

    for side in ("a", "b"):

        poem_no = int(
            candidate[f"poem_no_{side}"]
        )

        source_label = summary.get(
            f"source_{side}"
        )

        source_key = source_key_from_label(
            source_label
        )

        unmatched = comp.get(
            f"unmatched_{side}", []
        )

        matched_entries = [
            x for x in unmatched
            if int(x["poem_no"]) == poem_no
        ]

        if len(matched_entries) != 1:
            raise RuntimeError(
                f"Expected one unmatched entry: "
                f"{comparison}, {side}, {poem_no}"
            )

        entry = matched_entries[0]

        candidate_text = candidate[
            f"text_{side}"
        ]

        if entry.get("text") != candidate_text:
            raise RuntimeError(
                f"Candidate text mismatch: "
                f"{comparison}, {side}, {poem_no}"
            )

        if entry.get("source_index") is None:
            raise RuntimeError(
                f"Missing source_index: "
                f"{comparison}, {side}, {poem_no}"
            )

        if not entry.get("nfc_sha256"):
            raise RuntimeError(
                f"Missing NFC hash: "
                f"{comparison}, {side}, {poem_no}"
            )

        uid = str(entry.get("uid") or "")

        if source_key == "OpenQTS" and not uid:
            raise RuntimeError(
                f"OpenQTS UID missing: {poem_no}"
            )

        request_id = (
            source_key,
            poem_no,
            int(entry["source_index"]),
            uid
        )

        if request_id in requests:
            previous = requests[request_id]

            if previous["entry"]["nfc_sha256"] != entry["nfc_sha256"]:
                raise RuntimeError(
                    f"Conflicting source entry: {request_id}"
                )

        else:
            requests[request_id] = {
                "source_key": source_key,
                "source_label": source_label,
                "entry": entry
            }

print("Unique source poem requests:", len(requests))

# ==================================================
# 4. LINK V1.0 SOURCE RECORDS
# ==================================================

wanted_selectors = set()

for request_id, item in requests.items():

    source_key, poem_no, source_index, uid = request_id

    wanted_selectors.add(
        (source_key, source_index, uid)
    )

record_map = {}

for rec in read_jsonl(
    V1 / "source_records.jsonl"
):

    dataset_id = rec.get("source_dataset_id")

    locator = rec.get("source_locator") or {}

    file_path = str(
        locator.get("source_file_path") or ""
    ).replace("\\", "/")

    record_index = locator.get(
        "record_index_zero_based"
    )

    native_id = str(
        locator.get("source_native_id") or ""
    )

    if record_index is None:
        continue

    source_key = None

    for key, config in SOURCE_CONFIG.items():

        if (
            dataset_id == config["dataset_id"]
            and file_path.endswith(
                config["source_file_path"]
            )
        ):
            source_key = key
            break

    if source_key is None:
        continue

    selector = (
        source_key,
        int(record_index),
        native_id
    )

    if selector not in wanted_selectors:
        continue

    if selector in record_map:
        raise RuntimeError(
            f"Duplicate source record selector: {selector}"
        )

    record_map[selector] = rec

missing_records = wanted_selectors - set(record_map)

if missing_records:
    print("Missing source records:", len(missing_records))

    for x in list(missing_records)[:10]:
        print(x)

    raise RuntimeError(
        "V1.0 source record linkage incomplete."
    )

print("V1.0 source records linked:", len(record_map))

# ==================================================
# 5. BUILD OCCURRENCE LOCATORS
# ==================================================

request_specs = {}

for request_id, item in requests.items():

    source_key, poem_no, source_index, uid = request_id

    selector = (
        source_key,
        source_index,
        uid
    )

    rec = record_map[selector]

    source_record_id = rec["source_record_id"]

    field_name = SOURCE_CONFIG[
        source_key
    ]["fragment_field"]

    if source_key in ("239", "712"):
        fragment_index = poem_no - 1
    else:
        fragment_index = None

    spec = (
        source_record_id,
        field_name,
        fragment_index
    )

    request_specs[request_id] = spec

wanted_specs = set(request_specs.values())

occurrence_map = {}

for occ in read_jsonl(
    V1 / "source_occurrences.jsonl"
):

    source_record_id = occ.get(
        "source_record_id"
    )

    if not source_record_id:
        continue

    locator = occ.get(
        "occurrence_locator"
    ) or {}

    spec = (
        source_record_id,
        locator.get("fragment_field_name"),
        locator.get("fragment_index_zero_based")
    )

    if spec not in wanted_specs:
        continue

    if spec in occurrence_map:
        raise RuntimeError(
            f"Duplicate occurrence locator: {spec}"
        )

    occurrence_map[spec] = occ

missing_occurrences = (
    wanted_specs - set(occurrence_map)
)

if missing_occurrences:

    print(
        "Missing source occurrences:",
        len(missing_occurrences)
    )

    for x in list(missing_occurrences)[:10]:
        print(x)

    raise RuntimeError(
        "V1.0 occurrence linkage incomplete."
    )

print(
    "V1.0 source occurrences linked:",
    len(occurrence_map)
)

# ==================================================
# 6. LINK SOURCE-VERBATIM TEXT VERSIONS
# ==================================================

wanted_occurrence_ids = {
    occ["source_occurrence_id"]
    for occ in occurrence_map.values()
}

verbatim_map = {}

for tv in read_jsonl(
    V1 / "text_versions.jsonl"
):

    oid = tv.get("source_occurrence_id")

    if (
        oid in wanted_occurrence_ids
        and tv.get("version_kind") == "source_verbatim"
    ):

        if oid in verbatim_map:
            raise RuntimeError(
                f"Duplicate source-verbatim version: {oid}"
            )

        verbatim_map[oid] = tv

missing_versions = (
    wanted_occurrence_ids - set(verbatim_map)
)

if missing_versions:
    raise RuntimeError(
        f"Missing source-verbatim versions: "
        f"{len(missing_versions)}"
    )

print(
    "Source-verbatim versions linked:",
    len(verbatim_map)
)

# ==================================================
# 7. BUILD SOURCE IDENTITY OBJECTS
# ==================================================

side_details = {}

for request_id, item in requests.items():

    source_key, poem_no, source_index, uid = request_id

    selector = (
        source_key,
        source_index,
        uid
    )

    rec = record_map[selector]

    spec = request_specs[request_id]

    occ = occurrence_map[spec]

    oid = occ["source_occurrence_id"]

    tv = verbatim_map[oid]

    source_text = tv.get("text_content") or ""

    expected_hash = item["entry"]["nfc_sha256"]

    actual_hash = nfc_hash(source_text)

    integrity = (
        "PASS"
        if expected_hash == actual_hash
        else "MISMATCH_REQUIRES_INSPECTION"
    )

    source_locator = rec.get(
        "source_locator"
    ) or {}

    occurrence_locator = occ.get(
        "occurrence_locator"
    ) or {}

    detail = {
        "source_key": source_key,

        "source_dataset_id": rec.get(
            "source_dataset_id"
        ),

        "author_name_as_recorded": (
            occ.get("author_name_as_recorded")
            or extract_record_author(rec)
        ),

        "source_record_author": extract_record_author(
            rec
        ),

        "title_as_recorded": occ.get(
            "title_as_recorded"
        ),

        "source_record_id": rec.get(
            "source_record_id"
        ),

        "source_occurrence_id": oid,

        "source_file_path": source_locator.get(
            "source_file_path"
        ),

        "record_index_zero_based": source_locator.get(
            "record_index_zero_based"
        ),

        "source_index": source_index,

        "poem_no": poem_no,

        "uid": uid or None,

        "source_native_id": source_locator.get(
            "source_native_id"
        ),

        "json_pointer": occurrence_locator.get(
            "json_pointer"
        ),

        "fragment_field_name": occurrence_locator.get(
            "fragment_field_name"
        ),

        "fragment_index_zero_based": occurrence_locator.get(
            "fragment_index_zero_based"
        ),

        "occurrence_kind": occ.get(
            "occurrence_kind"
        ),

        "segmentation_status": occ.get(
            "segmentation_status"
        ),

        "part_index": occ.get("part_index"),

        "total_parts": occ.get("total_parts"),

        "text_version_id": tv.get(
            "text_version_id"
        ),

        "candidate_nfc_sha256": expected_hash,

        "source_verbatim_nfc_sha256": actual_hash,

        "source_text_integrity": integrity,

        "source_verbatim_char_count": len(source_text)
    }

    side_details[request_id] = detail

# ==================================================
# 8. BUILD 145 REVIEW CANDIDATES
# ==================================================

review_rows = []

for i, candidate in enumerate(candidates, 1):

    comparison = candidate["comparison"]

    comp = comparisons[comparison]

    summary = comp["summary"]

    side_objects = {}

    for side in ("a", "b"):

        poem_no = int(
            candidate[f"poem_no_{side}"]
        )

        source_key = source_key_from_label(
            summary[f"source_{side}"]
        )

        unmatched = comp[f"unmatched_{side}"]

        entry = next(
            x for x in unmatched
            if int(x["poem_no"]) == poem_no
        )

        uid = str(entry.get("uid") or "")

        request_id = (
            source_key,
            poem_no,
            int(entry["source_index"]),
            uid
        )

        side_objects[side] = side_details[
            request_id
        ]

    author_a = side_objects["a"][
        "author_name_as_recorded"
    ]

    author_b = side_objects["b"][
        "author_name_as_recorded"
    ]

    author_comparison = (
        "SAME_RECORDED_AUTHOR"
        if author_a == author_b
        else "DIFFERENT_RECORDED_AUTHOR"
    )

    review_rows.append({
        "review_id": f"NMC-{i:04d}",

        "comparison": comparison,

        "similarity": candidate["similarity"],

        "author_comparison": author_comparison,

        "source_a": side_objects["a"],

        "source_b": side_objects["b"],

        "text_a": candidate["text_a"],

        "text_b": candidate["text_b"],

        "review_status": "UNREVIEWED",

        "review_decision": None,

        "preferred_source": None,

        "evidence_note": None
    })

# ==================================================
# 9. INTEGRITY STATISTICS
# ==================================================

all_sides = [
    side
    for row in review_rows
    for side in (
        row["source_a"],
        row["source_b"]
    )
]

pass_count = sum(
    x["source_text_integrity"] == "PASS"
    for x in all_sides
)

mismatch_count = (
    len(all_sides) - pass_count
)

author_diff_count = sum(
    x["author_comparison"] == "DIFFERENT_RECORDED_AUTHOR"
    for x in review_rows
)

unique_occurrences = {
    x["source_occurrence_id"]
    for x in all_sides
}

# ==================================================
# 10. EXPORT JSON
# ==================================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

now = datetime.now(timezone.utc).astimezone()

stamp = now.strftime(
    "%Y%m%d_%H%M%S_%f"
)

json_path = REPORT_DIR / (
    f"m3_2_5_3_source_linked_review_{stamp}.json"
)

csv_path = REPORT_DIR / (
    f"m3_2_5_3_source_linked_review_{stamp}.csv"
)

report = {
    "report_type":
        "M3.2.5.3 Source-Linked Review Audit",

    "generated_at": now.isoformat(),

    "input_reports": [
        SOURCE_REPORT.name,
        AUDIT_REPORT.name
    ],

    "counts": {
        "near_match_candidates": len(review_rows),

        "source_sides": len(all_sides),

        "unique_source_requests": len(requests),

        "unique_source_occurrences": len(
            unique_occurrences
        ),

        "unique_source_records": len(record_map),

        "source_verbatim_versions": len(verbatim_map),

        "source_text_integrity_pass": pass_count,

        "source_text_integrity_mismatch": mismatch_count,

        "different_recorded_author_candidates":
            author_diff_count
    },

    "automatic_author_decisions": False,

    "automatic_work_merging": False,

    "review_decisions_made": False,

    "v1_source_files_modified": False,

    "candidates": review_rows
}

json_path.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

# ==================================================
# 11. EXPORT CSV
# ==================================================

side_fields = [
    "source_key",
    "source_dataset_id",
    "author_name_as_recorded",
    "source_record_author",
    "title_as_recorded",
    "source_record_id",
    "source_occurrence_id",
    "source_file_path",
    "record_index_zero_based",
    "source_index",
    "poem_no",
    "uid",
    "source_native_id",
    "json_pointer",
    "fragment_field_name",
    "fragment_index_zero_based",
    "occurrence_kind",
    "segmentation_status",
    "part_index",
    "total_parts",
    "text_version_id",
    "candidate_nfc_sha256",
    "source_verbatim_nfc_sha256",
    "source_text_integrity"
]

flat_rows = []

for row in review_rows:

    flat = {
        "review_id": row["review_id"],

        "comparison": row["comparison"],

        "similarity": row["similarity"],

        "author_comparison": row[
            "author_comparison"
        ]
    }

    for side in ("a", "b"):

        detail = row[f"source_{side}"]

        for field in side_fields:

            flat[f"source_{side}_{field}"] = (
                detail.get(field)
            )

    flat.update({
        "text_a": row["text_a"],

        "text_b": row["text_b"],

        "review_status": row["review_status"],

        "review_decision": "",

        "preferred_source": "",

        "evidence_note": ""
    })

    flat_rows.append(flat)

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(flat_rows[0].keys())
    )

    writer.writeheader()

    writer.writerows(flat_rows)

# ==================================================
# 12. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("M3.2.5.3 SOURCE-LINKED REVIEW BUILD V2 COMPLETED")
print("=" * 70)

print("Near-match candidates:", len(review_rows))

print("Unique source requests:", len(requests))

print("Unique source records:", len(record_map))

print("Unique source occurrences:", len(unique_occurrences))

print("Source-verbatim versions:", len(verbatim_map))

print("Source sides:", len(all_sides))

print("Text integrity PASS:", pass_count)

print("Text integrity MISMATCH:", mismatch_count)

print("Different recorded authors:", author_diff_count)

print("\nJSON:", json_path)

print("CSV:", csv_path)

print("\nV1.0 source files: READ ONLY")

print("Automatic author decisions: NONE")

print("Automatic work merging: NONE")

print("Review status: UNREVIEWED")

print("=" * 70)
