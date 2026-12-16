# -*- coding: utf-8 -*-
"""Build PR03 Gate 2 V1.1 knowledge entities for the Jiangxing Wuti pilot.

Read-only inputs:
  source_datasets.jsonl
  source_records.jsonl
  source_occurrences.jsonl
  text_versions.jsonl
  work_candidates.jsonl

Outputs six V1.1 JSONL files in a new, isolated output directory.
The program does not modify V1.0 inputs, source archives, or V1.1 baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from jsonschema import Draft202012Validator
except ImportError:
    print('ERROR: jsonschema is not installed. Run: python -m pip install "jsonschema>=4.23,<5"', file=sys.stderr)
    raise SystemExit(2)

EXPECTED = {
    "source_datasets": 2,
    "source_records": 202,
    "source_occurrences": 400,
    "text_versions": 800,
    "work_candidates": 205,
}
OUTPUT_FILES = {
    "text_segments": ("text_segments.jsonl", "text_segment_id", "text_segments.schema.json"),
    "segmentation_decisions": ("segmentation_decisions.jsonl", "segmentation_decision_id", "segmentation_decisions.schema.json"),
    "author_names": ("author_names.jsonl", "author_name_id", "author_names.schema.json"),
    "attribution_assertions": ("attribution_assertions.jsonl", "attribution_assertion_id", "attribution_assertions.schema.json"),
    "title_assertions": ("title_assertions.jsonl", "title_assertion_id", "title_assertions.schema.json"),
    "evidence": ("evidence.jsonl", "evidence_id", "evidence.schema.json"),
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(prefix: str, *parts: str) -> str:
    payload = "\x1f".join(str(x) for x in parts).encode("utf-8")
    return f"{prefix}-{sha256_bytes(payload)[:32]}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"JSONL row must be an object: {path}:{line_no}")
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def json_pointer_append(pointer: str, index: int) -> str:
    return pointer.rstrip("/") + "/" + str(index)


def author_script(name: str) -> str:
    traditional_markers = set("錢珝無題詩體學國書門風雲萬與為後裏發長東樂")
    simplified_markers = set("钱珝无题诗体学国书门风云万与为后里发长东乐")
    if any(ch in traditional_markers for ch in name):
        return "HAN_TRADITIONAL"
    if any(ch in simplified_markers for ch in name):
        return "HAN_SIMPLIFIED"
    if any("CJK UNIFIED IDEOGRAPH" in __import__("unicodedata").name(ch, "") for ch in name):
        return "UNKNOWN"
    if re.search(r"[A-Za-z]", name):
        return "LATIN"
    return "UNKNOWN"


def validate_rows(name: str, rows: list[dict[str, Any]], schema_dir: Path) -> list[str]:
    schema_path = schema_dir / OUTPUT_FILES[name][2]
    if not schema_path.is_file():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    errors: list[str] = []
    for row_no, row in enumerate(rows, 1):
        for err in sorted(validator.iter_errors(row), key=lambda e: (list(e.absolute_path), e.message)):
            field = ".".join(str(x) for x in err.absolute_path) or "<root>"
            errors.append(f"{name}.jsonl:{row_no}:{field}: {err.message}")
            if len(errors) >= 200:
                errors.append("Further schema errors omitted after 200.")
                return errors
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Build PR03 Gate 2 V1.1 entities from the isolated Jiangxing Gate 1 regression data.")
    parser.add_argument("--input-dir", required=True, help="Gate 1 jiangxing_v1_regression directory")
    parser.add_argument("--schema-dir", default="schemas/v1.1")
    parser.add_argument("--output-dir", required=True, help="New isolated Gate 2 output directory")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    schema_dir = Path(args.schema_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Refusing to overwrite a non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_names = ["source_datasets.jsonl", "source_records.jsonl", "source_occurrences.jsonl", "text_versions.jsonl", "work_candidates.jsonl"]
    input_paths = {name: input_dir / name for name in input_names}
    input_hashes_before = {name: file_hash(path) for name, path in input_paths.items()}
    data = {Path(name).stem: read_jsonl(path) for name, path in input_paths.items()}
    for key, expected in EXPECTED.items():
        actual = len(data[key])
        if actual != expected:
            raise SystemExit(f"Unexpected {key} count: expected {expected}, got {actual}. Stop without generating partial entities.")

    datasets = {x["source_dataset_id"]: x for x in data["source_datasets"]}
    records = {x["source_record_id"]: x for x in data["source_records"]}
    occurrences = data["source_occurrences"]
    text_versions = {x["text_version_id"]: x for x in data["text_versions"]}
    candidates = {x["candidate_work_id"] for x in data["work_candidates"]}
    if len(records) != EXPECTED["source_records"] or len(text_versions) != EXPECTED["text_versions"] or len(candidates) != EXPECTED["work_candidates"]:
        raise SystemExit("Duplicate primary keys found in Gate 1 input entities.")

    generated_at = utc_now()
    author_occurrences: dict[str, set[str]] = defaultdict(set)
    evidence_by_record: dict[str, dict[str, Any]] = {}
    evidence_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []
    attribution_rows: list[dict[str, Any]] = []
    title_rows: list[dict[str, Any]] = []
    segment_counts_by_dataset: Counter = Counter()
    occurrence_counts_by_dataset: Counter = Counter()
    seen_occurrences: set[str] = set()

    # One provenance evidence item per source record. B2's 100 extracted members
    # intentionally share the evidence for their single parent collection record.
    for record_id, record in records.items():
        raw_hash = record.get("raw_record_sha256")
        if not isinstance(raw_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_hash):
            raise SystemExit(f"Missing/invalid canonical source payload hash: {record_id}")
        locator = (record.get("source_locator") or {}).get("json_pointer")
        if not locator:
            raise SystemExit(f"Missing source record JSON pointer: {record_id}")
        ev_id = stable_id("EVD", record_id, raw_hash)
        ds = datasets.get(record.get("source_dataset_id"), {})
        evidence = {
            "schema_version": "1.1",
            "evidence_id": ev_id,
            "evidence_type": "OTHER",
            "evidence_scope": ["SOURCE_PROVENANCE", "SEGMENTATION", "AUTHOR_ATTRIBUTION", "TITLE"],
            "source_record_id": record_id,
            "locator": {"json_pointer": locator},
            "content_hash": raw_hash,
            "independence_note": "This evidence identifies the imported digital source record; repeated B2 member occurrences from the same collection record share this evidence and are not independent corroborating sources.",
            "reliability_note": "content_hash is the V1.0 importer's canonical JSON payload hash (raw_record_sha256), not an independently verified publisher checksum or a byte-level hash of the upstream repository file.",
            "created_at": generated_at,
        }
        evidence_by_record[record_id] = evidence
        evidence_rows.append(evidence)

    for occ in occurrences:
        occ_id = occ.get("source_occurrence_id")
        if not occ_id or occ_id in seen_occurrences:
            raise SystemExit(f"Missing or duplicate source_occurrence_id: {occ_id!r}")
        seen_occurrences.add(occ_id)
        record_id = occ.get("source_record_id")
        record = records.get(record_id)
        if record is None:
            raise SystemExit(f"Dangling source_record_id on occurrence: {occ_id}")
        dataset_id = record.get("source_dataset_id")
        if dataset_id not in ("chinese_poetry_b1", "chinese_poetry_b2"):
            raise SystemExit(f"Unexpected dataset for this focused Gate 2 build: {dataset_id}")
        occurrence_counts_by_dataset[dataset_id] += 1
        if occ.get("candidate_work_id") not in candidates:
            raise SystemExit(f"Dangling candidate_work_id on occurrence: {occ_id}")

        verbatim = [text_versions[x] for x in occ.get("text_version_ids", []) if x in text_versions and text_versions[x].get("version_kind") == "source_verbatim"]
        if len(verbatim) != 1:
            raise SystemExit(f"Expected exactly one source_verbatim TextVersion for occurrence: {occ_id}")
        tv = verbatim[0]
        if tv.get("source_occurrence_id") != occ_id:
            raise SystemExit(f"TextVersion/source occurrence mismatch: {tv.get('text_version_id')}")
        source_segments = tv.get("text_segments")
        if not isinstance(source_segments, list) or not source_segments or any(not isinstance(x, str) or not x.strip() for x in source_segments):
            raise SystemExit(f"Empty or malformed source-verbatim segments: {tv.get('text_version_id')}")

        occurrence_locator = occ.get("occurrence_locator") or {}
        base_pointer = occurrence_locator.get("json_pointer")
        if not base_pointer:
            raise SystemExit(f"Missing occurrence JSON pointer: {occ_id}")
        source_payload = record.get("source_payload") or {}
        source_paragraphs = source_payload.get("paragraphs")
        if not isinstance(source_paragraphs, list):
            raise SystemExit(f"SourceRecord has no paragraphs array: {record_id}")
        if (occ.get("author_name_as_recorded") or "") != (source_payload.get("author") or ""):
            raise SystemExit(f"Occurrence/source-record author metadata mismatch: {occ_id}")
        if (occ.get("title_as_recorded") or "") != (source_payload.get("title") or ""):
            raise SystemExit(f"Occurrence/source-record title metadata mismatch: {occ_id}")
        if "\n".join(source_segments) != tv.get("text_content"):
            raise SystemExit(f"TextVersion text_content differs from its source_verbatim text_segments: {occ_id}")
        if sha256_bytes(tv.get("text_content", "").encode("utf-8")) != tv.get("text_sha256"):
            raise SystemExit(f"TextVersion text_sha256 mismatch: {occ_id}")
        if dataset_id == "chinese_poetry_b1":
            if occ.get("occurrence_kind") != "whole_record_poem" or occ.get("segmentation_status") != "source_native_unit" or len(source_segments) != 2:
                raise SystemExit(f"B1 source-native paragraph structure differs from Gate 1 baseline: {occ_id}")
            if source_segments != source_paragraphs:
                raise SystemExit(f"B1 source_verbatim segments differ from original SourceRecord paragraphs: {occ_id}")
            expected_pointer = (record.get("source_locator") or {}).get("json_pointer", "") + "/paragraphs"
            if base_pointer != expected_pointer:
                raise SystemExit(f"B1 occurrence JSON pointer does not match SourceRecord paragraphs: {occ_id}")
            segment_kind = "PARAGRAPH"
            segment_status = "SOURCE_NATIVE_UNIT"
            rationale = "The B1 occurrence is a whole-record poem. Preserve each of its two source-native paragraphs as a separate PARAGRAPH segment without splitting, reordering, normalizing, or editing the source text."
            segment_note = "Source-native paragraph preserved verbatim."
        else:
            fragment_index = occurrence_locator.get("fragment_index_zero_based")
            if not isinstance(fragment_index, int) or fragment_index < 0 or fragment_index >= len(source_paragraphs):
                raise SystemExit(f"B2 collection-member fragment index is invalid: {occ_id}")
            if occ.get("occurrence_kind") != "poem_within_collection_record" or occ.get("segmentation_status") != "rule_extracted" or len(source_segments) != 1:
                raise SystemExit(f"B2 collection-member structure differs from Gate 1 baseline: {occ_id}")
            if source_segments != [source_paragraphs[fragment_index]]:
                raise SystemExit(f"B2 extracted member text differs from original SourceRecord paragraph at index {fragment_index}: {occ_id}")
            expected_pointer = (record.get("source_locator") or {}).get("json_pointer", "") + f"/paragraphs/{fragment_index}"
            if base_pointer != expected_pointer:
                raise SystemExit(f"B2 occurrence JSON pointer does not match its parent SourceRecord paragraph: {occ_id}")
            segment_kind = "COLLECTION_ITEM"
            segment_status = "RULE_EXTRACTED"
            rationale = "The B2 occurrence is a rule-extracted member of a collection record. Preserve the member text as one COLLECTION_ITEM segment at the recorded JSON pointer. The parent collection title/author metadata is retained as source metadata and is not independently verified as an individual poem title/authorship."
            segment_note = "Rule-extracted collection member preserved verbatim; parent collection metadata is not promoted to independently verified item-level metadata."

        ev_id = evidence_by_record[record_id]["evidence_id"]
        decision_id = stable_id("SGD", occ_id, "pr03_gate2_source_occurrence_v1")
        segment_ids: list[str] = []
        for index, source_text in enumerate(source_segments):
            segment_id = stable_id("TSG", occ_id, tv["text_version_id"], str(index))
            segment_ids.append(segment_id)
            pointer = json_pointer_append(base_pointer, index) if dataset_id == "chinese_poetry_b1" else base_pointer
            segment = {
                "schema_version": "1.1",
                "text_segment_id": segment_id,
                "source_occurrence_id": occ_id,
                "source_record_id": record_id,
                "segment_locator": {"json_pointer": pointer},
                "segment_kind": segment_kind,
                "segmentation_status": segment_status,
                "sequence_no": index,
                "source_text": source_text,
                "source_text_sha256": sha256_bytes(source_text.encode("utf-8")),
                "segmentation_decision_id": decision_id,
                "evidence_ids": [ev_id],
                "notes": segment_note,
                "created_at": generated_at,
            }
            segment_rows.append(segment)
        segment_counts_by_dataset[dataset_id] += len(source_segments)
        decision_rows.append({
            "schema_version": "1.1",
            "segmentation_decision_id": decision_id,
            "source_occurrence_id": occ_id,
            "outcome": "SEGMENT",
            "text_segment_ids": segment_ids,
            "rationale": rationale,
            "reviewer": "automated_rule:pr03_gate2_jiangxing_v1",
            "evidence_ids": [ev_id],
            "decided_at": generated_at,
            "created_at": generated_at,
        })

        author_name = (occ.get("author_name_as_recorded") or "").strip()
        title = (occ.get("title_as_recorded") or "").strip()
        if not author_name or not title:
            raise SystemExit(f"This focused Gate 2 baseline requires non-empty source author and title labels: {occ_id}")
        author_occurrences[author_name].add(record_id)
        author_id = stable_id("AUN", author_name)
        attribution_notes = (
            "Records the author label as recorded on this B1 source occurrence. This source-level assertion does not establish historical authorship."
            if dataset_id == "chinese_poetry_b1" else
            "The author label is inherited from the B2 collection-level source record for this extracted member. This records source metadata only and does not independently establish authorship of the individual member."
        )
        attribution_rows.append({
            "schema_version": "1.1",
            "attribution_assertion_id": stable_id("ATA", occ_id, author_id),
            "subject_type": "SOURCE_OCCURRENCE",
            "subject_id": occ_id,
            "author_name_id": author_id,
            "assertion_kind": "SOURCE_RECORDED",
            "stance": "ATTRIBUTED_TO",
            "source_record_id": record_id,
            "evidence_ids": [ev_id],
            "assessment_status": "UNASSESSED",
            "evidence_strength": "UNASSESSED",
            "notes": attribution_notes,
            "created_at": generated_at,
        })
        title_notes = (
            "Source-recorded title for the B1 occurrence; the sequence suffix is preserved verbatim."
            if dataset_id == "chinese_poetry_b1" else
            "The B2 title is the collection-level heading inherited from the parent source record, not an independently attested individual poem title."
        )
        title_rows.append({
            "schema_version": "1.1",
            "title_assertion_id": stable_id("TTA", occ_id, title),
            "subject_type": "SOURCE_OCCURRENCE",
            "subject_id": occ_id,
            "title_as_recorded": title,
            "title_type": "SOURCE_RECORDED",
            "source_record_id": record_id,
            "evidence_ids": [ev_id],
            "status": "UNASSESSED",
            "notes": title_notes,
            "created_at": generated_at,
        })

    author_rows = []
    for name in sorted(author_occurrences):
        author_rows.append({
            "schema_version": "1.1",
            "author_name_id": stable_id("AUN", name),
            "name_as_recorded": name,
            "normalized_search_name": name,
            "name_type": "SOURCE_RECORDED",
            "script": author_script(name),
            "language": "zh",
            "source_record_ids": sorted(author_occurrences[name]),
            "notes": "Preserved exactly as source-recorded. This name record is not an AuthorEntity and is not a verified historical-person identity.",
            "created_at": generated_at,
        })

    outputs = {
        "text_segments": segment_rows,
        "segmentation_decisions": decision_rows,
        "author_names": author_rows,
        "attribution_assertions": attribution_rows,
        "title_assertions": title_rows,
        "evidence": evidence_rows,
    }

    # Deterministic primary-key and cross-file integrity checks before writing.
    errors: list[str] = []
    id_sets: dict[str, set[str]] = {}
    for name, rows in outputs.items():
        id_field = OUTPUT_FILES[name][1]
        ids = [row.get(id_field) for row in rows]
        if len(ids) != len(set(ids)):
            errors.append(f"Duplicate primary keys in {name}.")
        id_sets[name] = set(ids)
    for row in segment_rows:
        if row["source_occurrence_id"] not in seen_occurrences:
            errors.append("TextSegment has unknown source occurrence.")
        if row["segmentation_decision_id"] not in id_sets["segmentation_decisions"]:
            errors.append("TextSegment has dangling segmentation decision.")
        if any(x not in id_sets["evidence"] for x in row["evidence_ids"]):
            errors.append("TextSegment has dangling evidence.")
    for row in decision_rows:
        if any(x not in id_sets["text_segments"] for x in row["text_segment_ids"]):
            errors.append("SegmentationDecision has dangling TextSegment.")
    for row in attribution_rows:
        if row["author_name_id"] not in id_sets["author_names"] or row["subject_id"] not in seen_occurrences:
            errors.append("AttributionAssertion has dangling author name or source occurrence.")
        if any(x not in id_sets["evidence"] for x in row["evidence_ids"]):
            errors.append("AttributionAssertion has dangling evidence.")
    for row in title_rows:
        if row["subject_id"] not in seen_occurrences or any(x not in id_sets["evidence"] for x in row["evidence_ids"]):
            errors.append("TitleAssertion has dangling subject or evidence.")
    for row in evidence_rows:
        if row["source_record_id"] not in records:
            errors.append("Evidence has dangling SourceRecord.")

    expected_outputs = {
        "text_segments": 600,
        "segmentation_decisions": 400,
        "author_names": 2,
        "attribution_assertions": 400,
        "title_assertions": 400,
        "evidence": 202,
    }
    for name, expected in expected_outputs.items():
        if len(outputs[name]) != expected:
            errors.append(f"Unexpected {name} count: expected {expected}, got {len(outputs[name])}.")

    schema_errors: list[str] = []
    for name, rows in outputs.items():
        schema_errors.extend(validate_rows(name, rows, schema_dir))
    errors.extend(schema_errors)

    input_hashes_after = {name: file_hash(path) for name, path in input_paths.items()}
    if input_hashes_before != input_hashes_after:
        errors.append("One or more V1.0 input files changed during the read-only build.")

    if errors:
        status = "FAILED"
    else:
        status = "PASSED"

    # Write generated JSONL only after all records have been constructed and checked.
    for name, rows in outputs.items():
        write_jsonl(output_dir / OUTPUT_FILES[name][0], rows)

    manifest = {
        "manifest_type": "PR03 Gate 2 input manifest",
        "generated_at": generated_at,
        "input_dir": str(input_dir),
        "inputs": {name: {"sha256": input_hashes_before[name], "records": len(data[Path(name).stem])} for name in input_names},
        "read_only_inputs_verified_unchanged": input_hashes_before == input_hashes_after,
    }
    (output_dir / "input_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "report_type": "TangPoetry-RAG PR03 Gate 2 V1.1 Entity Build Report",
        "report_version": "1.0",
        "generated_at": generated_at,
        "status": status,
        "input_dir": str(input_dir),
        "schema_dir": str(schema_dir),
        "output_dir": str(output_dir),
        "input_counts": {k: len(v) for k, v in data.items()},
        "output_counts": {k: len(v) for k, v in outputs.items()},
        "segment_counts_by_dataset": dict(segment_counts_by_dataset),
        "occurrence_counts_by_dataset": dict(occurrence_counts_by_dataset),
        "schema_errors": schema_errors,
        "integrity_errors": [x for x in errors if x not in schema_errors],
        "read_only_inputs_verified_unchanged": input_hashes_before == input_hashes_after,
        "interpretation_boundaries": [
            "B1's two source-native paragraphs are represented as two PARAGRAPH segments per occurrence.",
            "B2's rule-extracted collection member is represented as one COLLECTION_ITEM segment per occurrence.",
            "B2 collection-level title and author metadata are not promoted to independently verified poem-level facts.",
            "AttributionAssertion records source-reported metadata only; no historical authorship is confirmed.",
            "AuthorName is a source name form, not an AuthorEntity or a verified historical-person identity.",
            "WorkCandidate remains unverified; this Gate 2 build does not create or confirm WorkEntity records.",
            "Evidence content_hash uses the V1.0 canonical JSON payload hash, not an independently verified publisher checksum."
        ],
    }
    (output_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        "# PR03 Gate 2 V1.1知识对象生成报告", "",
        f"- 状态：**{status}**", f"- 生成时间（UTC）：{generated_at}",
        f"- 输入目录：`{input_dir}`", f"- 输出目录：`{output_dir}`", "",
        "## 一、输入数据", "", "| 数据对象 | 记录数 |", "|---|---:|",
    ]
    md += [f"| {k} | {len(v)} |" for k, v in data.items()]
    md += ["", "## 二、生成数据", "", "| 数据对象 | 生成数量 |", "|---|---:|"]
    md += [f"| {k} | {len(v)} |" for k, v in outputs.items()]
    md += ["", "## 三、来源分布", "", "| 来源 | Occurrence | TextSegment |", "|---|---:|---:|"]
    for ds in sorted(occurrence_counts_by_dataset):
        md.append(f"| {ds} | {occurrence_counts_by_dataset[ds]} | {segment_counts_by_dataset[ds]} |")
    md += ["", "## 四、解释边界", ""] + [f"- {x}" for x in report["interpretation_boundaries"]]
    md += ["", "## 五、校验", "", f"- Schema错误：{len(schema_errors)}", f"- 完整性错误：{len(errors) - len(schema_errors)}", f"- 输入文件未被修改：{input_hashes_before == input_hashes_after}", ""]
    if errors:
        md += ["## 问题明细", ""] + [f"- {x}" for x in errors[:200]]
    (output_dir / "build_report.md").write_text("\n".join(md), encoding="utf-8")

    print("=" * 72)
    print("PR03 GATE 2 V1.1 ENTITY BUILD " + status)
    print("=" * 72)
    print(f"Input SourceRecord: {len(records)}")
    print(f"Input SourceOccurrence: {len(occurrences)}")
    print(f"Input TextVersion: {len(text_versions)}")
    for name, rows in outputs.items():
        print(f"{name}: {len(rows)}")
    print(f"Schema errors: {len(schema_errors)}")
    print(f"Integrity errors: {len(errors) - len(schema_errors)}")
    print(f"V1.0 inputs unchanged: {input_hashes_before == input_hashes_after}")
    print(f"Output directory: {output_dir}")
    if errors:
        print("ERRORS:")
        for item in errors[:100]:
            print("- " + item)
        return 1
    print("PR03 GATE 2 ENTITY BUILD PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
