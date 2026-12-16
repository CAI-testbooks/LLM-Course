from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "processed" / "v1"
V11 = ROOT / "data" / "processed" / "v1_1"
REPORT_DIR = V11 / "reports"
MEMBERSHIP_FILE = V11 / "candidates" / "candidate_memberships.jsonl"
NORMALIZATION_FILE = V11 / "normalization" / "normalization_results.jsonl"
EXPECTED_TARGETS = 180


def iter_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as exc:
                raise RuntimeError(
                    f"Invalid JSONL at {path}:{line_no}: {exc}"
                ) from exc


def read_json(path: Path):
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def first_text(*values):
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def string_set(value):
    if not isinstance(value, list):
        return set()
    return {
        str(item).strip()
        for item in value
        if item is not None and str(item).strip()
    }


def source_dataset_from_id(source_record_id):
    if not isinstance(source_record_id, str) or "@" not in source_record_id:
        return ""
    return source_record_id.split("@", 1)[0]


def source_path_from_id(source_record_id):
    if not isinstance(source_record_id, str):
        return ""
    marker = ":data/raw/"
    if marker not in source_record_id:
        return ""
    return (
        "data/raw/"
        + source_record_id.split(marker, 1)[1].split("#", 1)[0]
    )


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Use the latest M3.3.0.3 report as the fixed 180-record target list.
    reports = sorted(
        REPORT_DIR.glob("m3_3_0_3_normalization_only_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not reports:
        raise FileNotFoundError(
            "No M3.3.0.3 normalization-only report found. "
            "Run M3.3.0.3 before M3.3.2."
        )

    input_report_path = reports[0]
    input_report = read_json(input_report_path)
    report_rows = input_report.get("records", [])

    target_ids = [
        str(row["source_occurrence_id"])
        for row in report_rows
        if row.get("source_occurrence_id")
    ]
    if len(target_ids) != len(set(target_ids)):
        raise RuntimeError(
            "Duplicate source_occurrence_id values in the M3.3.0.3 report."
        )
    if len(target_ids) != EXPECTED_TARGETS:
        raise RuntimeError(
            f"Expected {EXPECTED_TARGETS} targets; found {len(target_ids)}. "
            "Stop and inspect the latest M3.3.0.3 report."
        )

    target_set = set(target_ids)
    norm_report_by_sid = {
        str(row["source_occurrence_id"]): row
        for row in report_rows
        if row.get("source_occurrence_id")
    }

    # Pass 1: read CandidateMembership and NormalizationResult IDs.
    # This independently verifies that the target list still matches
    # the current local JSONL files.
    membership_count = 0
    membership_ids = set()
    membership_by_source = defaultdict(list)

    for row in iter_jsonl(MEMBERSHIP_FILE):
        membership_count += 1
        sid = row.get("source_occurrence_id")
        if sid:
            membership_ids.add(str(sid))
        if sid in target_set:
            membership_by_source[str(sid)].append(row)

    normalization_ids = set()
    normalization_by_sid = {}
    for row in iter_jsonl(NORMALIZATION_FILE):
        sid = row.get("source_occurrence_id")
        if not sid:
            continue
        sid = str(sid)
        normalization_ids.add(sid)
        if sid in target_set:
            if sid in normalization_by_sid:
                raise RuntimeError(
                    f"Duplicate NormalizationResult for source occurrence {sid}"
                )
            normalization_by_sid[sid] = row

    recomputed_targets = normalization_ids - membership_ids
    if recomputed_targets != target_set:
        missing_from_report = sorted(recomputed_targets - target_set)[:10]
        stale_in_report = sorted(target_set - recomputed_targets)[:10]
        raise RuntimeError(
            "The M3.3.0.3 target report does not match current JSONL inputs. "
            f"New targets not in report (sample): {missing_from_report}; "
            f"stale report targets (sample): {stale_in_report}. "
            "Do not continue until the input reports are reconciled."
        )

    # Load only target SourceOccurrence, SourceRecord and TextVersion rows.
    occurrence_by_sid = {}
    for row in iter_jsonl(V1 / "source_occurrences.jsonl"):
        sid = row.get("source_occurrence_id")
        if sid in target_set:
            sid = str(sid)
            if sid in occurrence_by_sid:
                raise RuntimeError(f"Duplicate SourceOccurrence ID: {sid}")
            occurrence_by_sid[sid] = row

    target_record_ids = {
        str(row.get("source_record_id"))
        for row in occurrence_by_sid.values()
        if row.get("source_record_id")
    }
    source_record_by_id = {}
    for row in iter_jsonl(V1 / "source_records.jsonl"):
        rid = row.get("source_record_id")
        if rid in target_record_ids:
            rid = str(rid)
            if rid in source_record_by_id:
                raise RuntimeError(f"Duplicate SourceRecord ID: {rid}")
            source_record_by_id[rid] = row

    text_versions_by_sid = defaultdict(list)
    for row in iter_jsonl(V1 / "text_versions.jsonl"):
        sid = row.get("source_occurrence_id")
        if sid in target_set:
            text_versions_by_sid[str(sid)].append(row)

    # Build read-only WorkCandidate indexes. No candidate is created,
    # merged, or reassigned by this script.
    candidate_ids = set()
    candidate_info = {}
    reverse_by_occurrence = defaultdict(set)
    reverse_by_record = defaultdict(set)
    exact_text_index = defaultdict(set)
    title_author_index = defaultdict(set)

    for candidate in iter_jsonl(V1 / "work_candidates.jsonl"):
        cid = candidate.get("candidate_work_id")
        if not cid:
            continue
        cid = str(cid)
        if cid in candidate_ids:
            raise RuntimeError(f"Duplicate WorkCandidate ID: {cid}")
        candidate_ids.add(cid)

        titles = string_set(candidate.get("title_variants_as_recorded"))
        authors = string_set(candidate.get("author_names_as_recorded"))
        normalized_text = candidate.get("normalized_text")
        profile_id = candidate.get("normalization_profile_id")

        candidate_info[cid] = {
            "candidate_work_id": cid,
            "candidate_status": candidate.get("candidate_status"),
            "candidate_basis": candidate.get("candidate_basis"),
            "normalization_profile_id": profile_id,
            "normalized_text_sha256": candidate.get("normalized_text_sha256"),
            "normalized_text_length": (
                len(normalized_text)
                if isinstance(normalized_text, str)
                else 0
            ),
            "title_variants_as_recorded": sorted(titles),
            "author_names_as_recorded": sorted(authors),
            "source_occurrence_count": len(
                candidate.get("source_occurrence_ids") or []
            ),
            "conflict_flags": candidate.get("conflict_flags") or [],
        }

        if isinstance(normalized_text, str) and normalized_text:
            exact_text_index[normalized_text].add(cid)

        for title in titles:
            for author in authors:
                title_author_index[(title, author)].add(cid)

        for sid in string_set(candidate.get("source_occurrence_ids")):
            if sid in target_set:
                reverse_by_occurrence[sid].add(cid)
        for rid in string_set(candidate.get("source_record_ids")):
            if rid in target_record_ids:
                reverse_by_record[rid].add(cid)

    # Diagnose each target.
    results = []
    root_causes = Counter()
    coverage = Counter()
    dataset_distribution = Counter()
    source_path_distribution = Counter()

    for sid in sorted(target_set):
        occurrence = occurrence_by_sid.get(sid, {})
        record_id = str(occurrence.get("source_record_id") or "")
        source_record = source_record_by_id.get(record_id, {})

        # V1.0 SourceOccurrence is the authoritative location for
        # title_as_recorded and author_name_as_recorded. Do not infer them
        # from SourceRecord payload fields.
        title = first_text(occurrence.get("title_as_recorded"))
        author = first_text(occurrence.get("author_name_as_recorded"))

        norm = normalization_by_sid.get(sid, {})
        norm_report = norm_report_by_sid.get(sid, {})
        normalized_text = first_text(
            norm.get("normalized_text"),
            norm_report.get("normalized_text"),
        )

        verbatim_versions = [
            row
            for row in text_versions_by_sid.get(sid, [])
            if row.get("version_kind") == "source_verbatim"
            or row.get("is_source_verbatim") is True
        ]
        verbatim_text = first_text(
            *[row.get("text_content") for row in verbatim_versions]
        )

        direct_id = str(occurrence.get("candidate_work_id") or "")
        direct_exists = bool(direct_id and direct_id in candidate_ids)
        reverse_ids = sorted(reverse_by_occurrence.get(sid, set()))
        reverse_record_ids = sorted(reverse_by_record.get(record_id, set()))
        exact_text_ids = (
            sorted(exact_text_index.get(normalized_text, set()))
            if normalized_text
            else []
        )
        title_author_ids = (
            sorted(title_author_index.get((title, author), set()))
            if title and author
            else []
        )
        membership_rows = membership_by_source.get(sid, [])

        if not occurrence:
            cause = "SOURCE_OCCURRENCE_MISSING"
        elif not source_record:
            cause = "SOURCE_RECORD_MISSING"
        elif not verbatim_versions:
            cause = "SOURCE_VERBATIM_VERSION_MISSING"
        elif not verbatim_text:
            cause = "SOURCE_VERBATIM_TEXT_EMPTY"
        elif not norm:
            cause = "NORMALIZATION_RESULT_MISSING"
        elif not normalized_text:
            cause = "NORMALIZED_TEXT_EMPTY"
        elif direct_id and not direct_exists:
            cause = "DIRECT_CANDIDATE_REFERENCE_DANGLING"
        elif direct_id and direct_exists and direct_id in reverse_ids:
            cause = "V1_CANDIDATE_EDGE_PRESENT_V1_1_MEMBERSHIP_MISSING"
        elif direct_id and direct_exists and reverse_record_ids:
            cause = "DIRECT_CANDIDATE_REFERENCE_WITH_RECORD_ONLY_REVERSE"
        elif direct_id and direct_exists:
            cause = "DIRECT_CANDIDATE_REFERENCE_WITHOUT_REVERSE_LINK"
        elif reverse_ids:
            cause = "REVERSE_OCCURRENCE_LINK_WITHOUT_DIRECT_REFERENCE"
        elif reverse_record_ids:
            cause = "REVERSE_RECORD_LINK_WITHOUT_OCCURRENCE_LINK"
        elif len(exact_text_ids) == 1:
            cause = "UNLINKED_UNIQUE_EXACT_TEXT_CANDIDATE"
        elif len(exact_text_ids) > 1:
            cause = "AMBIGUOUS_EXACT_TEXT_CANDIDATES"
        elif title_author_ids:
            cause = "TITLE_AUTHOR_ONLY_MATCH_REQUIRES_REVIEW"
        else:
            cause = "NO_EXISTING_CANDIDATE_MATCH"

        root_causes[cause] += 1
        dataset_id = source_dataset_from_id(record_id)
        source_path = source_path_from_id(record_id)
        dataset_distribution[dataset_id or "UNRESOLVED"] += 1
        source_path_distribution[source_path or "UNRESOLVED"] += 1
        coverage["source_occurrence_found"] += bool(occurrence)
        coverage["source_record_found"] += bool(source_record)
        coverage["source_verbatim_found"] += bool(verbatim_text)
        coverage["normalization_result_found"] += bool(norm)
        coverage["candidate_membership_found"] += bool(membership_rows)
        coverage["direct_candidate_id_present"] += bool(direct_id)
        coverage["direct_candidate_id_resolves"] += direct_exists
        coverage["reverse_occurrence_link_found"] += bool(reverse_ids)
        coverage["reverse_record_link_found"] += bool(reverse_record_ids)
        coverage["exact_text_match_found"] += bool(exact_text_ids)
        coverage["title_author_match_found"] += bool(title_author_ids)

        results.append({
            "source_occurrence_id": sid,
            "source_record_id": record_id,
            "source_dataset_id": dataset_id,
            "source_path": source_path,
            "title_as_recorded": title,
            "author_name_as_recorded": author,
            "source_occurrence_found": bool(occurrence),
            "source_record_found": bool(source_record),
            "source_verbatim_version_count": len(verbatim_versions),
            "source_verbatim_text_length": len(verbatim_text),
            "normalization_result_found": bool(norm),
            "normalization_profile_id": norm.get("profile_id"),
            "normalized_text_length": len(normalized_text),
            "candidate_membership_row_count": len(membership_rows),
            "direct_candidate_work_id": direct_id,
            "direct_candidate_id_resolves": direct_exists,
            "reverse_occurrence_candidate_ids": reverse_ids,
            "reverse_record_candidate_ids": reverse_record_ids,
            "exact_text_candidate_ids": exact_text_ids[:20],
            "exact_text_candidate_summaries": [
                candidate_info[cid] for cid in exact_text_ids[:10]
            ],
            "title_author_candidate_ids": title_author_ids[:20],
            "title_author_candidate_summaries": [
                candidate_info[cid] for cid in title_author_ids[:10]
            ],
            "root_cause_code": cause,
        })

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORT_DIR / f"m3_3_2_candidate_evidence_detail_{timestamp}.json"
    csv_path = REPORT_DIR / f"m3_3_2_candidate_evidence_detail_{timestamp}.csv"
    md_path = REPORT_DIR / f"m3_3_2_candidate_evidence_detail_{timestamp}.md"

    summary = {
        "report_type": "M3.3.2 Candidate Evidence Detail Audit",
        "generated_at": datetime.now().astimezone().isoformat(),
        "input_report": str(input_report_path.relative_to(ROOT)),
        "target_count": len(target_set),
        "candidate_membership_total": membership_count,
        "work_candidate_total": len(candidate_ids),
        "source_occurrences_found": len(occurrence_by_sid),
        "source_records_found": len(source_record_by_id),
        "normalization_results_found": len(normalization_by_sid),
        "root_cause_distribution": dict(root_causes),
        "dataset_distribution": dict(dataset_distribution),
        "source_path_distribution": dict(source_path_distribution),
        "coverage_counts": dict(coverage),
        "automatic_membership_creation": False,
        "automatic_work_merging": False,
        "source_data_modified": False,
        "v1_0_data_modified": False,
        "v1_1_data_modified": False,
    }

    json_path.write_text(
        json.dumps({"summary": summary, "records": results},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    columns = list(results[0].keys()) if results else []
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in results:
            out = row.copy()
            for key in (
                "reverse_occurrence_candidate_ids",
                "reverse_record_candidate_ids",
                "exact_text_candidate_ids",
                "exact_text_candidate_summaries",
                "title_author_candidate_ids",
                "title_author_candidate_summaries",
            ):
                out[key] = json.dumps(out[key], ensure_ascii=False)
            writer.writerow(out)

    md = [
        "# M3.3.2 Candidate Evidence Detail Audit",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Target records: {summary['target_count']}",
        f"- CandidateMembership total: {summary['candidate_membership_total']}",
        f"- WorkCandidate total: {summary['work_candidate_total']}",
        "",
        "## Root-cause distribution",
        "",
    ]
    for key, value in root_causes.most_common():
        md.append(f"- {key}: {value}")
    md += ["", "## Dataset distribution", ""]
    for key, value in dataset_distribution.most_common():
        md.append(f"- {key}: {value}")
    md += ["", "## Source-file distribution", ""]
    for key, value in source_path_distribution.most_common():
        md.append(f"- {value}: `{key}`")
    md += ["", "## Coverage", ""]
    for key, value in coverage.items():
        md.append(f"- {key}: {value}/{len(target_set)}")
    md += [
        "",
        "## Decision boundary",
        "",
        "- This report is read-only diagnosis only.",
        "- No CandidateMembership rows were created.",
        "- No WorkCandidate records were changed or merged.",
        "- Exact text matches are candidate links for review, not historical identity confirmation.",
        "- Title/author matches alone are not sufficient to create a membership edge.",
        "",
        "## Output files",
        "",
        f"- JSON: `{json_path}`",
        f"- CSV: `{csv_path}`",
        f"- Markdown: `{md_path}`",
    ]
    md_path.write_text("\n".join(md), encoding="utf-8")

    print("=" * 72)
    print("M3.3.2 CANDIDATE EVIDENCE DETAIL AUDIT COMPLETED")
    print("=" * 72)
    print("Target records:", len(target_set))
    print("CandidateMembership total:", membership_count)
    print("WorkCandidate total:", len(candidate_ids))
    print("SourceOccurrence found:", len(occurrence_by_sid))
    print("SourceRecord found:", len(source_record_by_id))
    print("NormalizationResult found:", len(normalization_by_sid))
    print("\nRoot-cause distribution:")
    for key, value in root_causes.most_common():
        print(f"  {key}: {value}")
    print("\nOutput files:")
    print("JSON:", json_path)
    print("CSV:", csv_path)
    print("Markdown:", md_path)
    print("\nREAD ONLY: V1.0/V1.1 source data not modified.")
    print("AUTOMATIC MEMBERSHIP CREATION: NONE")
    print("AUTOMATIC WORK MERGING: NONE")
    print("=" * 72)


if __name__ == "__main__":
    main()
