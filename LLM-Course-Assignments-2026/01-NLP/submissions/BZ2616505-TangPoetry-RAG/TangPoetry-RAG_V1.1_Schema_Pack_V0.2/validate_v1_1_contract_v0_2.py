#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TangPoetry-RAG V1.1 V0.2 contract validator: schema, semantics, and cross-file references.

Read-only:
- Reads V1.0 JSONL source entities.
- Reads any available V1.1 JSONL files.
- Validates V1.1 records against the V1.1 JSON Schemas.
- Checks primary-key uniqueness, cross-file references, and selected
  cross-record consistency rules.
- Writes timestamped audit reports only; never modifies input data.

Default project layout:
  data/processed/v1/
      source_datasets.jsonl
      source_records.jsonl
      source_occurrences.jsonl
      text_versions.jsonl
      work_candidates.jsonl
  data/processed/v1_1/
      <19 V1.1 JSONL files>
  schemas/v1.1_v0.2/
      <19 *.schema.json files>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from jsonschema import Draft202012Validator
except ImportError:
    print(
        "ERROR: jsonschema is not installed. Run: python -m pip install "
        "\"jsonschema>=4.23,<5\"",
        file=sys.stderr,
    )
    raise SystemExit(2)


V10_FILES = {
    "source_datasets": ("source_datasets.jsonl", "source_dataset_id"),
    "source_records": ("source_records.jsonl", "source_record_id"),
    "source_occurrences": ("source_occurrences.jsonl", "source_occurrence_id"),
    "text_versions": ("text_versions.jsonl", "text_version_id"),
    "work_candidates": ("work_candidates.jsonl", "candidate_work_id"),
}

# logical_name: (JSONL filename, primary-key field, schema filename)
V11_FILES = {
    "normalization_profiles": (
        "normalization_profiles.jsonl", "profile_id",
        "normalization_profiles.schema.json",
    ),
    "normalization_rules": (
        "normalization_rules.jsonl", "rule_id",
        "normalization_rules.schema.json",
    ),
    "normalization_results": (
        "normalization_results.jsonl", "normalization_result_id",
        "normalization_results.schema.json",
    ),
    "text_segments": (
        "text_segments.jsonl", "text_segment_id",
        "text_segments.schema.json",
    ),
    "segmentation_decisions": (
        "segmentation_decisions.jsonl", "segmentation_decision_id",
        "segmentation_decisions.schema.json",
    ),
    "candidate_decisions": (
        "candidate_decisions.jsonl", "candidate_decision_id",
        "candidate_decisions.schema.json",
    ),
    "candidate_memberships": (
        "candidate_memberships.jsonl", "candidate_membership_id",
        "candidate_memberships.schema.json",
    ),
    "candidate_relations": (
        "candidate_relations.jsonl", "candidate_relation_id",
        "candidate_relations.schema.json",
    ),
    "work_entities": (
        "work_entities.jsonl", "work_entity_id",
        "work_entities.schema.json",
    ),
    "work_versions": (
        "work_versions.jsonl", "work_version_id",
        "work_versions.schema.json",
    ),
    "work_version_text_links": (
        "work_version_text_links.jsonl", "work_version_text_link_id",
        "work_version_text_links.schema.json",
    ),
    "collection_memberships": (
        "collection_memberships.jsonl", "collection_membership_id",
        "collection_memberships.schema.json",
    ),
    "work_relations": (
        "work_relations.jsonl", "work_relation_id",
        "work_relations.schema.json",
    ),
    "author_entities": (
        "author_entities.jsonl", "author_entity_id",
        "author_entities.schema.json",
    ),
    "author_names": (
        "author_names.jsonl", "author_name_id",
        "author_names.schema.json",
    ),
    "author_name_entity_links": (
        "author_name_entity_links.jsonl", "author_name_entity_link_id",
        "author_name_entity_links.schema.json",
    ),
    "attribution_assertions": (
        "attribution_assertions.jsonl", "attribution_assertion_id",
        "attribution_assertions.schema.json",
    ),
    "title_assertions": (
        "title_assertions.jsonl", "title_assertion_id",
        "title_assertions.schema.json",
    ),
    "evidence": (
        "evidence.jsonl", "evidence_id",
        "evidence.schema.json",
    ),
}


class Audit:
    def __init__(self) -> None:
        self.issues: List[Dict[str, Any]] = []
        self.counts: Counter = Counter()
        self.records: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.rows: Dict[str, List[Dict[str, Any]]] = {}
        self.loaded_v10 = set()
        self.loaded_v11 = set()
        self.schema_checked = 0
        self.schema_invalid = 0
        self.missing_v11_files: List[str] = []

    def add(
        self,
        severity: str,
        code: str,
        message: str,
        location: Optional[str] = None,
    ) -> None:
        self.issues.append({
            "severity": severity,
            "code": code,
            "location": location or "",
            "message": message,
        })
        self.counts[f"{severity}:{code}"] += 1

    def has_errors(self) -> bool:
        return any(x["severity"] == "ERROR" for x in self.issues)


def read_jsonl(
    path: Path,
    logical_name: str,
    id_field: str,
    audit: Audit,
    severity_if_missing: str = "ERROR",
    keep_all_fields: bool = True,
    keep_fields: Optional[Iterable[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    index: Dict[str, Dict[str, Any]] = {}

    if not path.exists():
        audit.add(
            severity_if_missing,
            "JSONL_FILE_MISSING",
            f"{logical_name}: file not found: {path}",
            str(path),
        )
        return rows, index

    line_no = 0
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            for raw in f:
                line_no += 1
                if not raw.strip():
                    continue
                location = f"{path}:{line_no}"
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError as exc:
                    audit.add(
                        "ERROR", "JSONL_PARSE_ERROR",
                        f"Invalid JSON: {exc.msg} (column {exc.colno})",
                        location,
                    )
                    continue
                if not isinstance(obj, dict):
                    audit.add(
                        "ERROR", "JSONL_ROW_NOT_OBJECT",
                        "Each JSONL row must be a JSON object.",
                        location,
                    )
                    continue

                if keep_all_fields:
                    row = obj
                else:
                    fields = set(keep_fields or ()) | {id_field}
                    row = {k: obj.get(k) for k in fields if k in obj}

                rows.append(row)
                record_id = obj.get(id_field)
                if not isinstance(record_id, str) or not record_id:
                    audit.add(
                        "ERROR", "PRIMARY_KEY_MISSING",
                        f"{logical_name}: missing or empty primary key '{id_field}'.",
                        location,
                    )
                    continue
                if record_id in index:
                    audit.add(
                        "ERROR", "DUPLICATE_PRIMARY_KEY",
                        f"{logical_name}: duplicate {id_field}={record_id!r}.",
                        location,
                    )
                    continue
                index[record_id] = row

    except OSError as exc:
        audit.add(
            "ERROR", "JSONL_READ_ERROR",
            f"Could not read {path}: {exc}",
            str(path),
        )

    return rows, index


def load_schema(schema_path: Path, audit: Audit, logical_name: str):
    if not schema_path.exists():
        audit.add(
            "ERROR", "SCHEMA_FILE_MISSING",
            f"Schema file not found: {schema_path}",
            str(schema_path),
        )
        return None
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
        Draft202012Validator.check_schema(schema)
        audit.schema_checked += 1
        return Draft202012Validator(schema)
    except Exception as exc:
        audit.schema_invalid += 1
        audit.add(
            "ERROR", "SCHEMA_INVALID",
            f"{logical_name}: schema cannot be loaded/validated: {exc}",
            str(schema_path),
        )
        return None


def validate_rows_against_schema(
    logical_name: str,
    rows: List[Dict[str, Any]],
    validator,
    audit: Audit,
    max_errors: int = 100,
) -> None:
    if validator is None:
        return
    emitted = 0
    for i, row in enumerate(rows, start=1):
        errors = sorted(
            validator.iter_errors(row),
            key=lambda e: (list(e.absolute_path), e.message),
        )
        for err in errors:
            audit.schema_invalid += 1
            path = ".".join(str(x) for x in err.absolute_path) or "<root>"
            audit.add(
                "ERROR", "RECORD_SCHEMA_INVALID",
                f"{logical_name} row {i}, field {path}: {err.message}",
                f"{logical_name}.jsonl:{i}",
            )
            emitted += 1
            if emitted >= max_errors:
                audit.add(
                    "WARNING", "SCHEMA_ERROR_OUTPUT_CAPPED",
                    f"{logical_name}: stopped listing schema errors after {max_errors}.",
                )
                return


def ref(
    audit: Audit,
    indexes: Dict[str, Dict[str, Dict[str, Any]]],
    target: str,
    value: Any,
    where: str,
    optional: bool = True,
) -> None:
    if value is None or value == "":
        if not optional:
            audit.add("ERROR", "REQUIRED_REFERENCE_EMPTY",
                      f"Required reference to {target} is empty.", where)
        return
    if not isinstance(value, str):
        audit.add("ERROR", "REFERENCE_NOT_STRING",
                  f"Reference to {target} must be a string; got {type(value).__name__}.",
                  where)
        return
    if target not in indexes:
        audit.add(
            "WARNING", "REFERENCE_TARGET_FILE_UNAVAILABLE",
            f"Cannot verify reference {value!r}: target dataset '{target}' is not loaded.",
            where,
        )
        return
    if value not in indexes[target]:
        audit.add(
            "ERROR", "DANGLING_REFERENCE",
            f"Reference {value!r} does not exist in '{target}'.",
            where,
        )


def refs(
    audit: Audit,
    indexes: Dict[str, Dict[str, Dict[str, Any]]],
    target: str,
    values: Any,
    where: str,
) -> None:
    if values is None:
        return
    if not isinstance(values, list):
        audit.add("ERROR", "REFERENCE_ARRAY_NOT_LIST",
                  f"Expected an array of references to {target}.", where)
        return
    for i, value in enumerate(values):
        ref(audit, indexes, target, value, f"{where}[{i}]")


def evidence_refs(row, logical_name, row_no, indexes, audit):
    refs(audit, indexes, "evidence", row.get("evidence_ids"),
         f"{logical_name}.jsonl:{row_no}.evidence_ids")


def subject_target(subject_type: Any) -> Optional[str]:
    return {
        "WORK_ENTITY": "work_entities",
        "WORK_VERSION": "work_versions",
        "SOURCE_OCCURRENCE": "source_occurrences",
        "TEXT_SEGMENT": "text_segments",
    }.get(subject_type)


def cross_check(audit: Audit) -> None:
    idx = audit.records
    rows = audit.rows

    # V1.0 base referential integrity.
    for i, row in enumerate(rows.get("source_records", []), 1):
        ref(audit, idx, "source_datasets", row.get("source_dataset_id"),
            f"source_records.jsonl:{i}.source_dataset_id")
    for i, row in enumerate(rows.get("source_occurrences", []), 1):
        ref(audit, idx, "source_records", row.get("source_record_id"),
            f"source_occurrences.jsonl:{i}.source_record_id")
    for i, row in enumerate(rows.get("text_versions", []), 1):
        ref(audit, idx, "source_occurrences", row.get("source_occurrence_id"),
            f"text_versions.jsonl:{i}.source_occurrence_id")

    # Normalization profile -> rules; rules -> profile.
    for i, row in enumerate(rows.get("normalization_profiles", []), 1):
        for j, op in enumerate(row.get("operations") or []):
            if isinstance(op, dict):
                refs(audit, idx, "normalization_rules", op.get("rule_ids"),
                     f"normalization_profiles.jsonl:{i}.operations[{j}].rule_ids")

    for i, row in enumerate(rows.get("normalization_rules", []), 1):
        ref(audit, idx, "normalization_profiles", row.get("profile_id"),
            f"normalization_rules.jsonl:{i}.profile_id", optional=False)
        evidence_refs(row, "normalization_rules", i, idx, audit)

    for i, row in enumerate(rows.get("normalization_results", []), 1):
        tv_id = row.get("text_version_id")
        so_id = row.get("source_occurrence_id")
        ref(audit, idx, "text_versions", tv_id,
            f"normalization_results.jsonl:{i}.text_version_id", optional=False)
        ref(audit, idx, "source_occurrences", so_id,
            f"normalization_results.jsonl:{i}.source_occurrence_id", optional=False)
        ref(audit, idx, "normalization_profiles", row.get("profile_id"),
            f"normalization_results.jsonl:{i}.profile_id", optional=False)
        if tv_id in idx.get("text_versions", {}) and so_id:
            actual = idx["text_versions"][tv_id].get("source_occurrence_id")
            if actual != so_id:
                audit.add(
                    "ERROR", "NORMALIZATION_SOURCE_PAIR_MISMATCH",
                    f"text_version_id {tv_id!r} belongs to source_occurrence_id "
                    f"{actual!r}, not {so_id!r}.",
                    f"normalization_results.jsonl:{i}",
                )

    # Segmentation.
    for i, row in enumerate(rows.get("text_segments", []), 1):
        so_id = row.get("source_occurrence_id")
        sr_id = row.get("source_record_id")
        ref(audit, idx, "source_occurrences", so_id,
            f"text_segments.jsonl:{i}.source_occurrence_id", optional=False)
        ref(audit, idx, "source_records", sr_id,
            f"text_segments.jsonl:{i}.source_record_id", optional=False)
        ref(audit, idx, "segmentation_decisions", row.get("segmentation_decision_id"),
            f"text_segments.jsonl:{i}.segmentation_decision_id")
        evidence_refs(row, "text_segments", i, idx, audit)
        if so_id in idx.get("source_occurrences", {}) and sr_id:
            actual = idx["source_occurrences"][so_id].get("source_record_id")
            if actual != sr_id:
                audit.add(
                    "ERROR", "SEGMENT_SOURCE_PAIR_MISMATCH",
                    f"Occurrence {so_id!r} belongs to source_record_id "
                    f"{actual!r}, not {sr_id!r}.",
                    f"text_segments.jsonl:{i}",
                )

    for i, row in enumerate(rows.get("segmentation_decisions", []), 1):
        so_id = row.get("source_occurrence_id")
        ref(audit, idx, "source_occurrences", so_id,
            f"segmentation_decisions.jsonl:{i}.source_occurrence_id",
            optional=False)
        refs(audit, idx, "text_segments", row.get("text_segment_ids"),
             f"segmentation_decisions.jsonl:{i}.text_segment_ids")
        evidence_refs(row, "segmentation_decisions", i, idx, audit)
        for segment_id in row.get("text_segment_ids") or []:
            segment = idx.get("text_segments", {}).get(segment_id)
            if segment:
                if segment.get("source_occurrence_id") != so_id:
                    audit.add(
                        "ERROR", "SEGMENT_DECISION_OCCURRENCE_MISMATCH",
                        f"Segment {segment_id!r} does not belong to decision "
                        f"source_occurrence_id {so_id!r}.",
                        f"segmentation_decisions.jsonl:{i}",
                    )
                backref = segment.get("segmentation_decision_id")
                if backref and backref != row.get("segmentation_decision_id"):
                    audit.add(
                        "ERROR", "SEGMENT_DECISION_BACKREF_MISMATCH",
                        f"Segment {segment_id!r} points to decision {backref!r}.",
                        f"segmentation_decisions.jsonl:{i}",
                    )

    # CandidateMembership preserves the V1.0 candidate-to-occurrence edge.
    for i, row in enumerate(rows.get("candidate_memberships", []), 1):
        ref(audit, idx, "work_candidates", row.get("candidate_work_id"),
            f"candidate_memberships.jsonl:{i}.candidate_work_id", optional=False)
        ref(audit, idx, "source_occurrences", row.get("source_occurrence_id"),
            f"candidate_memberships.jsonl:{i}.source_occurrence_id", optional=False)
        ref(audit, idx, "normalization_profiles", row.get("normalization_profile_id"),
            f"candidate_memberships.jsonl:{i}.normalization_profile_id")
        ref(audit, idx, "candidate_decisions", row.get("decision_id"),
            f"candidate_memberships.jsonl:{i}.decision_id")
        evidence_refs(row, "candidate_memberships", i, idx, audit)

    # Candidate decisions and relations use V1.0 WorkCandidate IDs.
    for i, row in enumerate(rows.get("candidate_decisions", []), 1):
        ref(audit, idx, "work_candidates", row.get("candidate_work_id"),
            f"candidate_decisions.jsonl:{i}.candidate_work_id", optional=False)
        refs(audit, idx, "source_occurrences", row.get("affected_source_occurrence_ids"),
             f"candidate_decisions.jsonl:{i}.affected_source_occurrence_ids")
        refs(audit, idx, "work_entities", row.get("resulting_work_entity_ids"),
             f"candidate_decisions.jsonl:{i}.resulting_work_entity_ids")
        evidence_refs(row, "candidate_decisions", i, idx, audit)

    for i, row in enumerate(rows.get("candidate_relations", []), 1):
        a = row.get("source_candidate_work_id")
        b = row.get("target_candidate_work_id")
        ref(audit, idx, "work_candidates", a,
            f"candidate_relations.jsonl:{i}.source_candidate_work_id",
            optional=False)
        ref(audit, idx, "work_candidates", b,
            f"candidate_relations.jsonl:{i}.target_candidate_work_id",
            optional=False)
        if a and b and a == b:
            audit.add("ERROR", "SELF_CANDIDATE_RELATION",
                      "A candidate relation cannot point to itself.",
                      f"candidate_relations.jsonl:{i}")
        evidence_refs(row, "candidate_relations", i, idx, audit)

    # Work entities, versions, and links.
    for i, row in enumerate(rows.get("work_entities", []), 1):
        ref(audit, idx, "candidate_decisions", row.get("decision_id"),
            f"work_entities.jsonl:{i}.decision_id")
        refs(audit, idx, "work_entities", row.get("supersedes_work_entity_ids"),
             f"work_entities.jsonl:{i}.supersedes_work_entity_ids")
        evidence_refs(row, "work_entities", i, idx, audit)

    for i, row in enumerate(rows.get("work_versions", []), 1):
        ref(audit, idx, "work_entities", row.get("work_entity_id"),
            f"work_versions.jsonl:{i}.work_entity_id", optional=False)
        ref(audit, idx, "candidate_decisions", row.get("decision_id"),
            f"work_versions.jsonl:{i}.decision_id")
        evidence_refs(row, "work_versions", i, idx, audit)

    for i, row in enumerate(rows.get("work_version_text_links", []), 1):
        work_version_id = row.get("work_version_id")
        text_version_id = row.get("text_version_id")
        text_segment_id = row.get("text_segment_id")
        ref(audit, idx, "work_versions", work_version_id,
            f"work_version_text_links.jsonl:{i}.work_version_id",
            optional=False)

        # README semantic rule: exactly one target must be populated.
        target_count = int(bool(text_version_id)) + int(bool(text_segment_id))
        if target_count != 1:
            audit.add(
                "ERROR", "WORK_VERSION_TEXT_LINK_TARGET_CARDINALITY",
                "Exactly one of text_version_id or text_segment_id must be populated.",
                f"work_version_text_links.jsonl:{i}",
            )
        if text_version_id:
            ref(audit, idx, "text_versions", text_version_id,
                f"work_version_text_links.jsonl:{i}.text_version_id")
        if text_segment_id:
            ref(audit, idx, "text_segments", text_segment_id,
                f"work_version_text_links.jsonl:{i}.text_segment_id")
        evidence_refs(row, "work_version_text_links", i, idx, audit)

    for i, row in enumerate(rows.get("collection_memberships", []), 1):
        parent = row.get("parent_work_entity_id")
        child = row.get("child_work_entity_id")
        ref(audit, idx, "work_entities", parent,
            f"collection_memberships.jsonl:{i}.parent_work_entity_id",
            optional=False)
        ref(audit, idx, "work_entities", child,
            f"collection_memberships.jsonl:{i}.child_work_entity_id",
            optional=False)
        if parent and child and parent == child:
            audit.add("ERROR", "SELF_COLLECTION_MEMBERSHIP",
                      "A work entity cannot be its own collection child.",
                      f"collection_memberships.jsonl:{i}")
        ref(audit, idx, "source_occurrences", row.get("source_occurrence_id"),
            f"collection_memberships.jsonl:{i}.source_occurrence_id")
        evidence_refs(row, "collection_memberships", i, idx, audit)

    for i, row in enumerate(rows.get("work_relations", []), 1):
        source = row.get("source_work_entity_id")
        target = row.get("target_work_entity_id")
        ref(audit, idx, "work_entities", source,
            f"work_relations.jsonl:{i}.source_work_entity_id",
            optional=False)
        ref(audit, idx, "work_entities", target,
            f"work_relations.jsonl:{i}.target_work_entity_id",
            optional=False)
        if source and target and source == target:
            audit.add("ERROR", "SELF_WORK_RELATION",
                      "A work relation cannot point from an entity to itself.",
                      f"work_relations.jsonl:{i}")
        evidence_refs(row, "work_relations", i, idx, audit)

    # Author identities and name forms.
    for i, row in enumerate(rows.get("author_names", []), 1):
        refs(audit, idx, "source_records", row.get("source_record_ids"),
             f"author_names.jsonl:{i}.source_record_ids")

    for i, row in enumerate(rows.get("author_entities", []), 1):
        evidence_refs(row, "author_entities", i, idx, audit)

    for i, row in enumerate(rows.get("author_name_entity_links", []), 1):
        ref(audit, idx, "author_names", row.get("author_name_id"),
            f"author_name_entity_links.jsonl:{i}.author_name_id",
            optional=False)
        ref(audit, idx, "author_entities", row.get("author_entity_id"),
            f"author_name_entity_links.jsonl:{i}.author_entity_id",
            optional=False)
        evidence_refs(row, "author_name_entity_links", i, idx, audit)

    # Attribution and title assertions: subject_id is polymorphic.
    for i, row in enumerate(rows.get("attribution_assertions", []), 1):
        target = subject_target(row.get("subject_type"))
        if target is None:
            audit.add("ERROR", "UNKNOWN_ASSERTION_SUBJECT_TYPE",
                      f"Unknown subject_type {row.get('subject_type')!r}.",
                      f"attribution_assertions.jsonl:{i}.subject_type")
        else:
            ref(audit, idx, target, row.get("subject_id"),
                f"attribution_assertions.jsonl:{i}.subject_id",
                optional=False)
        ref(audit, idx, "author_names", row.get("author_name_id"),
            f"attribution_assertions.jsonl:{i}.author_name_id")
        ref(audit, idx, "author_entities", row.get("author_entity_id"),
            f"attribution_assertions.jsonl:{i}.author_entity_id")
        ref(audit, idx, "source_records", row.get("source_record_id"),
            f"attribution_assertions.jsonl:{i}.source_record_id")
        evidence_refs(row, "attribution_assertions", i, idx, audit)

    for i, row in enumerate(rows.get("title_assertions", []), 1):
        target = subject_target(row.get("subject_type"))
        if target is None:
            audit.add("ERROR", "UNKNOWN_ASSERTION_SUBJECT_TYPE",
                      f"Unknown subject_type {row.get('subject_type')!r}.",
                      f"title_assertions.jsonl:{i}.subject_type")
        else:
            ref(audit, idx, target, row.get("subject_id"),
                f"title_assertions.jsonl:{i}.subject_id",
                optional=False)
        ref(audit, idx, "source_records", row.get("source_record_id"),
            f"title_assertions.jsonl:{i}.source_record_id")
        evidence_refs(row, "title_assertions", i, idx, audit)

    # Evidence can optionally point to an original source record.
    for i, row in enumerate(rows.get("evidence", []), 1):
        ref(audit, idx, "source_records", row.get("source_record_id"),
            f"evidence.jsonl:{i}.source_record_id")


def semantic_check(audit: Audit) -> None:
    """Check non-local business invariants not fully expressible in JSON Schema."""
    rows = audit.rows

    def issue(code: str, message: str, where: str, severity: str = "ERROR") -> None:
        audit.add(severity, code, message, where)

    # A candidate-occurrence pair is a single membership edge.
    membership_pairs = set()
    for i, row in enumerate(rows.get("candidate_memberships", []), 1):
        pair = (row.get("candidate_work_id"), row.get("source_occurrence_id"))
        where = f"candidate_memberships.jsonl:{i}"
        if pair in membership_pairs:
            issue("DUPLICATE_CANDIDATE_MEMBERSHIP_PAIR", f"Duplicate candidate/occurrence membership pair: {pair!r}.", where)
        membership_pairs.add(pair)

    # Decisions may only act on source occurrences that belong to the referenced candidate.
    if "candidate_memberships" in audit.loaded_v11:
        candidate_to_occurrences = defaultdict(set)
        for row in rows.get("candidate_memberships", []):
            candidate_to_occurrences[row.get("candidate_work_id")].add(row.get("source_occurrence_id"))
        for i, row in enumerate(rows.get("candidate_decisions", []), 1):
            candidate_id = row.get("candidate_work_id")
            known_members = candidate_to_occurrences.get(candidate_id, set())
            for occurrence_id in row.get("affected_source_occurrence_ids") or []:
                if occurrence_id not in known_members:
                    issue("DECISION_OCCURRENCE_NOT_IN_CANDIDATE", f"Affected occurrence {occurrence_id!r} is not a member of candidate {candidate_id!r}.", f"candidate_decisions.jsonl:{i}")

    # TextSegment labels must not overstate unresolved segmentation.
    for i, row in enumerate(rows.get("text_segments", []), 1):
        if row.get("segment_kind") == "POEM" and row.get("segmentation_status") == "UNRESOLVED":
            issue("UNRESOLVED_SEGMENT_LABELLED_POEM", "A POEM segment_kind with UNRESOLVED status needs review; do not treat it as a confirmed poem.", f"text_segments.jsonl:{i}", "WARNING")

    # A collection graph must be acyclic, even if all individual parent/child IDs exist.
    graph = defaultdict(list)
    membership_rows = rows.get("collection_memberships", [])
    for i, row in enumerate(membership_rows, 1):
        parent = row.get("parent_work_entity_id")
        child = row.get("child_work_entity_id")
        where = f"collection_memberships.jsonl:{i}"
        if parent and child and parent == child:
            issue("SELF_COLLECTION_MEMBERSHIP", "Parent and child WorkEntity IDs must differ.", where)
        if parent and child and row.get("membership_status") != "REJECTED":
            graph[parent].append((child, i))

    visiting, visited = set(), set()
    cycle_edges = set()
    def visit(node):
        if node in visiting:
            return
        if node in visited:
            return
        visiting.add(node)
        for child, row_no in graph.get(node, []):
            if child in visiting:
                cycle_edges.add(row_no)
            else:
                visit(child)
        visiting.remove(node)
        visited.add(node)
    for node in list(graph):
        visit(node)
    for row_no in sorted(cycle_edges):
        issue("COLLECTION_MEMBERSHIP_CYCLE", "CollectionMembership edges create a directed cycle.", f"collection_memberships.jsonl:{row_no}")

    # Supersession must not point an entity to itself.
    for i, row in enumerate(rows.get("work_entities", []), 1):
        work_id = row.get("work_entity_id")
        if work_id and work_id in (row.get("supersedes_work_entity_ids") or []):
            issue("WORK_ENTITY_SUPERSEDES_SELF", "A WorkEntity cannot supersede itself.", f"work_entities.jsonl:{i}")

    # Normalization profile operation order and per-profile rule order must be unique.
    for i, row in enumerate(rows.get("normalization_profiles", []), 1):
        orders = [op.get("order") for op in (row.get("operations") or []) if isinstance(op, dict) and op.get("order") is not None]
        if len(orders) != len(set(orders)):
            issue("DUPLICATE_PROFILE_OPERATION_ORDER", "NormalizationProfile operations contain duplicate order values.", f"normalization_profiles.jsonl:{i}")
    rule_orders = defaultdict(set)
    for i, row in enumerate(rows.get("normalization_rules", []), 1):
        profile = row.get("profile_id")
        order = row.get("rule_order")
        where = f"normalization_rules.jsonl:{i}"
        if profile and order is not None:
            if order in rule_orders[profile]:
                issue("DUPLICATE_NORMALIZATION_RULE_ORDER", f"Duplicate rule_order={order} in profile {profile!r}.", where)
            rule_orders[profile].add(order)

    # Normalized output hash and character-map interval sanity.
    import hashlib
    for i, row in enumerate(rows.get("normalization_results", []), 1):
        where = f"normalization_results.jsonl:{i}"
        text_value = row.get("normalized_text")
        expected = row.get("output_text_sha256")
        if isinstance(text_value, str) and isinstance(expected, str):
            actual = hashlib.sha256(text_value.encode("utf-8")).hexdigest()
            if actual != expected:
                issue("NORMALIZATION_OUTPUT_HASH_MISMATCH", "output_text_sha256 does not match UTF-8 normalized_text bytes.", where)
        prev_in_end = prev_out_end = -1
        for j, span in enumerate(row.get("character_map") or []):
            if not isinstance(span, dict):
                continue
            ins, ine = span.get("input_start"), span.get("input_end")
            outs, oute = span.get("output_start"), span.get("output_end")
            if None not in (ins, ine, outs, oute):
                span_where = f"{where}.character_map[{j}]"
                if ine < ins or oute < outs:
                    issue("INVALID_CHARACTER_MAP_INTERVAL", "Character-map end offsets must be greater than or equal to start offsets.", span_where)
                if ins < prev_in_end or outs < prev_out_end:
                    issue("NON_MONOTONIC_CHARACTER_MAP", "Character-map half-open intervals must be ordered and non-overlapping.", span_where)
                if isinstance(text_value, str) and oute > len(text_value):
                    issue("CHARACTER_MAP_OUTPUT_OUT_OF_RANGE", "Character-map output_end exceeds normalized_text length.", span_where)
                prev_in_end, prev_out_end = ine, oute

def build_markdown(report: Dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# TangPoetry-RAG V1.1 V0.2 合同与跨文件完整性审计报告",
        "",
        f"- 生成时间（UTC）：{report['generated_at']}",
        f"- V1.0 输入目录：`{report['v1_data_dir']}`",
        f"- V1.1 输入目录：`{report['v1_1_data_dir']}`",
        f"- Schema 目录：`{report['schema_dir']}`",
        "",
        "## 一、审计摘要",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| V1.0 数据文件已加载 | {s['v1_0_files_loaded']} / {len(V10_FILES)} |",
        f"| V1.1 数据文件已加载 | {s['v1_1_files_loaded']} / {len(V11_FILES)} |",
        f"| V1.1 Schema 已检查 | {s['schemas_checked']} |",
        f"| V1.1 记录数 | {s['v1_1_records']} |",
        f"| 错误 | {s['errors']} |",
        f"| 警告 | {s['warnings']} |",
        f"| 信息提示 | {s['infos']} |",
        "",
        "## 二、各数据文件记录数",
        "",
        "| 数据对象 | 文件 | 记录数 | 状态 |",
        "|---|---|---:|---|",
    ]
    for logical, meta in V10_FILES.items():
        count = report["record_counts"].get(logical, 0)
        status = "已加载" if logical in report["loaded_v1_0"] else "缺失"
        lines.append(f"| V1.0 {logical} | `{meta[0]}` | {count} | {status} |")
    for logical, meta in V11_FILES.items():
        count = report["record_counts"].get(logical, 0)
        status = "已加载" if logical in report["loaded_v1_1"] else "尚未生成"
        lines.append(f"| V1.1 {logical} | `{meta[0]}` | {count} | {status} |")

    lines.extend(["", "## 三、问题明细", ""])
    if not report["issues"]:
        lines.append("未发现问题。")
    else:
        for severity in ("ERROR", "WARNING", "INFO"):
            selected = [x for x in report["issues"] if x["severity"] == severity]
            if not selected:
                continue
            lines.append(f"### {severity}（{len(selected)}）")
            lines.append("")
            for item in selected[:300]:
                loc = f" — `{item['location']}`" if item["location"] else ""
                lines.append(f"- **{item['code']}**：{item['message']}{loc}")
            if len(selected) > 300:
                lines.append(f"- 其余 {len(selected)-300} 条未在Markdown中展开，请查看JSON报告。")
            lines.append("")

    lines.extend([
        "## 四、解释边界",
        "",
        "- 本程序只读取V1.0与V1.1 JSONL，并写入独立审计报告，不修改输入数据。",
        "- V1.1数据文件尚未生成时，相关检查会标记为信息提示；不能据此宣称V1.1跨文件关系已通过。",
        "- 本程序检查Schema、业务语义与结构化引用，不裁决历史作者归属、作品身份或文献真伪。",
        "- `WorkCandidate` 仍是V1.0算法候选簇，不等同于已确认的`WorkEntity`。",
        "- 对正式迁移数据，建议使用`--require-all-v1-1-files`要求19个V1.1 JSONL文件全部存在。",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only V1.1 V0.2 schema, semantic, and cross-file contract audit."
    )
    parser.add_argument("--v1-data-dir", default="data/processed/v1")
    parser.add_argument("--v1-1-data-dir", default="data/processed/v1_1")
    parser.add_argument("--schema-dir", default="schemas/v1.1_v0.2")
    parser.add_argument("--out-dir", default="data/processed/v1_1_audit_v0.2")
    parser.add_argument(
        "--require-all-v1-1-files",
        action="store_true",
        help="Treat any missing V1.1 JSONL file as an error (use for formal datasets).",
    )
    args = parser.parse_args()

    v1_dir = Path(args.v1_data_dir)
    v11_dir = Path(args.v1_1_data_dir)
    schema_dir = Path(args.schema_dir)
    out_dir = Path(args.out_dir)

    audit = Audit()

    # Load V1.0 reference indexes. Keep only fields needed for referential checks.
    v10_keep = {
        "source_datasets": {"source_dataset_id"},
        "source_records": {"source_record_id", "source_dataset_id"},
        "source_occurrences": {"source_occurrence_id", "source_record_id"},
        "text_versions": {"text_version_id", "source_occurrence_id"},
        "work_candidates": {"candidate_work_id"},
    }
    for logical, (filename, id_field) in V10_FILES.items():
        rows, index = read_jsonl(
            v1_dir / filename,
            logical,
            id_field,
            audit,
            severity_if_missing="ERROR",
            keep_all_fields=False,
            keep_fields=v10_keep[logical],
        )
        audit.rows[logical] = rows
        audit.records[logical] = index
        if (v1_dir / filename).exists():
            audit.loaded_v10.add(logical)

    # Load V1.1 files and validate every available record against its schema.
    for logical, (filename, id_field, schema_filename) in V11_FILES.items():
        # Validate the schema package even before V1.1 JSONL data is generated.
        validator = load_schema(schema_dir / schema_filename, audit, logical)
        # Resolve V1.1 files using the canonical layered directory.
        relative_dirs = {
            "normalization_profiles": "normalization",
            "normalization_rules": "normalization",
            "normalization_results": "normalization",

            "text_segments": "segmentation",
            "segmentation_decisions": "segmentation",

            "candidate_decisions": "candidates",
            "candidate_memberships": "candidates",
            "candidate_relations": "candidates",

            "work_entities": "works",
            "work_versions": "works",
            "work_version_text_links": "works",
            "collection_memberships": "works",
            "work_relations": "works",

            "author_entities": "authors",
            "author_names": "authors",
            "author_name_entity_links": "authors",
            "attribution_assertions": "authors",

            "title_assertions": "titles",
            "evidence": "evidence",
        }

        relative_dir = relative_dirs.get(logical, "")
        canonical_path = (
            v11_dir / relative_dir / filename
            if relative_dir
            else v11_dir / filename
        )

        # Backward compatibility with the original flat layout.
        root_fallback = v11_dir / filename
        path = canonical_path if canonical_path.exists() else root_fallback
        if not path.exists():
            audit.missing_v11_files.append(filename)
            severity = "ERROR" if args.require_all_v1_1_files else "INFO"
            audit.add(
                severity,
                "V1_1_DATA_FILE_NOT_PRESENT",
                f"V1.1 data file has not been generated: {path}",
                str(path),
            )
            audit.rows[logical] = []
            # Do not register an empty index for an absent file: references to
            # that target must be reported as unverifiable, not dangling.
            continue

        rows, index = read_jsonl(
            path, logical, id_field, audit,
            severity_if_missing="ERROR",
            keep_all_fields=True,
        )
        audit.rows[logical] = rows
        audit.records[logical] = index
        audit.loaded_v11.add(logical)
        validate_rows_against_schema(logical, rows, validator, audit)

    # Cross-file references, cross-record consistency, and V0.2 business semantics.
    cross_check(audit)
    semantic_check(audit)

    errors = sum(1 for x in audit.issues if x["severity"] == "ERROR")
    warnings = sum(1 for x in audit.issues if x["severity"] == "WARNING")
    infos = sum(1 for x in audit.issues if x["severity"] == "INFO")
    v11_record_count = sum(len(audit.rows.get(k, [])) for k in V11_FILES)

    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    report = {
        "report_type": "TangPoetry-RAG V1.1 V0.2 Contract Audit",
        "report_version": "0.2",
        "generated_at": generated,
        "v1_data_dir": str(v1_dir),
        "v1_1_data_dir": str(v11_dir),
        "schema_dir": str(schema_dir),
        "loaded_v1_0": sorted(audit.loaded_v10),
        "loaded_v1_1": sorted(audit.loaded_v11),
        "missing_v1_1_files": audit.missing_v11_files,
        "record_counts": {
            k: len(audit.rows.get(k, []))
            for k in list(V10_FILES) + list(V11_FILES)
        },
        "summary": {
            "v1_0_files_loaded": len(audit.loaded_v10),
            "v1_1_files_loaded": len(audit.loaded_v11),
            "schemas_checked": audit.schema_checked,
            "schema_invalid_count": audit.schema_invalid,
            "v1_1_records": v11_record_count,
            "errors": errors,
            "warnings": warnings,
            "infos": infos,
            "status": "FAILED" if errors else (
                "PREFLIGHT_ONLY" if v11_record_count == 0 else "PASSED_WITH_WARNINGS"
                if warnings else "PASSED"
            ),
        },
        "issues": audit.issues,
        "issue_counts": dict(sorted(audit.counts.items())),
        "read_only": True,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"v1_1_contract_audit_v0_2_{stamp}.json"
    md_path = out_dir / f"v1_1_contract_audit_v0_2_{stamp}.md"

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(build_markdown(report), encoding="utf-8")

    print("TangPoetry-RAG V1.1 V0.2 contract audit completed.")
    print(f"V1.0 files loaded: {len(audit.loaded_v10)}/{len(V10_FILES)}")
    print(f"V1.1 files loaded: {len(audit.loaded_v11)}/{len(V11_FILES)}")
    print(f"V1.1 records checked: {v11_record_count}")
    print(f"V1.1 schemas checked: {audit.schema_checked}")
    print(f"Errors: {errors}")
    print(f"Warnings: {warnings}")
    print(f"Info: {infos}")
    print(f"Status: {report['summary']['status']}")
    print(f"Markdown report: {md_path.resolve()}")
    print(f"JSON report: {json_path.resolve()}")
    print("No V1.0 or V1.1 input JSONL files were modified.")

    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
