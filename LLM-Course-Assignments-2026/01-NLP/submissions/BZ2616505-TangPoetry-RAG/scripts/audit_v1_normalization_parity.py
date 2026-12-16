import json
import hashlib
import sqlite3
import tempfile
import os
import unicodedata
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

ROOT = Path.cwd()
SOURCE = ROOT / "data/processed/v1/text_versions.jsonl"
REPORT_DIR = ROOT / "data/processed/v1_1/reports"

PROFILE_ID = "match_nfkc_remove_whitespace_punctuation_v1"
ALGORITHM_ID = "unicode_nfkc_strip_whitespace_punctuation"

EXPECTED_PROFILE = {
    "unicode_normalization": "NFKC",
    "whitespace_policy": "remove_all",
    "punctuation_policy": "remove_all",
    "script_conversion": "none",
    "variant_character_policy": "preserve",
    "algorithm_id": ALGORITHM_ID,
    "algorithm_version": "1.0.0"
}

def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in text
        if not ch.isspace()
        and not unicodedata.category(ch).startswith("P")
    )

def main():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    issues = []

    def issue(kind, line=None, detail=None):
        if len(issues) < 50:
            issues.append({
                "type": kind,
                "line": line,
                "detail": detail
            })

    fd, db_path = tempfile.mkstemp(
        prefix="m2_parity_",
        suffix=".sqlite3",
        dir=str(REPORT_DIR)
    )
    os.close(fd)

    conn = sqlite3.connect(db_path)

    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")

        conn.execute("""
            CREATE TABLE seen_ids (
                text_version_id TEXT PRIMARY KEY
            )
        """)

        conn.execute("""
            CREATE TABLE source_versions (
                text_version_id TEXT PRIMARY KEY,
                occurrence_id TEXT,
                expected_normalized_sha256 TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE normalized_versions (
                parent_text_version_id TEXT PRIMARY KEY,
                occurrence_id TEXT,
                actual_normalized_sha256 TEXT
            )
        """)

        conn.commit()

        print("Starting full TextVersion scan...")

        with SOURCE.open("r", encoding="utf-8-sig") as f:
            for line_no, raw in enumerate(f, 1):
                if not raw.strip():
                    continue

                counts["total_records"] += 1

                try:
                    row = json.loads(raw)
                except Exception as exc:
                    counts["invalid_json"] += 1
                    issue("INVALID_JSON", line_no, str(exc))
                    continue

                kind = row.get("version_kind")
                counts[f"kind:{kind}"] += 1

                version_id = row.get("text_version_id")

                if not isinstance(version_id, str) or not version_id:
                    counts["missing_text_version_id"] += 1
                    issue("MISSING_TEXT_VERSION_ID", line_no)
                    continue

                try:
                    conn.execute(
                        "INSERT INTO seen_ids VALUES (?)",
                        (version_id,)
                    )
                except sqlite3.IntegrityError:
                    counts["duplicate_text_version_id"] += 1
                    issue("DUPLICATE_TEXT_VERSION_ID", line_no, version_id)
                    continue

                text = row.get("text_content")

                if not isinstance(text, str):
                    counts["invalid_text_content"] += 1
                    issue("INVALID_TEXT_CONTENT", line_no)
                    continue

                try:
                    actual_hash = sha256(text)
                except UnicodeEncodeError as exc:
                    counts["invalid_unicode_text"] += 1
                    issue("INVALID_UNICODE_TEXT", line_no, str(exc))
                    continue

                if row.get("text_sha256") != actual_hash:
                    counts["text_hash_mismatch"] += 1
                    issue("TEXT_HASH_MISMATCH", line_no, version_id)

                occurrence_id = row.get("source_occurrence_id")

                if kind == "source_verbatim":

                    if row.get("is_source_verbatim") is not True:
                        counts["source_flag_mismatch"] += 1

                    if row.get("parent_text_version_id") is not None:
                        counts["source_parent_not_null"] += 1

                    expected_hash = sha256(normalize(text))

                    conn.execute(
                        """
                        INSERT INTO source_versions
                        VALUES (?, ?, ?)
                        """,
                        (version_id, occurrence_id, expected_hash)
                    )

                elif kind == "match_normalized":

                    if row.get("is_source_verbatim") is not False:
                        counts["normalized_flag_mismatch"] += 1

                    parent_id = row.get("parent_text_version_id")

                    if not parent_id:
                        counts["missing_parent_id"] += 1
                        issue("MISSING_PARENT_ID", line_no, version_id)
                        continue

                    profile_id = row.get("normalization_profile_id")

                    if profile_id != PROFILE_ID:
                        counts["legacy_profile_id_mismatch"] += 1

                    profile = row.get("normalization_profile")

                    if not isinstance(profile, dict):
                        counts["missing_profile_definition"] += 1
                    else:
                        for key, expected in EXPECTED_PROFILE.items():
                            if profile.get(key) != expected:
                                counts["profile_definition_mismatch"] += 1
                                issue(
                                    "PROFILE_DEFINITION_MISMATCH",
                                    line_no,
                                    key
                                )
                                break

                    try:
                        conn.execute(
                            """
                            INSERT INTO normalized_versions
                            VALUES (?, ?, ?)
                            """,
                            (parent_id, occurrence_id, actual_hash)
                        )
                    except sqlite3.IntegrityError:
                        counts["duplicate_normalized_parent"] += 1
                        issue("DUPLICATE_NORMALIZED_PARENT", line_no, parent_id)

                else:
                    counts["unknown_version_kind"] += 1
                    issue("UNKNOWN_VERSION_KIND", line_no, str(kind))

                if counts["total_records"] % 50000 == 0:
                    conn.commit()
                    print(
                        f"Processed {counts['total_records']:,} records..."
                    )

        conn.commit()

        # Cross-record validation
        source_count = conn.execute(
            "SELECT COUNT(*) FROM source_versions"
        ).fetchone()[0]

        normalized_count = conn.execute(
            "SELECT COUNT(*) FROM normalized_versions"
        ).fetchone()[0]

        paired = conn.execute("""
            SELECT COUNT(*)
            FROM source_versions s
            JOIN normalized_versions n
              ON n.parent_text_version_id = s.text_version_id
        """).fetchone()[0]

        missing_pairs = conn.execute("""
            SELECT COUNT(*)
            FROM source_versions s
            LEFT JOIN normalized_versions n
              ON n.parent_text_version_id = s.text_version_id
            WHERE n.parent_text_version_id IS NULL
        """).fetchone()[0]

        orphan_records = conn.execute("""
            SELECT COUNT(*)
            FROM normalized_versions n
            LEFT JOIN source_versions s
              ON s.text_version_id = n.parent_text_version_id
            WHERE s.text_version_id IS NULL
        """).fetchone()[0]

        occurrence_mismatches = conn.execute("""
            SELECT COUNT(*)
            FROM source_versions s
            JOIN normalized_versions n
              ON n.parent_text_version_id = s.text_version_id
            WHERE s.occurrence_id IS NOT n.occurrence_id
        """).fetchone()[0]

        output_mismatches = conn.execute("""
            SELECT COUNT(*)
            FROM source_versions s
            JOIN normalized_versions n
              ON n.parent_text_version_id = s.text_version_id
            WHERE s.expected_normalized_sha256
                  != n.actual_normalized_sha256
        """).fetchone()[0]

        counts["source_verbatim_records"] = source_count
        counts["match_normalized_records"] = normalized_count
        counts["paired_records"] = paired
        counts["missing_normalized_pair"] = missing_pairs
        counts["orphan_normalized_record"] = orphan_records
        counts["occurrence_link_mismatch"] = occurrence_mismatches
        counts["normalization_output_mismatch"] = output_mismatches

        error_keys = [
            "invalid_json",
            "missing_text_version_id",
            "duplicate_text_version_id",
            "invalid_text_content",
            "invalid_unicode_text",
            "text_hash_mismatch",
            "source_flag_mismatch",
            "source_parent_not_null",
            "normalized_flag_mismatch",
            "missing_parent_id",
            "legacy_profile_id_mismatch",
            "missing_profile_definition",
            "profile_definition_mismatch",
            "duplicate_normalized_parent",
            "unknown_version_kind",
            "missing_normalized_pair",
            "orphan_normalized_record",
            "occurrence_link_mismatch",
            "normalization_output_mismatch"
        ]

        error_count = sum(counts[k] for k in error_keys)

        report = {
            "project": "TangPoetry-RAG",
            "audit": "V1.0_Normalization_Parity",
            "audit_version": "1.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_file": str(SOURCE),
            "algorithm": {
                "unicode_normalization": "NFKC",
                "whitespace_policy": "remove_all",
                "punctuation_policy": "remove_all",
                "script_conversion": "none",
                "variant_character_policy": "preserve",
                "algorithm_id": ALGORITHM_ID,
                "python_unicode_database_version": unicodedata.unidata_version
            },
            "counts": dict(counts),
            "error_count": error_count,
            "status": "PASSED" if error_count == 0 else "FAILED",
            "issues": issues
        }

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = REPORT_DIR / f"m2_normalization_parity_{timestamp}.json"
        md_path = REPORT_DIR / f"m2_normalization_parity_{timestamp}.md"

        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        md = [
            "# M2.1 V1.0 Normalization Parity Audit",
            "",
            f"- Status: **{report['status']}**",
            f"- Total records: {counts['total_records']}",
            f"- Source verbatim: {source_count}",
            f"- Match normalized: {normalized_count}",
            f"- Paired records: {paired}",
            f"- Missing pairs: {missing_pairs}",
            f"- Orphan records: {orphan_records}",
            f"- Output mismatches: {output_mismatches}",
            f"- Hash mismatches: {counts['text_hash_mismatch']}",
            f"- Errors: {error_count}",
            "",
            "## Counts",
            "",
            "| Metric | Count |",
            "|---|---:|"
        ]

        for key, value in sorted(counts.items()):
            md.append(f"| {key} | {value} |")

        md.extend([
            "",
            "## Issue samples",
            "",
            "```json",
            json.dumps(issues, ensure_ascii=False, indent=2),
            "```",
            "",
            "V1.0 source data was not modified."
        ])

        md_path.write_text("\n".join(md), encoding="utf-8")

        print("\n" + "=" * 65)
        print("M2.1 NORMALIZATION PARITY AUDIT")
        print("=" * 65)
        print(f"Total records: {counts['total_records']:,}")
        print(f"Source verbatim: {source_count:,}")
        print(f"Match normalized: {normalized_count:,}")
        print(f"Paired records: {paired:,}")
        print(f"Missing pairs: {missing_pairs}")
        print(f"Orphan records: {orphan_records}")
        print(f"Output mismatches: {output_mismatches}")
        print(f"Hash mismatches: {counts['text_hash_mismatch']}")
        print(f"Errors: {error_count}")
        print(f"Status: {report['status']}")
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {md_path}")
        print("V1.0 source data was not modified.")
        print("=" * 65)

        if error_count:
            raise SystemExit(1)

    finally:
        conn.close()
        if os.path.exists(db_path):
            os.remove(db_path)

if __name__ == "__main__":
    main()
