#!/usr/bin/env python3
"""Build conservative work-candidate mappings for 江行無題一百首.

Run from the repository root:
    python scripts/build_jiangxing_wuti_work_candidates.py

The script groups records only when supplied normalized_text values match exactly.
It creates candidate mappings, not historically confirmed work identities.
It never selects a canonical author, corrects text, or modifies source data.
Python standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_VERSION = "1.0.0"

SOURCE_ORDER = [
    "B1_錢起_12000",
    "B1_錢珝_40000",
    "B2_錢起_239",
    "B2_錢珝_712",
]

SOURCE_CODES = {
    "B1_錢起_12000": "B1Q12000",
    "B1_錢珝_40000": "B1X40000",
    "B2_錢起_239": "B2Q239",
    "B2_錢珝_712": "B2X712",
}

SOURCE_FILES = {
    "B1_錢起_12000": "data/raw/chinese-poetry/全唐诗/poet.tang.12000.json",
    "B1_錢珝_40000": "data/raw/chinese-poetry/全唐诗/poet.tang.40000.json",
    "B2_錢起_239": "data/raw/chinese-poetry/御定全唐詩/json/239.json",
    "B2_錢珝_712": "data/raw/chinese-poetry/御定全唐詩/json/712.json",
}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key)) for key in fields})


def validate_input(data: dict[str, Any]) -> None:
    required = {
        "read_only", "work_title", "method", "warning", "sources",
        "shared_text_groups", "same_sequence_number_comparison",
        "pairwise_match_details",
    }
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"Input JSON is missing required keys: {missing}")

    if set(data["sources"]) != set(SOURCE_ORDER):
        raise ValueError(
            "Unexpected source IDs. Expected "
            + ", ".join(SOURCE_ORDER)
        )

    sequence_rows = data["same_sequence_number_comparison"]
    if len(sequence_rows) != 100:
        raise ValueError(
            f"Expected 100 sequence comparison rows; got {len(sequence_rows)}."
        )

    seen_sequences: set[int] = set()
    for row in sequence_rows:
        sequence_no = int(row["sequence_no"])
        if sequence_no in seen_sequences:
            raise ValueError(f"Duplicate sequence number: {sequence_no}")
        seen_sequences.add(sequence_no)
        if set(row["sources"]) != set(SOURCE_ORDER):
            raise ValueError(
                f"Sequence {sequence_no} does not contain all four sources."
            )
        for source_id in SOURCE_ORDER:
            record = row["sources"][source_id]
            for field in ("author", "title", "text", "normalized_text"):
                if not record.get(field):
                    raise ValueError(
                        f"Missing {field}: {source_id}, sequence {sequence_no}"
                    )

    if seen_sequences != set(range(1, 101)):
        raise ValueError("Sequence numbers must be exactly 1 through 100.")

    for source_id in SOURCE_ORDER:
        count = int(data["sources"][source_id].get("record_count", -1))
        if count != 100:
            raise ValueError(f"{source_id}: expected 100 records; got {count}.")


def build_records(data: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in sorted(
        data["same_sequence_number_comparison"],
        key=lambda item: int(item["sequence_no"]),
    ):
        sequence_no = int(row["sequence_no"])
        for source_id in SOURCE_ORDER:
            item = row["sources"][source_id]
            raw_text = str(item["text"])
            normalized_text = str(item["normalized_text"])
            records.append({
                "source_record_id": (
                    f"SRC-{SOURCE_CODES[source_id]}-{sequence_no:03d}"
                ),
                "source_id": source_id,
                "source_file": SOURCE_FILES[source_id],
                "author_as_recorded": item["author"],
                "title_as_recorded": item["title"],
                "sequence_no": sequence_no,
                "raw_text": raw_text,
                "raw_form_id": "RAW-" + sha256_text(raw_text)[:16].upper(),
                "normalized_text": normalized_text,
                "normalized_text_sha256": sha256_text(normalized_text),
            })

    ids = [record["source_record_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Source record IDs are not unique.")
    if len(records) != 400:
        raise ValueError(f"Expected 400 source records; got {len(records)}.")
    return records


def build_candidates(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["normalized_text"]].append(record)

    candidates: list[dict[str, Any]] = []
    record_map: dict[str, dict[str, Any]] = {}

    for normalized_text, group_records in grouped.items():
        group_records.sort(key=lambda r: (
            SOURCE_ORDER.index(r["source_id"]), r["sequence_no"]
        ))
        source_ids = sorted(
            {r["source_id"] for r in group_records},
            key=SOURCE_ORDER.index,
        )
        authors = sorted({r["author_as_recorded"] for r in group_records})
        sequence_numbers = sorted({r["sequence_no"] for r in group_records})
        titles = sorted({r["title_as_recorded"] for r in group_records})
        raw_forms = sorted({r["raw_text"] for r in group_records})
        source_sequence_map = [
            {
                "source_id": sid,
                "sequence_numbers": sorted({
                    r["sequence_no"] for r in group_records
                    if r["source_id"] == sid
                }),
            }
            for sid in source_ids
        ]

        author_conflict = len(authors) > 1
        sequence_mismatch = len(sequence_numbers) > 1
        shared = len(source_ids) > 1
        flags = []
        if author_conflict:
            flags.append("AUTHOR_METADATA_CONFLICT")
        if sequence_mismatch:
            flags.append("CROSS_SEQUENCE_ALIGNMENT")
        if not shared:
            flags.append("SINGLE_SOURCE_ONLY")
        if shared:
            flags.append("EXACT_TEXT_MATCH_REQUIRES_HISTORICAL_VERIFICATION")

        priority = (
            "HIGH" if author_conflict or sequence_mismatch
            else "MEDIUM" if not shared
            else "LOW"
        )
        candidate_id = "WKC-" + sha256_text(normalized_text)[:16].upper()

        candidate = {
            "candidate_work_id": candidate_id,
            "candidate_status": "UNVERIFIED_CANDIDATE_NOT_HISTORICALLY_CONFIRMED",
            "candidate_basis": (
                "EXACT_NORMALIZED_TEXT_MATCH" if shared
                else "SINGLE_SOURCE_ONLY"
            ),
            "automatic_candidate_grouping": True,
            "historical_identity_confirmed": False,
            "canonical_author": None,
            "source_record_count": len(group_records),
            "distinct_source_count": len(source_ids),
            "source_ids": source_ids,
            "source_files": sorted({r["source_file"] for r in group_records}),
            "authors_as_recorded": authors,
            "author_metadata_conflict": author_conflict,
            "sequence_numbers_differ": sequence_mismatch,
            "sequence_numbers_present": sequence_numbers,
            "source_sequence_map": source_sequence_map,
            "title_variants_as_recorded": titles,
            "raw_form_count": len(raw_forms),
            "raw_forms": raw_forms,
            "normalized_text": normalized_text,
            "normalized_text_sha256": sha256_text(normalized_text),
            "review_priority": priority,
            "review_status": "UNREVIEWED",
            "review_flags": flags,
            "source_records": group_records,
        }
        candidates.append(candidate)

        for record in group_records:
            mapped = dict(record)
            mapped.update({
                "candidate_work_id": candidate_id,
                "is_shared_exact_text_candidate": shared,
                "author_metadata_conflict_in_candidate": author_conflict,
                "sequence_mismatch_in_candidate": sequence_mismatch,
                "review_priority": priority,
                "review_flags": flags,
            })
            record_map[record["source_record_id"]] = mapped

    candidates.sort(key=lambda c: (
        -c["source_record_count"], c["candidate_work_id"]
    ))
    return candidates, record_map


def records_with_candidate_ids(
    record_map: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    return sorted(
        record_map.values(),
        key=lambda r: (SOURCE_ORDER.index(r["source_id"]), r["sequence_no"]),
    )


def build_pairwise_edges(
    data: dict[str, Any],
    record_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    edges = []
    filename_to_source = {
        path.split("/")[-1]: source_id
        for source_id, path in SOURCE_FILES.items()
    }
    for pair_key in sorted(data["pairwise_match_details"]):
        for item in data["pairwise_match_details"][pair_key]:
            left_sid = filename_to_source[item["left_source"]]
            right_sid = filename_to_source[item["right_source"]]
            left_seq = int(item["left_sequence_no"])
            right_seq = int(item["right_sequence_no"])
            left_id = f"SRC-{SOURCE_CODES[left_sid]}-{left_seq:03d}"
            right_id = f"SRC-{SOURCE_CODES[right_sid]}-{right_seq:03d}"
            left_record = record_map[left_id]
            right_record = record_map[right_id]
            if left_record["candidate_work_id"] != right_record["candidate_work_id"]:
                raise ValueError(
                    f"Pairwise edge does not resolve to one candidate: {pair_key}"
                )
            edges.append({
                "candidate_work_id": left_record["candidate_work_id"],
                "left_source_record_id": left_id,
                "right_source_record_id": right_id,
                "left_source_id": left_sid,
                "right_source_id": right_sid,
                "left_sequence_no": left_seq,
                "right_sequence_no": right_seq,
                "same_sequence_number": bool(item["same_sequence_number"]),
                "same_author_metadata": bool(item["same_author_metadata"]),
                "left_author_as_recorded": item["left_author"],
                "right_author_as_recorded": item["right_author"],
                "left_title_as_recorded": item["left_title"],
                "right_title_as_recorded": item["right_title"],
                "normalized_text": item["normalized_text"],
                "left_raw_text": item["left_text"],
                "right_raw_text": item["right_text"],
            })

    edge_keys = {
        (e["left_source_record_id"], e["right_source_record_id"])
        for e in edges
    }
    if len(edge_keys) != len(edges):
        raise ValueError("Duplicate pairwise match edges found.")
    return edges


def build_review_queue(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for c in candidates:
        rows.append({
            "candidate_work_id": c["candidate_work_id"],
            "review_priority": c["review_priority"],
            "review_status": c["review_status"],
            "candidate_basis": c["candidate_basis"],
            "source_record_count": c["source_record_count"],
            "distinct_source_count": c["distinct_source_count"],
            "authors_as_recorded": c["authors_as_recorded"],
            "author_metadata_conflict": c["author_metadata_conflict"],
            "sequence_numbers_differ": c["sequence_numbers_differ"],
            "source_sequence_map": c["source_sequence_map"],
            "title_variants_as_recorded": c["title_variants_as_recorded"],
            "review_flags": c["review_flags"],
            "normalized_text": c["normalized_text"],
            "review_instruction": (
                "Compare source records and consult bibliographic evidence. "
                "Do not infer the historically correct author from text matching alone."
            ),
        })
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    rows.sort(key=lambda r: (order[r["review_priority"]], r["candidate_work_id"]))
    return rows


def build_report(
    data: dict[str, Any],
    input_sha256: str,
    records: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    shared: list[dict[str, Any]],
    conflicts: list[dict[str, Any]],
    cross_sequence: list[dict[str, Any]],
    unmatched: list[dict[str, Any]],
    review_queue: list[dict[str, Any]],
) -> str:
    group_sizes = Counter(c["distinct_source_count"] for c in candidates)
    pair_same = sum(e["same_sequence_number"] for e in edges)
    pair_cross = len(edges) - pair_same
    four_source_cross = sum(
        c["distinct_source_count"] == 4 and c["sequence_numbers_differ"]
        for c in candidates
    )
    priorities = Counter(r["review_priority"] for r in review_queue)

    lines = [
        "# 《江行无题一百首》四来源作品候选映射报告",
        "",
        f"- 脚本版本：{SCRIPT_VERSION}",
        "- 输入文件：data/processed/jiangxing_wuti_four_source_comparison.json",
        f"- 输入 SHA-256：{input_sha256}",
        f"- 原始分析方法：{data['method']}",
        "",
        "## 一、总体统计",
        "",
        "| 指标 | 数量 |",
        "|---|---:|",
        f"| 来源数 | {len(data['sources'])} |",
        f"| 来源记录数 | {len(records)} |",
        f"| 候选作品实体数 | {len(candidates)} |",
        f"| 多来源精确正文匹配组 | {len(shared)} |",
        f"| 单来源未匹配候选 | {len(unmatched)} |",
        f"| 作者元数据冲突组 | {len(conflicts)} |",
        f"| 跨序号匹配组 | {len(cross_sequence)} |",
        f"| 四来源均出现且跨序号 | {four_source_cross} |",
        f"| 两两精确匹配边 | {len(edges)} |",
        f"| 两两匹配中同序号 | {pair_same} |",
        f"| 两两匹配中跨序号 | {pair_cross} |",
        "",
        "## 二、候选实体涉及来源数分布",
        "",
        "| 来源数 | 候选实体数 |",
        "|---:|---:|",
        f"| 1 | {group_sizes[1]} |",
        f"| 2 | {group_sizes[2]} |",
        f"| 3 | {group_sizes[3]} |",
        f"| 4 | {group_sizes[4]} |",
        "",
        "## 三、人工复核优先级",
        "",
        "| 优先级 | 候选实体数 | 说明 |",
        "|---|---:|---|",
        f"| HIGH | {priorities['HIGH']} | 作者字段冲突或跨序号对应 |",
        f"| MEDIUM | {priorities['MEDIUM']} | 仅在一个来源中出现，尚无跨来源精确匹配 |",
        f"| LOW | {priorities['LOW']} | 多来源精确匹配且作者字段、序号一致，仍需保留来源证据 |",
        "",
        "## 四、识别与保留原则",
        "",
        "1. 候选ID由规范化正文计算SHA-256前缀生成；相同规范化正文得到相同候选ID。",
        "2. 候选ID只表示本次数据范围内的精确文本分组，不表示历史作品身份已确认。",
        "3. 不生成或推断规范作者；canonical_author 固定为空值。",
        "4. 每条来源记录保留来源ID、文件、原始作者、原始题名、序号和原始正文。",
        "5. 单来源记录单独建立候选实体，不因缺少匹配而删除。",
        "6. 不做模糊匹配、简繁转换、异体字替换、作者纠正或正文校勘。",
        "7. 所有输出均为派生审计文件；输入JSON和原始诗歌数据不会被修改。",
        "",
        "## 五、解释限制",
        "",
        data["warning"],
        "",
        "作者元数据冲突不等于已经证明某一来源的作者归属错误；跨序号匹配不等于已经确定历史编次；单来源未匹配也不等于其为独立作品。",
        "",
        "## 六、输出文件",
        "",
        "- work_candidates.json / work_candidates.csv：候选作品实体。",
        "- source_record_mappings.json / source_record_mappings.csv：400条来源记录与候选ID映射。",
        "- exact_text_clusters.json：多来源精确文本簇。",
        "- author_attribution_conflicts.json / .csv：作者字段冲突候选。",
        "- cross_sequence_alignments.json / .csv：跨序号匹配候选。",
        "- unmatched_records.json / .csv：单来源未匹配候选。",
        "- pairwise_exact_match_edges.json / .csv：两两精确匹配边。",
        "- review_queue.json / review_queue.csv：人工复核队列。",
        "- build_report.md：本报告。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Build conservative work-candidate mappings for 江行無題一百首."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "data/processed/jiangxing_wuti_four_source_comparison.json",
        help="Path to the four-source comparison JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "data/processed/jiangxing_wuti_work_candidates",
        help="Directory for derived candidate mappings and review files.",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input comparison JSON not found: {input_path}")

    input_bytes = input_path.read_bytes()
    input_sha256 = hashlib.sha256(input_bytes).hexdigest()
    data = json.loads(input_bytes.decode("utf-8-sig"))
    validate_input(data)

    records = build_records(data)
    candidates, record_map = build_candidates(records)
    edges = build_pairwise_edges(data, record_map)

    shared = [c for c in candidates if c["distinct_source_count"] > 1]
    conflicts = [c for c in candidates if c["author_metadata_conflict"]]
    cross_sequence = [c for c in candidates if c["sequence_numbers_differ"]]
    unmatched = [c for c in candidates if c["distinct_source_count"] == 1]
    review_queue = build_review_queue(candidates)

    # Cross-check the reconstructed exact-text clusters against the input report.
    if len(shared) != len(data["shared_text_groups"]):
        raise ValueError(
            "Shared cluster count mismatch: "
            f"{len(shared)} reconstructed vs {len(data['shared_text_groups'])} in input."
        )
    input_shared_texts = {
        group["normalized_text"] for group in data["shared_text_groups"]
    }
    output_shared_texts = {c["normalized_text"] for c in shared}
    if input_shared_texts != output_shared_texts:
        raise ValueError("Reconstructed shared clusters differ from the input report.")

    expected = {
        "records": 400,
        "candidates": 205,
        "shared": 134,
        "unmatched": 71,
        "author_conflicts": 73,
        "cross_sequence": 38,
        "pairwise_edges": 282,
    }
    actual = {
        "records": len(records),
        "candidates": len(candidates),
        "shared": len(shared),
        "unmatched": len(unmatched),
        "author_conflicts": len(conflicts),
        "cross_sequence": len(cross_sequence),
        "pairwise_edges": len(edges),
    }
    if actual != expected:
        raise ValueError(f"Audit count validation failed. Expected {expected}; got {actual}.")

    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(output_dir / "work_candidates.json", candidates)
    write_json(
        output_dir / "source_record_mappings.json",
        records_with_candidate_ids(record_map),
    )
    write_json(output_dir / "exact_text_clusters.json", shared)
    write_json(output_dir / "author_attribution_conflicts.json", conflicts)
    write_json(output_dir / "cross_sequence_alignments.json", cross_sequence)
    write_json(output_dir / "unmatched_records.json", unmatched)
    write_json(output_dir / "pairwise_exact_match_edges.json", edges)
    write_json(output_dir / "review_queue.json", review_queue)

    write_csv(
        output_dir / "work_candidates.csv",
        candidates,
        [
            "candidate_work_id", "candidate_status", "candidate_basis",
            "source_record_count", "distinct_source_count", "source_ids",
            "source_files", "authors_as_recorded", "author_metadata_conflict",
            "sequence_numbers_differ", "sequence_numbers_present",
            "source_sequence_map", "title_variants_as_recorded",
            "raw_form_count", "review_priority", "review_flags", "normalized_text",
        ],
    )
    write_csv(
        output_dir / "source_record_mappings.csv",
        records_with_candidate_ids(record_map),
        [
            "source_record_id", "candidate_work_id", "raw_form_id", "source_id",
            "source_file", "author_as_recorded", "title_as_recorded",
            "sequence_no", "raw_text", "normalized_text",
            "normalized_text_sha256", "is_shared_exact_text_candidate",
            "author_metadata_conflict_in_candidate",
            "sequence_mismatch_in_candidate", "review_priority", "review_flags",
        ],
    )
    write_csv(
        output_dir / "author_attribution_conflicts.csv",
        conflicts,
        [
            "candidate_work_id", "source_record_count", "source_ids",
            "authors_as_recorded", "sequence_numbers_differ",
            "source_sequence_map", "title_variants_as_recorded",
            "normalized_text", "review_priority",
        ],
    )
    write_csv(
        output_dir / "cross_sequence_alignments.csv",
        cross_sequence,
        [
            "candidate_work_id", "source_record_count", "source_ids",
            "authors_as_recorded", "sequence_numbers_present",
            "source_sequence_map", "normalized_text", "review_priority",
        ],
    )
    write_csv(
        output_dir / "unmatched_records.csv",
        unmatched,
        [
            "candidate_work_id", "source_ids", "source_files",
            "authors_as_recorded", "title_variants_as_recorded",
            "sequence_numbers_present", "normalized_text", "review_priority",
        ],
    )
    write_csv(
        output_dir / "pairwise_exact_match_edges.csv",
        edges,
        [
            "candidate_work_id", "left_source_record_id", "right_source_record_id",
            "left_source_id", "right_source_id", "left_sequence_no",
            "right_sequence_no", "same_sequence_number", "same_author_metadata",
            "left_author_as_recorded", "right_author_as_recorded",
            "left_title_as_recorded", "right_title_as_recorded",
            "normalized_text", "left_raw_text", "right_raw_text",
        ],
    )
    write_csv(
        output_dir / "review_queue.csv",
        review_queue,
        [
            "candidate_work_id", "review_priority", "review_status",
            "candidate_basis", "source_record_count", "distinct_source_count",
            "authors_as_recorded", "author_metadata_conflict",
            "sequence_numbers_differ", "source_sequence_map",
            "title_variants_as_recorded", "review_flags",
            "normalized_text", "review_instruction",
        ],
    )

    report = build_report(
        data, input_sha256, records, candidates, edges, shared,
        conflicts, cross_sequence, unmatched, review_queue,
    )
    (output_dir / "build_report.md").write_text(
        report, encoding="utf-8", newline="\n"
    )

    cross_edges = sum(not edge["same_sequence_number"] for edge in edges)
    priorities = Counter(row["review_priority"] for row in review_queue)
    print("江行無題一百首作品候选映射构建完成（只读）。")
    print(f"Source records: {len(records):,}")
    print(f"Candidate work entities: {len(candidates):,}")
    print(f"Shared exact-text clusters: {len(shared):,}")
    print(f"Single-source unmatched candidates: {len(unmatched):,}")
    print(f"Author metadata conflict groups: {len(conflicts):,}")
    print(f"Cross-sequence alignment groups: {len(cross_sequence):,}")
    print(f"Pairwise exact-match edges: {len(edges):,}")
    print(f"Cross-sequence pairwise edges: {cross_edges:,}")
    print(
        "Review queue priorities: "
        f"HIGH={priorities['HIGH']}, "
        f"MEDIUM={priorities['MEDIUM']}, "
        f"LOW={priorities['LOW']}"
    )
    print(f"Output directory: {output_dir}")
    print("Input JSON and original source records were not modified.")


if __name__ == "__main__":
    main()
