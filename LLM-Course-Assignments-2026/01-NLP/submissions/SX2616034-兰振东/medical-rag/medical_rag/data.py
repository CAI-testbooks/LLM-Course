from __future__ import annotations

import csv
import io
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path

from .io import digest, resolve_path, sha256_file, utc_now, write_json, write_jsonl
from .text import clean_line


def anonymize(text: str) -> str:
    text = clean_line(text)
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[手机号已移除]", text)
    text = re.sub(r"(?<!\d)\d{17}[\dXx](?!\d)", "[证件号已移除]", text)
    return re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", "[邮箱已移除]", text)


def read_zipped_csv(path: Path):
    with zipfile.ZipFile(path) as archive:
        names = [
            name
            for name in archive.namelist()
            if not name.startswith("__MACOSX/") and name.endswith((".csv", ".txt"))
        ]
        if len(names) != 1:
            raise ValueError(f"Expected one CSV file in {path}")
        with archive.open(names[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            for row in reader:
                yield {**row, "_source_line": reader.line_num, "_source_file": names[0]}


def read_candidates(path: Path) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for row in read_zipped_csv(path):
        group = groups.setdefault(
            row["question_id"], {"candidate_answer_ids": [], "gold_answer_ids": []}
        )
        group["candidate_answer_ids"].append(row["ans_id"])
        if row["label"] == "1":
            group["gold_answer_ids"].append(row["ans_id"])
    return groups


def answer_document(answer: dict, revision: str) -> dict:
    aid = answer["ans_id"]
    return {
        "document_id": f"cmed-answer-{aid}",
        "title": f"cMedQA2 匿名回答 {aid}",
        "article": f"回答{aid}",
        "text": answer["content"],
        "answer_id": aid,
        "source_question_id": answer["question_id"],
        "source_path": "answer.zip/answer.csv",
        "source_type": "cmedqa2",
        "source_line_start": answer["_source_line"],
        "source_line_end": answer["_source_line"],
        "url": f"https://github.com/zhangsheng93/cMedQA2/blob/{revision}/answer.zip",
        "source_locator": f"answer.csv: CSV row {answer['_source_line']}; ans_id={aid}",
        "revision": revision,
        "publish_date": "",
        "jurisdiction": "医疗知识",
        "category": "匿名社区医疗问答",
        "text_sha256": digest(answer["content"]),
        "lines": [
            {"line": answer["_source_line"], "text": answer["content"], "section": f"回答{aid}"}
        ],
        "authority_note": "Historical community answer; not a verified clinical guideline or personalized medical instruction.",
    }


def parse_who(path: Path, slug: str, url: str) -> dict:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
    body = soup.select_one(".sf-detail-body-wrapper")
    if body is None:
        raise ValueError(f"WHO article body not found: {slug}")
    title_node = soup.select_one("h1")
    title = title_node.get_text(" ", strip=True) if title_node else slug
    lines, section = [], "概述"
    for node in body.find_all(["h2", "h3", "p", "ul", "ol"]):
        if node.find_parent(["ul", "ol"]) is not None:
            continue
        text = clean_line(node.get_text(" ", strip=True))
        if not text:
            continue
        if node.name in {"h2", "h3"}:
            section = text
            continue
        lines.append({"line": len(lines) + 1, "text": text, "section": section})
    if not lines:
        raise ValueError(f"Empty WHO article: {slug}")
    date = soup.select_one("time")
    date_text = date.get("datetime", date.get_text(" ", strip=True)) if date else ""
    return {
        "document_id": f"who-{slug}",
        "title": f"WHO · {title}",
        "text": "\n".join(line["text"] for line in lines),
        "lines": lines,
        "url": url,
        "official_url": url,
        "source_type": "who",
        "source_path": f"who/{slug}.html",
        "source_locator": "WHO page snapshot; paragraph positions are extractor positions, not webpage line numbers.",
        "publish_date": date_text,
        "revision": sha256_file(path),
        "jurisdiction": "公共卫生",
        "category": "WHO中文事实清单",
        "text_sha256": digest("\n".join(line["text"] for line in lines)),
        "authority_note": "WHO fact sheet; general health knowledge, not individual clinical assessment.",
    }


def chunk_document(doc: dict, max_chars: int = 420, overlap: int = 60) -> list[dict]:
    if max_chars < 100 or overlap < 0 or overlap >= max_chars:
        raise ValueError("Require max_chars >= 100 and 0 <= overlap < max_chars")
    groups: list[tuple[str, list[dict]]] = []
    for line in doc["lines"]:
        section = line.get("section", doc.get("article", "正文"))
        if not groups or groups[-1][0] != section:
            groups.append((section, []))
        groups[-1][1].append(line)
    chunks = []
    for section, lines in groups:
        text = "\n".join(line["text"] for line in lines)
        intervals, offset = [], 0
        for line in lines:
            intervals.append((offset, offset + len(line["text"]), line["line"]))
            offset += len(line["text"]) + 1
        for start in range(0, len(text), max_chars - overlap):
            end = min(start + max_chars, len(text))
            numbers = [line for left, right, line in intervals if right > start and left < end]
            if not numbers:
                continue
            chunks.append(
                {
                    **{key: value for key, value in doc.items() if key not in {"lines", "text"}},
                    "chunk_id": f"{doc['document_id']}:{section}:{start}",
                    "article": section,
                    "text": text[start:end],
                    "source_line_start": min(numbers),
                    "source_line_end": max(numbers),
                }
            )
            if end == len(text):
                break
    return chunks


def run_prepare(
    train_pairs: int = 6000,
    dev_size: int = 64,
    test_size: int = 128,
    max_chars: int = 420,
    overlap: int = 60,
    seed: int = 42,
) -> dict:
    source = json.loads(resolve_path("data/raw/source_manifest.json").read_text(encoding="utf-8"))
    folder = resolve_path("data/raw/cmedqa2")
    for record in source["files"]:
        if sha256_file(folder / record["file"]) != record["sha256"]:
            raise ValueError(f"Raw source checksum mismatch: {record['file']}")
    questions = {
        row["question_id"]: anonymize(row["content"])
        for row in read_zipped_csv(folder / "question.zip")
    }
    answers = {
        row["ans_id"]: {**row, "content": anonymize(row["content"])}
        for row in read_zipped_csv(folder / "answer.zip")
    }
    dev_all, test_all = (
        read_candidates(folder / "dev_candidates.zip"),
        read_candidates(folder / "test_candidates.zip"),
    )
    official_train_ids = {
        row["question_id"] for row in read_zipped_csv(folder / "train_candidates.zip")
    }
    held_out = set(dev_all) | set(test_all)
    if set(dev_all) & set(test_all) or official_train_ids & held_out:
        raise ValueError("Official train/dev/test question overlap")
    counts = Counter()
    rng = random.Random(seed)
    train_ids = sorted(
        aid for aid, answer in answers.items() if answer["question_id"] in official_train_ids
    )
    rng.shuffle(train_ids)
    train, seen = [], set()
    for aid in train_ids:
        answer = answers[aid]
        question = questions.get(answer["question_id"], "")
        key = digest(question + "\n" + answer["content"])
        if len(question) < 5 or len(answer["content"]) < 12:
            counts["short_empty_qa_removed"] += 1
            continue
        if key in seen:
            counts["duplicate_qa_removed"] += 1
            continue
        seen.add(key)
        train.append(
            {
                "id": f"cmed-train-{aid}",
                "question_id": answer["question_id"],
                "answer_id": aid,
                "question": question,
                "answer": answer["content"],
            }
        )
        if len(train) >= train_pairs:
            break
    if len(train) < 5000:
        raise ValueError(
            f"Only {len(train)} distinct cleaned QA pairs. At least 5000 are required."
        )
    selected = {}
    for split, groups, size in [("dev", dev_all, dev_size), ("test", test_all, test_size)]:
        identifiers = sorted(groups)
        random.Random(seed + (1 if split == "dev" else 2)).shuffle(identifiers)
        rows = []
        for qid in identifiers[:size]:
            item = groups[qid]
            if not item["gold_answer_ids"] or any(
                aid not in answers for aid in item["candidate_answer_ids"]
            ):
                raise ValueError("Incomplete official cMedQA2 candidate pool")
            rows.append(
                {
                    "id": f"cmed-{split}-{qid}",
                    "question_id": qid,
                    "question": questions[qid],
                    **item,
                    "gold_document_ids": [f"cmed-answer-{aid}" for aid in item["gold_answer_ids"]],
                    "split": split,
                    "task": "answer_selection",
                }
            )
        selected[split] = rows
        write_jsonl(f"data/processed/cmedqa2_{split}.jsonl", rows)
    selected_answer_ids = {row["answer_id"] for row in train}
    for rows in selected.values():
        selected_answer_ids.update(aid for row in rows for aid in row["candidate_answer_ids"])
    documents = [
        answer_document(answers[aid], source["revision"])
        for aid in sorted(selected_answer_ids, key=int)
    ]
    for item in source.get("who", []):
        if item["status"] == "downloaded":
            documents.append(
                parse_who(
                    resolve_path(f"data/raw/who/{item['slug']}.html"), item["slug"], item["url"]
                )
            )
    write_jsonl("data/processed/train_qa.jsonl", train)
    write_jsonl("data/processed/documents.jsonl", documents)
    chunk_count = write_jsonl(
        "data/processed/chunks.jsonl",
        (chunk for doc in documents for chunk in chunk_document(doc, max_chars, overlap)),
    )
    summary = {
        "prepared_at": utc_now(),
        "source": "cMedQA2 + WHO Chinese fact sheets",
        "revision": source["revision"],
        "seed": seed,
        "source_question_count": len(questions),
        "source_answer_count": len(answers),
        "official_split_sizes": {
            "train_questions": len(official_train_ids),
            "dev_questions": len(dev_all),
            "test_questions": len(test_all),
        },
        "question_records_outside_official_splits": len(
            set(questions) - held_out - official_train_ids
        ),
        "readme_declared_questions": 108000,
        "readme_declared_answers": 203569,
        "clean_train_qa_pairs": len(train),
        "train_unique_questions": len({row["question_id"] for row in train}),
        "dev_eval_questions": len(selected["dev"]),
        "test_eval_questions": len(selected["test"]),
        "document_count": len(documents),
        "chunk_count": chunk_count,
        "who_documents": sum(doc["source_type"] == "who" for doc in documents),
        "max_chunk_chars": max_chars,
        "overlap_chars": overlap,
        "cleaning_counts": dict(counts),
        "documents_sha256": sha256_file(resolve_path("data/processed/documents.jsonl")),
        "chunks_sha256": sha256_file(resolve_path("data/processed/chunks.jsonl")),
        "train_qa_sha256": sha256_file(resolve_path("data/processed/train_qa.jsonl")),
        "dev_sha256": sha256_file(resolve_path("data/processed/cmedqa2_dev.jsonl")),
        "test_sha256": sha256_file(resolve_path("data/processed/cmedqa2_test.jsonl")),
        "held_out_question_texts_used_for_indexing": False,
        "candidate_answer_documents_in_index": True,
        "task_boundary": "Official answer selection requires positive and negative answer documents in the search corpus. Held-out questions and labels are not embedding-training examples. Candidate answer IDs/text duplicates are retained to preserve the original candidate task.",
        "privacy_note": "Upstream declares anonymization. Additional regex redaction is not a complete de-identification audit.",
    }
    write_json("artifacts/data_manifest.json", summary)
    write_json(
        "benchmarks/cmedqa2_split_ids.json",
        {split: [row["question_id"] for row in rows] for split, rows in selected.items()},
    )
    return summary
