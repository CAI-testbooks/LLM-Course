"""Build a clean source ZIP and optionally copy it into a course checkout."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from medical_rag.io import ROOT, sha256_file, utc_now, write_json


def deliverable_files():
    excluded = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "data", "indexes", "models", "logs", "work"}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT)
        if any(part in excluded or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.name in {".env", "predictions.jsonl", "prompts.jsonl"} or path.suffix in {".pyc", ".part", ".tmp", ".db", ".gguf", ".zip"}:
            continue
        yield path, relative


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ROOT.parent / "SX2616034-兰振东-01-NLP-代码.zip")
    parser.add_argument("--course-root", type=Path)
    args = parser.parse_args()
    destination = None
    if args.course_root:
        if not (args.course_root / ".git").exists():
            raise ValueError("Expected an existing course Git checkout")
        destination = args.course_root / "LLM-Course-Assignments-2026/01-NLP/submissions/SX2616034-兰振东/medical-rag"
        destination.mkdir(parents=True, exist_ok=True)
    files = list(deliverable_files())
    args.zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for source, relative in files:
            archive.write(source, (Path("medical-rag") / relative).as_posix())
            if destination:
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    with zipfile.ZipFile(args.zip) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP integrity check failed")
    write_json(args.zip.with_suffix(".manifest.json"), {"created_at": utc_now(), "archive": args.zip.name, "sha256": sha256_file(args.zip), "file_count": len(files), "contents": {relative.as_posix(): sha256_file(source) for source, relative in files}, "course_destination": str(destination) if destination else None, "excluded": "raw/processed data, full predictions, weights, indexes, caches, environment credentials"})
    print({"zip": str(args.zip), "files": len(files), "bytes": args.zip.stat().st_size, "course_destination": str(destination) if destination else None})


if __name__ == "__main__":
    main()
