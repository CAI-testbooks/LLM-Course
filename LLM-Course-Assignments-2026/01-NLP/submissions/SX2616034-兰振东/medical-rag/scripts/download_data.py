from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

from medical_rag.download import download
from medical_rag.io import resolve_path, utc_now, write_json


CMED_REVISION = "85feb9278c3ae552c591205cbf3e828368c91f8f"
WHO_PAGES = [
    "hypertension",
    "diabetes",
    "healthy-diet",
    "physical-activity",
    "depression",
    "antimicrobial-resistance",
    "obesity-and-overweight",
    "hepatitis-b",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download pinned cMedQA2 assets and Chinese WHO fact sheets."
    )
    parser.add_argument("--revision", default=CMED_REVISION)
    parser.add_argument("--skip-who", action="store_true")
    args = parser.parse_args()
    names = [
        "question.zip",
        "answer.zip",
        "train_candidates.zip",
        "dev_candidates.zip",
        "test_candidates.zip",
        "README.md",
        "LICENSE",
    ]

    def fetch(name):
        url = f"https://raw.githubusercontent.com/zhangsheng93/cMedQA2/{args.revision}/{name}?download=true"
        return download(url, resolve_path(f"data/raw/cmedqa2/{name}"))

    records = list(ThreadPoolExecutor(4).map(fetch, names))
    who = []
    if not args.skip_who:

        def fetch_who(slug):
            url = f"https://www.who.int/zh/news-room/fact-sheets/detail/{slug}"
            try:
                record = download(url, resolve_path(f"data/raw/who/{slug}.html"))
                return {"slug": slug, **record, "status": "downloaded"}
            except Exception as error:
                return {
                    "slug": slug,
                    "url": url,
                    "status": "unavailable",
                    "error_type": type(error).__name__,
                }

        who = list(ThreadPoolExecutor(4).map(fetch_who, WHO_PAGES))
    write_json(
        "data/raw/source_manifest.json",
        {
            "source": "cMedQA2",
            "revision": args.revision,
            "downloaded_at": utc_now(),
            "files": records,
            "who": who,
            "source_home": "https://github.com/zhangsheng93/cMedQA2",
            "license_note": "README: non-commercial research; LICENSE: GPL-3.0. Raw/processed dataset is not redistributed with project code.",
        },
    )
    for record in records:
        print(f"{record['file']}: {record['bytes']:,} bytes; SHA256={record['sha256']}", flush=True)
    print("WHO pages:", {row["slug"]: row["status"] for row in who}, flush=True)


if __name__ == "__main__":
    main()
