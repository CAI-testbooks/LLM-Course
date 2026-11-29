from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .io import sha256_file


def download(url: str, destination: Path, expected_sha256: str | None = None) -> dict:
    """Download public assets with TLS verification, atomic writes, and provenance."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        checksum = sha256_file(destination)
        if expected_sha256 and checksum != expected_sha256:
            raise ValueError(f"Cached checksum mismatch: {destination}")
        return {
            "url": url,
            "file": destination.name,
            "sha256": checksum,
            "bytes": destination.stat().st_size,
            "cached": True,
        }
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "Chinese-Medical-RAG-Coursework/0.1"
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with session.get(url, stream=True, timeout=(20, 30)) as response:
            response.raise_for_status()
            transferred, last_report = 0, time.monotonic()
            with partial.open("wb") as f:
                for block in response.iter_content(64 * 1024):
                    f.write(block)
                    transferred += len(block)
                    if time.monotonic() - last_report > 15:
                        print(
                            f"Downloading {destination.name}: {transferred / 1048576:.1f} MiB",
                            flush=True,
                        )
                        last_report = time.monotonic()
        checksum = sha256_file(partial)
        if expected_sha256 and checksum != expected_sha256:
            raise ValueError(f"Downloaded checksum mismatch: {destination}")
        os.replace(partial, destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return {
        "url": url,
        "file": destination.name,
        "sha256": checksum,
        "bytes": destination.stat().st_size,
        "cached": False,
    }


def download_ranges(
    url: str, destination: Path, size: int, expected_sha256: str, workers: int = 8
) -> dict:
    """Resume verified HTTP ranges for large public model weights."""
    if destination.exists():
        return download(url, destination, expected_sha256)
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_dir = destination.with_suffix(destination.suffix + ".parts")
    part_dir.mkdir(exist_ok=True)
    block_size = 4 * 1024 * 1024
    ranges = [
        (i, start, min(start + block_size, size) - 1)
        for i, start in enumerate(range(0, size, block_size))
    ]

    def fetch(item):
        i, start, end = item
        path = part_dir / f"{i:05d}"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        with requests.get(
            url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(20, 30)
        ) as response:
            response.raise_for_status()
            content_range = response.headers.get("Content-Range", "")
            if response.status_code != 206 or not content_range.startswith(f"bytes {start}-{end}/"):
                raise ValueError("Server did not honor the requested HTTP range")
            temp = path.with_suffix(".part")
            with temp.open("wb") as f:
                for block in response.iter_content(64 * 1024):
                    f.write(block)
            if temp.stat().st_size != end - start + 1:
                raise ValueError("Incomplete model range")
            os.replace(temp, path)
        return path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, item) for item in ranges]
        for finished, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f"Model ranges ready: {finished}/{len(ranges)}", flush=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with partial.open("wb") as out:
        for i, _, _ in ranges:
            with (part_dir / f"{i:05d}").open("rb") as chunk:
                for block in iter(lambda: chunk.read(1024 * 1024), b""):
                    out.write(block)
    checksum = sha256_file(partial)
    if checksum != expected_sha256:
        partial.unlink(missing_ok=True)
        raise ValueError("Assembled weights do not match the upstream LFS SHA256")
    os.replace(partial, destination)
    for i, _, _ in ranges:
        (part_dir / f"{i:05d}").unlink()
    part_dir.rmdir()
    return {
        "url": url,
        "file": destination.name,
        "sha256": checksum,
        "bytes": size,
        "cached": False,
        "transfer": "HTTP ranges; upstream SHA256 verified",
    }
