"""Download fixed Huatuo-26M source files with resumable ranges and SHA-256 checks."""
import hashlib
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import getproxies

from corpus import CACHE

FOLDER = CACHE / "library"
HUATUO = {
    "graph": ("huatuo_knowledge_graph_qa", "b01fb013d5595abe18c97408dd2fc939e4f7ea3f", {
        "train": (148347165, "7716b46897e2dbef177af91670b2afd1d4989582bc237465a7fc574cc8269c1f"),
        "validation": (321211, "fd5920e32f7343a31e2501b49b3e4061f703b6fb537e54881905a0a7b5bf8c39"),
        "test": (174081, "56d4dc9f0fdf5dd43ee652ea6bd1567d698cf2a9d7b288f00e203a18e0bda82f"),
    }),
    "encyclopedia": ("huatuo_encyclopedia_qa", "2989899dd5bed83cf9bd17cf9fff9889705436e2", {
        "train": (604103775, "d89c034a924b63c66f94e3a920b9872ed1a609d66d8ad79d8f747374521e9285"),
        # Git blobs, not LFS. Validate the object IDs including Git's blob header.
        "validation": (1688211, "a68ace9080275196e3dc762a0c0de530415d90d1"),
        "test": (1713540, "763a779eb92460f5f81d27e22a788f0ae9f02a1a"),
    }),
}
CURL = "curl.exe" if os.name == "nt" else "curl"


def check(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    if len(digest) == 40:
        return hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest() == digest
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def fetch(url, path, span=None):
    proxy = getproxies().get("https")
    options = ["--proxy", proxy] if proxy else []
    if span:
        options.extend(["--range", span])
    for attempt in range(4):
        result = subprocess.run([CURL, "--fail", "--silent", "--location", "--show-error",
                                 "--proto", "=https", "--max-time", "105", *options, "-o", str(path), url],
                                capture_output=True)
        if not result.returncode:
            return
        time.sleep(1 + attempt)
    raise RuntimeError(f"Download failed (curl {result.returncode}): {url}")


def download_split(name, split):
    repo, revision, files = HUATUO[name]
    size, digest = files[split]
    url = f"https://huggingface.co/datasets/FreedomIntelligence/{repo}/resolve/{revision}/{split}_datasets.jsonl"
    dest = FOLDER / f"{name}-{split}.jsonl"
    if check(dest, size, digest):
        return dest
    step = 4 * 1024 * 1024
    pending = dest.with_suffix(".part")
    if size <= step:
        fetch(url, pending)
    else:
        def part(start):
            end = min(start + step, size)
            target = dest.with_suffix(f".part{start}")
            if not target.exists() or target.stat().st_size != end - start:
                fetch(url, target, f"{start}-{end-1}")
            if target.stat().st_size != end - start:
                raise ValueError(f"Unexpected length for {target.name}")
            return target

        with ThreadPoolExecutor(4) as pool, pending.open("wb") as merged:
            pieces = []
            for number, chunk in enumerate(pool.map(part, range(0, size, step)), 1):
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, merged)
                pieces.append(chunk)
                if number % 10 == 0:
                    print(dest.name, number, "parts", flush=True)
    if not check(pending, size, digest):
        raise ValueError(f"Unexpected digest for {dest.name}. Check the download before proceeding.")
    pending.replace(dest)
    if size > step:
        for chunk in pieces:
            chunk.unlink()
    print("Verified", dest.name, size, flush=True)
    return dest


def download_qa():
    FOLDER.mkdir(exist_ok=True, parents=True)
    for split in ("validation", "test", "train"):
        for name in HUATUO:
            download_split(name, split)


if __name__ == "__main__":
    download_qa()
