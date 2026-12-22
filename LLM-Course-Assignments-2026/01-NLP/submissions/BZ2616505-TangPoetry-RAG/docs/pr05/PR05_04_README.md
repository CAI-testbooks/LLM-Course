# PR05-04 — hybrid retrieval for source-bounded Tang poetry

## Baseline and scope

PR04 knowledge materialization, PR05-02 corpus and PR05-03B dense index are accepted. This stage reuses the 130,315 actual BGE-M3 Q8_0 normalized vectors (150,939 source chunk mappings). No model re-download, re-embedding, historical merge, or generated answer is performed.

## Three retrieval channels

1. Dense: the same local BGE-M3 runtime embeds a question, verifies the real token count and dimension, and obtains exact FAISS IndexFlatIP results. For explicit strict filters, the complete dense rank is filtered to eligible vector groups before top-k selection.
2. Lexical: SQLite FTS5 BM25 with separate title, author and body fields (weights 5, 3, 1). NFKC, OpenCC t2s, casefold and retention of Unicode letters/numbers are **search-only** transformations. Each normalized component is indexed as code-point unigrams and bigrams. The query prefers bigrams, with unigram fallback when necessary. No changes to source text or historical claims.
3. Structured: exact normalized title/author and normalized substring quote signals; explicit title, author, quote and dataset fields combine as AND filters on **source witnesses**. Title/quote hints in the question are ranking signals only. Explicit author/title filters are equality-based, not a historical attribution decision. Quote filter is limited to 48 normalized characters within a chunk. Queries max 256 characters.

Ranks fuse using reciprocal rank fusion RRF (k=60); up to 100 results per channel. Separate dense/BM25/structured modes are exposed for future ablation. All eligible source witnesses of each selected vector group are re-expanded, preserving distinct source records and original excerpts/offsets. The output includes source record and occurrence IDs, dataset/release, locators and original attribution/title, provenance evidence, conflict flags, and hashes. Retrieval does not resolve conflicts.

## Persistence and reproducibility

Output directory defaults to `D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_04`. Accepted corpus report and both corpus files, PR05-03B index/report and model/server are verified against accepted hashes. The new SQLite DB stores document metadata, full source payload, chunk/vector mappings and FTS5 terms. Every source excerpt and search text are verified against the accepted document and 03B mapping. A private temporary DB is published atomically only after full counts, reference checks, and SQLite/FTS5 integrity checks. If interrupted during building, the partial DB is retained and a new temporary build is started. If the finished hybrid database exists but diagnostics failed, the next run reuses it after checking pins/counts. No input files are changed. Completed output report pins DB and diagnostics hashes.

## Execution and evidence

Run from repository root:
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_04.ps1"
```

Adds only the pinned pure-Python OpenCC distribution; FAISS/numpy/Python already installed are checked. No new embedding model. Real small synthetic FTS5 tests plus actual OpenCC conversion test precede full construction. The final gate runs six diagnostic queries (title/author, two exact quotes, Jiangxing title, semantic exploration, negative strict filter), verifies eligible witness filters, and executes the four retrieval modes for an illustrative query. This is **not** a held-out accuracy, citation F1 or hallucination evaluation. Those require a gold evaluation set and answer generation.

Optional CLI, after passing the gate:
```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_04.ps1" -Question "李白《静夜思》的原文与出处是什么？" -Title "静夜思" -Author "李白"
```
For Windows PowerShell 5.1, if encoding of Chinese through a new process is problematic, directly invoke the script in the current PowerShell session. The CLI produces retrieval evidence JSON, not prose answers.

Final artifacts: `hybrid.sqlite3`, `retrieval_diagnostics.json`, `pr05_04_report.json`. The small evidence ZIP in Downloads contains the two JSON documents, not the database/model. Keep runtime data external to Git. Source scripts/tests/docs are incremental PR05 project files.

References:
- SQLite FTS5 https://www.sqlite.org/fts5.html
- OpenCC Python distribution https://pypi.org/project/opencc-python-reimplemented/0.1.7/
- FAISS https://github.com/facebookresearch/faiss/wiki/Faiss-indexes

Implementation choices (tokenization, field weights, RRF constants and depth) are initial engineering defaults, not empirically optimized. Future PR05-05/PR05-08 evaluate and refine retrieval without altering source evidence.
