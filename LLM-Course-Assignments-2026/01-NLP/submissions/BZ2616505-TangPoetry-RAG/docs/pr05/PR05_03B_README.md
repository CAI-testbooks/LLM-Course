# PR05-03B — Full corpus dense vectorization and persistent index

## Accepted inputs

- Development baseline: PR04 commit `2e8cdd04a8d30e0d95550189abe8b835851da2df`, branch `progress/pr05-rag-qa-system`.
- PR05-02 retrieval chunks: 150,939; `chunks.jsonl` SHA256 `ebbf4329b9087abcce48b5c39f6d302d57aca82ba3e458da1dae32a2d582276c`.
- PR05-03A actual pilot: 102 chunks with 1024-dimensional normalized dense vectors, 489 maximum sample tokens, 7.93 combined chunks/s; 5.29 h unoptimized extrapolation. The pilot did not verify the entire corpus or relevance.
- Model: BAAI/bge-m3, deployed via gpustack/bge-m3-GGUF, revision `5acb8bca3a08db0f893e9c9f9a99861a095f2597`, Q8_0. SHA256 and server runtime/settings pinned to the pilot. Third-party quantization, not the original FP32 model.
- Python 3.12, numpy 2.2.6, faiss-cpu 1.13.2, packaging 25.0. Official PyPI Windows CPython 3.12 x86-64 wheels exist for both numpy and faiss-cpu. The Windows import and small-index tests must succeed locally before the long job.

## Design

1. Verify accepted reports, pilot sample file hashes, model bytes, source chunks and runtime version. Pin the builder and pilot client source code and server binary in checkpoint metadata.
2. Load all 150,939 source chunk mappings into a SQLite database in a single transaction. Assign contiguous vector IDs in original first-occurrence order. Only **identical complete search_text strings** share a vector (SHA256 lookup plus string equality). No normalized-text, author, title, work or fuzzy historical merge is performed. Each original chunk, document, source occurrence, dataset, verbatim text version, candidate, raw excerpt and position remains separately addressable.
3. Check every mapping against the accepted source. For each unique unembedded text, tokenize with the actual model; reject a length over 2048 instead of truncating. Batch at most 16 and at most 2048 total tokens. Verify API count, ordering, dimensions, finite values, normalization, exact token usage. Persist each batch in a WAL-mode SQLite transaction with synchronous=FULL. Every stored vector has a SHA256 and token count.
4. On restart, verify all pins, all source mappings, and all previously committed vectors; then compute only missing vectors. The OS lock prevents concurrent writers. A power loss may sacrifice an uncommitted batch; SQLite integrity verification is required on restart and no guarantee is made against physical disk damage.
5. When complete, audit every unique vector and mapping. Build a FAISS `IndexFlatIP` from float32 unit vectors in vector-ID order. Reload it, compare **all** reconstructed vectors to SQLite, and run evenly spaced self-queries. Self-query checks allow ties; they are structural checks, not a retrieval-accuracy evaluation.
6. Finalize the SQLite WAL, close the database, hash the SQLite and FAISS files, and atomically publish the PASSED report. A repeated run against a finished report verifies those hashes without rebuilding.

The initial runtime estimate uses the real 03A pilot: 150,939 / 7.93 / 3600 ≈ 5.29 h without reuse, plus auditing/index I/O. Actual unique-count reduction, processing rate and wall time are not yet measured. The full run prints the actual unique count and reports observed ETA periodically. No model re-download. The BGE-M3 server is local and CPU-only with the settings already tested in PR05-03A.

## Run and resume (Windows PowerShell)

From the development project root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_03b.ps1"
```

On failure or power loss, keep the same output directory and re-run this command. Do not delete `vectors.sqlite3`, its journal/WAL/SHM files, or the source snapshot. Do not run another builder against the same output. A busy port 8082 stops the run rather than taking over an unrelated server. The script only terminates the server process it starts.

The target location defaults to `D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_03b`. The contents of this directory, model binaries, and Python environment are runtime artifacts, not Git source files.

## Output and acceptance

- `vectors.sqlite3`: tables `unique_texts` (vector_id / text / vector BLOB / token count / hash), `chunks` (one row per original fragment with vector_id foreign key), `metadata` (input pins).
- `vectors.faiss`: exact flat inner-product index; FAISS positional ID == SQLite vector_id. Resolve each returned vector ID to **all** corresponding source chunk rows. No ANN recall approximation.
- `progress.json`: latest committed progress; may lag a sudden power loss.
- `attempts/<timestamp>/attempt_report.json` and server logs: retained per-run diagnostics.
- `pr05_03b_report.json`: authoritative final acceptance evidence. PASSED requires 150,939 mappings, all distinct texts embedded, full token-budget verification, all vector hashes and norms valid, and all FAISS vector reconstructions identical. A normal run reports output hashes and actual counts. Collection and author historical statuses remain provisional.

Only after real local execution is PR05-03B accepted. The subsequent PR05-04 hybrid retrieval combines dense search, BM25 and structured source metadata. PR05-03B does not validate relevance, answer quality, citation F1, hallucination reduction or multi-turn long-context behavior.

## Reference

- BGE-M3: https://huggingface.co/BAAI/bge-m3
- Quantized deployment: https://huggingface.co/gpustack/bge-m3-GGUF/tree/5acb8bca3a08db0f893e9c9f9a99861a095f2597
- FAISS index types: https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
- Package releases: https://pypi.org/project/faiss-cpu/1.13.2/ and https://pypi.org/project/numpy/2.2.6/
