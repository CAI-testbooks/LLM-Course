# PR05-02: source-witness retrieval corpus

## Gate 01D result review

Use `scripts/audit_pr05_01d_result.py` with the actual local 01D evidence directory. It verifies the request hash, actual response, prompt-token count and zero cache, then records a separate supplemental literal-value presence assessment. Original PARTIAL status and original files remain unchanged. A strict structured-output retest is still required.

## Source contract

This stage derives retrieval artifacts from the accepted PR04 Gate 5 snapshot, not directly from raw archives. It requires the exact accepted Gate 5 report SHA-256, verifies the five V1.0 input hashes and the three consumed Gate 5 lineage artifact hashes, and checks the hashes again at the end. The accepted snapshot contains 149,208 source occurrences, 298,416 text versions, 107,180 exact-normalized candidate groups, 149,028 candidate-bearing occurrences and 180 exceptions.

One searchable document is created per eligible **source occurrence**, never per asserted historically unique poem. Author and title labels are source-reported; work identities, collection membership and candidate conflicts retain their prior provisional status. The 180 noncandidate occurrences are preserved in a separate exclusion ledger and are not fabricated into works. Citation coordinates carry the original source release, record file/JSON pointer, occurrence pointer, text-version and evidence IDs. The search chunk is a retrieval window, not a historical segmentation decision.

## Chunk policy

- Preserve the source-verbatim text and its original hash in each document; retain the separate matching-normalized version.
- Use a maximum of 384 Unicode code points per retrieval window (not 384 model tokens).
- Prefer a newline or punctuation boundary in the final quarter of a window; use 48 code points of overlap whenever a second window is needed.
- Record zero-based half-open Unicode offsets, exact source substring, fragment hash, document ID and lineage pointers. Prefix search text with source-reported title and author where available.
- Verify every written document/chunk pair on readback; require complete original text coverage, unique IDs, matching offsets, no orphan chunks, complete candidate membership and source counts.
- PR05-03 must measure the actual embedding tokenizer lengths and handle over-budget inputs without silent truncation. No embedding, vector index, accuracy or RAG claim is made by this stage.

## Execute outside the Git repository for generated data

Python 3.12+ standard library only.

```powershell
& $python -B tests/test_pr05_02_corpus.py
& $python -B scripts/build_pr05_02_corpus.py --source 'D:\GitHub\TangPoetry-RAG\data\processed\v1' --gate5 'D:\GitHub\TangPoetry-RAG\data\processed\pr04_gate5_20261218_000808_239251' --output 'D:\TangPoetry-RAG-runtime\pr05\corpus\pr05_02_NEW_TIMESTAMP'
```

The output directory must not exist. Generated JSONL data and model weights must not be staged or committed. Submit code, tests, reproducible instructions and compact genuine reports only.

## Outputs

- `documents.jsonl`: one source-witness retrieval document per eligible occurrence.
- `chunks.jsonl`: deterministic source-text windows with stable IDs and provenance.
- `excluded_sources.jsonl`: noncandidate exception ledger with source coordinates.
- `pr05_02_report.json`: status, counts, measured runtime, coverage/readback audit, consumed input hashes and output hashes.

The full corpus must be built and audited on the local accepted snapshot before PR05-02 is declared passed. Tests in the package use synthetic fixtures; they are not evidence that the full corpus has already run.
