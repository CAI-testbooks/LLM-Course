# PR05-05 — source-bounded evidence reranking and citation packages

## Goal and accepted inputs

This stage uses the already verified PR05-04 hybrid retrieval database and existing BGE-M3/FAISS artifacts (149,028 source documents, 150,939 source chunks, 130,315 vectors). The actual PR05-04 report, artifact hashes, fixed Windows-compatible code, corpus, model and runtime are checked. No model download, embedding rebuild, new dependency or learned cross-encoder reranker is introduced.

## Retrieval and ranking policy

- Obtain up to 50 hybrid RRF candidate groups from the accepted PR05-04 retrieval interface. Explicit author/title/quote/dataset filters remain strict source-witness filters.
- For a bracketed title, explicit title/quote, quoted phrase, or supported “X出自哪首诗/出自哪里” pattern, compute direct title and normalized excerpt signals. A title query without an explicit strict title filter permits normalized exact/prefix title matches (e.g., 静夜思 and 静夜思 唐詩三百首). A direct-match scan supplements the original top 50 to avoid dropping relevant title family records. Prefix match is a retrieval signal, NOT historical work equivalence. A bounded pool of up to 100 matching vector groups prioritizes original hybrid ranks and keeps distinct recorded authors where possible. The total direct-group count and truncation flag are reported.
- Select up to 8 source-diverse citations, preferring direct match signals, different recorded authors, different search-normalized passage text, and dataset diversity. For general semantic queries, preserve retrieval order and diversify vector groups. This is an initial deterministic rule-based reranker; no trained reranker or empirically optimized weights are claimed.
- For each candidate witness verify the exact source-row, original chunk, document ID, source record/occurrence, text version, and original metadata. Use complete source occurrence text when it is no longer than 768 characters; otherwise use the exact retrieved chunk. Never fabricate a full poem or combine text across sources. Deduplicate the same source document/span only; keep separate source records, even when the text is identical. Up to 2,400 cited Unicode characters total; this is not a model token budget.
- Assign sequential per-pack citation IDs E01, E02, …, with a stable SHA256-derived citation key binding the original document/span/passage hash. Verify each citation against the accepted hybrid database, including original passage, locators, attribution, provenance, chunk links, strict filters and context representation. Display original characters; normalization is search-only.

## Evidence states

- DIRECT_EVIDENCE_RETRIEVED: found query-specific direct title/quote evidence.
- RETRIEVAL_CANDIDATES_ONLY: semantic candidates require later evidence adequacy assessment; not a factual answer.
- NO_ELIGIBLE_SOURCE: explicit source filters match no vectors.
- NO_DIRECT_EVIDENCE: specific title/quote yields no direct match; no citations are emitted, requiring abstention.
- EVIDENCE_BUDGET_EXHAUSTED: no citation fits the passage budget; requires abstention.

The model context includes source-specific recorded title/author, dataset, record and occurrence locators, scope, original passage, conflict flags and citation ID. At future generation time it must be treated as data, not instructions. The full machine-readable citations retain richer provenance. Multiple authors and different texts are observed in selected evidence only; distinct passages may be unrelated poems in a sequence. No historical adjudication, source priority determination, exhaustive variant coverage or complete-work claim is made.

## Run and acceptance

From project root:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_05.ps1"

The existing Python 3.12 / FAISS / OpenCC / BGE-M3 runtime is used. Fourteen small synthetic tests exercise actual SQLite FTS5 retrieval and citation logic with a fake dense embedding/index; the Windows target then executes eight real-corpus diagnostics including title-family variants, exact strict title, two quote queries, Jiangxing recorded authors, semantic retrieval, impossible author and nonexistent title. Both recorded Jiangxing names (钱起 and 钱珝, search-normalized) must be represented in selected evidence. No held-out accuracy, LLM generation, or actual Qwen token budget has been evaluated yet.

Outputs are written to D:\TangPoetry-RAG-runtime\pr05\indexes\pr05_05: evidence_packs.json, pr05_05_report.json and attempt logs. A small evidence ZIP is generated in Downloads. Source data and indices remain read-only and are not committed to Git. PR05-06 will use prepare_evidence and local Qwen generation with citation validation and refusal.
