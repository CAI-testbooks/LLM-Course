# PR05-08 — Paired source-bounded RAG evaluation

## Predeclared protocol

The accepted PR05-07 console report showed 9/9 real dialogue turns, 6 real
Qwen calls (5 valid raw plans, 1 refusal/citation guardrail application), and
34,155 uncached input tokens with 3/3 strict synthetic marker checks. This
stage verifies all 29 output artifact hashes of that run and every accepted
upstream model, corpus, index and code pin before evaluation. No rerun of
PR05-07 or new model download is needed. The input report and 29 artifact
hashes originate from the user's recorded actual run, not simulated results.

The fixed `PR05_08_BENCHMARK_SPEC.json` contains 36 new questions, excluding
the prior diagnostic poems 静夜思, 春晓 and 江行无题. Questions and relevance
predicates are predeclared before any model calls. Categories:

| Stratum | cases | desired decision |
|---|---:|---|
| Title with author filter | 6 | SOURCE_RECORDS |
| Direct quotation | 6 | SOURCE_RECORDS |
| Conjunctive title and quotation | 6 | SOURCE_RECORDS |
| Source/author filter | 6 | SOURCE_RECORDS |
| Absent titles | 3 | ABSTAIN |
| Absent quotations | 3 | ABSTAIN |
| Contradictory author constraints | 3 | ABSTAIN |
| Unadjudicated historical claim | 3 | ABSTAIN |

The reference oracle scans all 149,028 original source-witness documents
independently of FAISS, hybrid retrieval, and Qwen. It matches declared title
prefix/exact, recorded author, quotation, and dataset predicates conjunctively
using the same documented search-only normalization (never modifies the
original text). Relevant gold IDs refer to corpus witnesses, not canonical
historical works. Historical refusal labels follow the project's no-adjudication
scope; they do not purport to settle historical authorship. All 24 positive
predicates and 3 historical context predicates must have real source matches;
all 9 absent/conflicting predicates must have none. The frozen gold file is
stored before model startup. If such a prerequisite fails, the gate stops
before model inference and preserves all cases and failures for review; no
post-hoc removal or score-driven question changes.

## Experiments

- Dense baseline: BGE-M3 exact FAISS search, 50 vector groups, no BM25,
  structured channel, RRF or exhaustive full-index direct supplementation.
  Eligible source filters, direct-signal checks, hydration, evidence diversity,
  contextual model prompt, citation budgets, model/seed, validation and refusal
  guardrail remain identical. This isolates retrieval/supplement differences,
  rather than degrading the baseline's output safeguards artificially.
- Optimized: accepted PR05-04/05 hybrid retrieval, full-index explicit match
  supplement, reranking and evidence selection, followed by the accepted
  PR05-07 structured model decisions and output guardrail.

Both arms use the local pinned Qwen2.5-7B model, temperature 0, seed 42,
uncached inference, 8192 context and the same citation and token limits. Each
case starts without prior history; paired arm order alternates across cases.
72 system requests are made (36 per arm); model calls may be fewer because
no-evidence cases abstain deterministically. All cases count. A raw model
plan validation failure is counted as an error, not fabricated into a correct
answer; a valid model-selected refusal with contradictory known citation IDs
may use the previously accepted narrow guardrail, recorded separately.
Any infrastructure, provenance, input or token-accounting failure stops the
gate rather than being mislabeled as model quality. A completed experiment
is not a prescribed accuracy threshold and the optimized arm is not required
to outperform the baseline. All actual results are kept even if worse.

## Metrics (predeclared)

- Strict source-record answer accuracy: positive question requires SOURCE_RECORDS,
  at least one relevant gold witness and zero out-of-scope emitted citations.
  Negative/historical question requires ABSTAIN with no emitted citations.
- Citation precision, recall, F1 are micro-averaged over unique source witness
  IDs, not ephemeral E01 labels; a quote-relevant citation must actually
  include the quote within the displayed original passage after search-only
  normalization. False positives on refusal cases count. Duplicate witness
  spans do not inflate TP. Wrong spans count against the strict answer and
  unsupported-output proxy. Recall is capped by at most eight citations per
  request, so the gold size can exceed the ideal output budget.
- Answerable evidence-pack hit rate and micro metrics before Qwen measure
  retrieval/evidence selection independently of model decisions, positive
  questions only (historical context retrieval is legitimate).
- Refusal accuracy and raw contract failure/guardrail/error counts separately.
- Operational hallucination proxy: fraction of emitted non-refusal answers or
  candidate outputs that cite outside the declared source-witness scope or
  answer a question which should be refused. A non-answer error is not an
  unsupported claim; errors lower accuracy. Also report proxy over all cases.
  This operational groundedness indicator is NOT open-ended scholarly factual
  verification, and not evidence of historical truth or all hallucination types.
- Paired correctness breakdown, per-category breakdown, mean/median elapsed
  seconds, actual prompt and completion counts, actual model calls.

The test is a small frozen source-match benchmark, not external independent
human annotation or a broad semantic understanding benchmark. It measures
source-grounded question answering on held-out questions within the corpus.
Do not use these questions or results to tune and re-report them as held-out.
If design changes are needed, label the first run or revise the benchmark
version and preserve both. Peer/manual review is still required for claims
outside the deterministic corpus oracle and for browser visual acceptance.

## Run

Install the package and execute `scripts/run_pr05_08.ps1`. Twelve local
unit tests use synthetic source fixtures and mocked embedding/Qwen clients;
these tests do not constitute actual inference. The real run verifies prior
pins, freezes gold, executes the paired arms and writes `pr05_08_report.json`,
`frozen_gold.json`, per-case raw/effective traces and answer scores, partial
scores and timestamped evidence ZIP. Do not publish model weights or large
corpus/index runtime artifacts to the course repository. No alteration of the
accepted source input is permitted.
