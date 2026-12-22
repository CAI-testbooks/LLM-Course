# PR05-06 — Local Qwen evidence-bounded RAG generation

## Scope

The accepted PR05-05 run yielded eight diagnostic packs, 28 checked citations,
including differing recorded authors for Jiangxing Wuti. This stage consumes the
exact evidence-pack artifact and accepted upstream model/index/corpus hashes. It
reuses the local embedding model and FAISS/SQLite indexes; it does not rebuild
the corpus or vectors, download any model, or change the accepted source data.

The local generator is the previously verified official
Qwen/Qwen2.5-7B-Instruct-GGUF Q4_K_M two-shard release, revision
bb5d59e06d9551d752d08b292a50eb208b07ab1f, running on CPU via the pinned
llama.cpp executable. The server binds only to loopback, and the script shuts
down only the subprocess it started. The BGE server is stopped before starting
Qwen. No cloud API or API key is required.

## Model and source contract

Qwen performs actual schema-constrained generation of an answer decision and
evidence IDs using the question and retrieved source passages. The allowed
decisions are SOURCE_RECORDS, RELATED_CANDIDATES and ABSTAIN. Its output is
strictly parsed and validated (including duplicate JSON keys, allowed IDs,
status/evidence compatibility and nonempty or empty citation selections).

The user-visible answer is deliberately rendered from the selected verified
source records rather than freely generated classical Chinese or bibliographic
claims. Source original text, title as recorded, author as recorded, dataset
and locators are copied from checked source witnesses. For long records the
answer explicitly identifies the quoted span as a fragment. A full source
occurrence is not automatically a complete historical poem. No historical
author, work identity, canonical text or edition priority is asserted.

If there is no evidence, the program abstains without calling Qwen. Semantic
retrieval may only produce labeled related candidates or abstention. Unsupported
historical certainty must not be presented as an adjudicated fact. Unexpected
model output fails the gate instead of substituting a fabricated success.

The live model is used to apply the conversation template and tokenize its prompt
before inference, under an 8192-token context, reserving 512 output tokens and a
32-token margin. The entire evidence packet is used or the request abstains on
budget overflow; no source passage is silently truncated. Returned actual and
evaluated input token counts, uncached prompt accounting, completion tokens and
normal stop must be verified. JSON Schema response formatting uses llama.cpp's
documented chat-completions API:
https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md .
The exact pinned Windows runtime must still be verified by the live run.

## Run on Windows

Install the bundle's four files without overwriting different existing files.
From the PR05 development branch at PR04 baseline commit
2e8cdd04a8d30e0d95550189abe8b835851da2df, execute:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_06.ps1"
```

The script checks the accepted runtime dependencies and runs 15 contract tests
against a synthetic source fixture, real SQLite FTS5 and a mock model transport.
These tests are not actual model inference. The next step runs real local model
inference and records the requests/responses, results, and validation outcomes.

## Real diagnostics, not held-out evaluation

| Case | Required result |
| --- | --- |
| title_family | Direct cited records with differing normalized passages and at least two datasets |
| strict_title | Direct records respecting the exact title and author |
| quote | Direct witnesses supporting the quoted words |
| quote2 | Direct witnesses supporting the quoted words |
| collection_conflict | Direct cited records retaining both recorded author names |
| semantic | Related candidates clearly labeled as such |
| no_source | Deterministic refusal without Qwen |
| no_direct | Deterministic refusal without Qwen |
| fresh_retrieval | Live hybrid retrieval of Spring Dawn under explicit title/author filters, then generation |
| historical_author_challenge | Live retrieval of conflicting recorded attributions; real Qwen abstention from unique historical authorship adjudication |

The diagnostic gate requires ten passing cases, eight actual Qwen responses
with verified prompt token counts and two deterministic no-evidence refusals.
No test answer IDs are hard-coded into the model's response. A failed model
decision is recorded; it is not replaced with a manually selected successful
answer. If a case fails, retain the full output directory and evidence ZIP.

Outputs (timestamped runtime logs directory): original generation input packs,
case-specific full inference request and response/decision/answer traces,
generation_diagnostics.json, pr05_06_report.json, local server logs. All
accepted input artifacts are rechecked at the end. Evidence ZIP contains only
diagnostic data and logs, no model weights or full indexes.

The stage measures functionality and source fidelity, not held-out retrieval
or answer accuracy, citation F1 or hallucination rate. These require an
independent labeled benchmark and a baseline comparison. Long-context strict
format retest and multi-turn UI are the next stage; the earlier partial
long-context result remains unchanged.
