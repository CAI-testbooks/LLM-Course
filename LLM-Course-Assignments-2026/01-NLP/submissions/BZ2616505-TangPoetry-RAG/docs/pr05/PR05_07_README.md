# PR05-07 — Multi-turn dialogue, local web interface and >32K strict context retest

## Inputs and scope

PR05-06 passed all ten real diagnostic cases (eight actual Qwen calls, 27 citations).
PR05-07 verifies the accepted PR05-06 report and twelve exact output hashes,
all prior model/corpus/index pins and the unchanged PR05-01D artifacts.
No raw data, FAISS index, pretrained weights or prior evidence are modified.

This stage uses the already installed Qwen2.5-7B-Instruct-Q4_K_M and BGE-M3-Q8_0 CPU runtime.
The only newly installable dependencies are the pinned FastAPI web-layer packages
in `scripts/requirements_pr05_07.txt`; the runner checks the accepted numpy, FAISS,
OpenCC and SQLite packages again. Both model services and the web service bind
to loopback only (8081, 8082 and 8765).

## Multi-turn system

The browser interface sends a short question and optional title, author, quote
or dataset constraints to a FastAPI server. The backend owns session state;
clients cannot provide a fabricated conversation history. Sessions are isolated,
in memory only, with 32 sessions/24 turns maximum and at most four prior turns
in the model prompt. Explicit new titles or quotes supersede older topics.
Recognized follow-up expressions are resolved against the previous directly
matched, Qwen-selected, source-validated topic. The previous explicit
constraints are inherited for a follow-up unless overridden;
an explicit topic switch uses the new filters. A semantic-only or refused
answer clears the active topic. Ambiguous follow-ups request clarification
rather than guessing. This is deliberately bounded topic resolution, not
arbitrary multi-entity discourse understanding.

Every valid turn repeats real retrieval. Only currently checked records may
be cited, with exact passages, recorded titles/authors, source locators and
stable citation keys. Qwen receives prior user questions and verified
subject/decision summaries as context, not prior citation IDs as new evidence.
It still outputs a schema-constrained evidence selection and decision;
visible source assertions are deterministically rendered. The normal interactive
context is 8192 tokens; actual prompt and completion counts are verified. The UI
is a local demo, not a public multi-user production service.

## Execution

Install the seven bundle files into the existing PR05 development repository,
then run `scripts/run_pr05_07.ps1` in Windows PowerShell. First the runner
executes twenty-three local contract tests with synthetic witnesses, real SQLite FTS5,
real local HTTP and mock model transport. This is not real model inference.
The live gate then runs nine requests across two HTTP sessions against the actual
full-corpus retrieval and Qwen runtime:

- Initial Quiet Night Thoughts, contextual follow-up with same author constraint.
- Independent session with unresolved pronoun: clarification without Qwen.
- Explicit switch to Spring Dawn, contextual follow-up, nonexistent title refusal.
- Stale reference after refusal: clarification without Qwen.
- Jiangxing Wuti differing recorded authors, and contextual challenge for definitive
  historical authorship: real Qwen abstention.

All nine cases must pass, including six actual Qwen requests, three contextual
follow-ups and session isolation. The server health and returned HTML are checked
through real HTTP. Visual testing in the user's browser remains separate.

After the live HTTP checks, the 8192-token demo services stop and the script
starts the previously validated 40960-token YaRN Qwen configuration. It performs
an actual short readiness turn, then appends the exact pinned PR05-01D synthetic
document to the dialogue with a strict JSON Schema. No expected marker values
appear in the schema (only the three field names); each returned value must come
from the prompt. The exact tokenizer count and uncached evaluated token count
must agree and exceed 32768, with normal stop and all three expected key-value
pairs correct. The old PARTIAL report is preserved. A new failed attempt is
recorded honestly, not manually repaired or upgraded.

This is a real >32K inference and strict retrieval check on a synthetic document
in a multi-turn prompt, not a claim of 32K real-domain user question length or
general long-context accuracy. CPU runtime may be around the previous 22-minute
inference and varies with load. A heartbeat prints each minute; do not interrupt
unless necessary. Original data and evidence are rehashed after completion.

The gate marks PASS only if both the actual HTTP workflow and strict long-context
check pass. The runner creates a timestamped evidence ZIP containing reports,
requests/responses, tests' live traces and server logs (no model weights or
indexes). The original PR05-01D artifacts remain untouched.

## Windows HTTP transport hotfix (2026-12-22)

The original live run `pr05_07_20261222_210520_057` failed with WinError 10054
(17.437 seconds). Both model services had started; the returned UI HTML was
saved, confirming successful health and root GET requests. No completed turn
trace or HTTP results were present. The exact failing POST or transport cause
cannot be established from the original logs. That run remains FAILED.

This revision uses a native Uvicorn listener, explicit h11 HTTP/1.1 and a
Windows selector event loop. The new-session endpoint explicitly consumes and
validates JSON, and the local write-protection middleware is pure ASGI. Both
model and web services remain bound to loopback only. The diagnostic HTTP client
connects directly to loopback (no proxy), records each request before and after
transmission, and retries only listed transient disconnect/partial-response
errors at most twice. The same request ID and body are reused; the service
returns its cached successful response rather than creating another session or
turn. Replay is bounded to 128 recent successful requests in memory; it is not
persistent across service restarts. Reusing an ID with a different payload is
rejected. HTTP error statuses, invalid JSON, and inference timeouts are not retried.
The UI still works with ordinary JSON bodies without a request ID.

New evidence files: `multiturn/http_transport.jsonl` (endpoint, case label,
attempt, status/error and duration), `multiturn/http_server.log` (native server
access/error messages), and a full exception traceback in a failed final report.
The original gate thresholds, corpus and model pins, nine live dialogue cases
and strict >32K marker test are unchanged. Seventeen synthetic fixture tests
include actual loopback HTTP, simulated loss of an already committed response,
replay/collision checks, browser-compatible session JSON and write protections,
and a check that HTTP status errors are not retried. The mocked model in those
tests does not constitute real Qwen or BGE inference or a Windows validation.
The user's actual Windows full-corpus gate remains required.

## Model-output abstention guardrail (2026-12-22)

The Windows HTTP hotfix passed 17/17 tests and 8/9 real-corpus dialogue turns
in `pr05_07_20261222_211733_758`. Turn 9 returned a genuine uncached Qwen
response (1305 prompt tokens, 44 completion tokens, 13.141 seconds, normal
stop). The raw model plan was `ABSTAIN` with E01 through E08, triggering the
existing validator's `Abstention cannot cite selected records` error (HTTP
422). It did **not** claim a definitive historical author; its citation array
violated a cross-field contract. The HTTP requests and actual inference
worked. That failed attempt is preserved, not rewritten. Its report SHA256
is `8310a2039a647cbc2a081a5d95daf4ac16b3c77bff56d1839d5886acac7c240c` and
its `turn_09.json` SHA256 is
`e48c3418ee88ba54347940c6864fb016f040fff42032b0468704d76e7d0824f1`.

The revised application keeps the already tested runtime JSON Schema and
prompt unchanged, and adds a narrow cross-field guardrail above the unchanged
PR05-06 decision validator. A parsed model-selected `ABSTAIN` carrying only
unique, known citation IDs may have those IDs discarded and the unchanged
refusal decision rendered without citations. Both raw and effective plans are
retained. No positive answer is introduced, no evidence is added, no model
answer decision is changed, and no historical adjudication is performed.
Unknown or repeated IDs, incorrect field types, unexpected keys, unsupported
positive decisions, invalid JSON and invalid token accounting still fail.
The previously accepted PR05-06 script and its artifacts are unchanged.

Diagnostic traces record `raw_plan`, `raw_model_plan_validated`,
`raw_model_plan_error` (if applicable), `guardrail_action`, optional
`guardrail_removed_ids`, `effective_plan_validated`, final `plan`, and the
untouched raw model response. The multi-turn report counts raw-compliant
model plans, actual guardrail applications and effective validated plans
separately, naming the affected cases. The nine original end-to-end cases,
six actual Qwen calls and three contextual follow-ups remain mandatory.
The final application output must still satisfy the original strict decision
and citation validator; system acceptance is not evidence that the raw model
plan was compliant. There is no automatic replacement of an incorrect
positive decision with an expected diagnostic answer.

Six additional regression tests cover the exact observed plan shape, valid
plan preservation, invalid IDs and malformed plans, a real HTTP mocked-model
refusal with context clearing, and the complete nine-case diagnostic driver
and accounting with a synthetic corpus and fake model. All 23 local tests must
pass before the Windows real-corpus and unchanged >32K strict retest runs.
Actual model/runtime acceptance is not inferred from fake model tests.

## Interactive use

After completing the audit (or independently for browser review), start:

```powershell
Set-Location "D:\GitHub\TangPoetry-RAG"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_07.ps1" -Serve
```

Once the script prints the URL, open http://127.0.0.1:8765/ .
Use the example questions or your own; click the source disclosure to inspect
metadata. Click New Conversation to clear the browser's current session.
Ctrl+C stops the local processes. Interactive questions are not saved to
diagnostic files by default; the llama.cpp runtime can write server logs.

References: FastAPI HTML responses https://fastapi.tiangolo.com/advanced/custom-response/
and llama.cpp server options https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md .
Held-out accuracy, citation F1, hallucination rate and baseline comparisons
remain PR05-08; neither diagnostic pass nor source-fidelity check claims those metrics.
