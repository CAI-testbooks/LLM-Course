# PR05-03A — local dense embedding deployment and pilot

The foundational model is BAAI/bge-m3 (MIT model repository); this deployment uses a **third-party GPUStack GGUF Q8_0 conversion**, not original full-precision weights. Pinned artifact:
- https://huggingface.co/gpustack/bge-m3-GGUF/blob/5acb8bca3a08db0f893e9c9f9a99861a095f2597/bge-m3-Q8_0.gguf
- https://huggingface.co/gpustack/bge-m3-GGUF/raw/5acb8bca3a08db0f893e9c9f9a99861a095f2597/bge-m3-Q8_0.gguf
- Size 634553760 bytes; SHA256 950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167.
- Original model: https://huggingface.co/BAAI/bge-m3
- Normalized CLS dense embedding method: https://github.com/FlagOpen/FlagEmbedding/blob/master/docs/source/bge/bge_m3.rst

Download from HF-Mirror with resumable curl and exact bytes/hash checks. No weight files belong in Git. Reuse llama-server and the Python 3.12 runtime from PR05-01. No third-party Python dependencies are needed for this pilot.

Only dense embedding is used; no assertion of BGE-M3 learned sparse or ColBERT outputs. Use separate BM25/structured retrieval in PR05-04. Deployment begins with 8192 aggregate context, 4 slots, 2048 tokens per input/batch, CLS pooling, CPU, 8 threads. The benchmark checks actual token counts, rejects over-budget inputs rather than truncating, and verifies that ordinary text and pretokenized inputs yield matching vectors. If the validated API behavior differs, stop and review rather than assume compatibility.

The sample selects 96 evenly spaced corpus rows and up to 6 longest search strings (deduplicated). It is a performance and format pilot, not formal relevance evaluation or a complete token-length audit. All remaining chunks must be checked and embedded in PR05-03B. Runtime extrapolation is indicative only. Results are genuine local outputs, not committed large datasets; report and sample vectors and mapping are saved externally.

Run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_03a.ps1"
```

The tests are synthetic and do not claim a real model evaluation.
