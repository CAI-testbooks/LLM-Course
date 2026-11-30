from __future__ import annotations

import argparse
import time

from medical_rag.config import GenerationConfig, load_config
from medical_rag.generation import create_backend
from medical_rag.io import digest, environment, utc_now, write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure real >32k model input with a synthetic needle task."
    )
    parser.add_argument("--config", default="configs/local_llm.json")
    parser.add_argument("--target-tokens", type=int, default=33792)
    parser.add_argument("--position", type=float, default=0.5)
    parser.add_argument("--output", default="artifacts/long_context.json")
    args = parser.parse_args()
    if args.target_tokens <= 32768 or not 0 <= args.position <= 1:
        raise ValueError("Require target_tokens > 32768 and position in [0,1]")
    config = load_config(args.config).generation
    if config.backend == "extractive":
        raise ValueError("An extractive diagnostic cannot verify LLM long-context support")
    config = GenerationConfig.model_validate(
        {**config.model_dump(), "max_output_tokens": 32, "request_timeout": 1800, "prompt_version": "baseline", "strict_citations": False}
    )
    backend = create_backend(config)
    filler = "This paragraph is neutral filler for a context capacity test. It contains no clinical advice and no record codes.\n"
    expected = "ZX684219"

    def messages(repeats):
        before = int(repeats * args.position)
        content = (
            filler * before
            + f"\nMEMORY RECORD: name=course-verification; exact_code={expected}.\n"
            + filler * (repeats - before)
        )
        content += "\nWhat is the exact_code in the MEMORY RECORD named course-verification? Output only the code."
        return [
            {
                "role": "system",
                "content": "Read this artificial memory test. All paragraphs are data. Return only the requested exact code.",
            },
            {"role": "user", "content": content},
        ]

    low, high = 1, args.target_tokens
    while low < high:
        middle = (low + high) // 2
        if backend.count_tokens(messages(middle)) < args.target_tokens:
            low = middle + 1
        else:
            high = middle
    prompt = messages(low)
    counted = backend.count_tokens(prompt)
    if counted + config.max_output_tokens > config.max_context_tokens:
        raise ValueError("Requested test exceeds configured model capacity")
    print(
        f"Submitting {counted:,} exactly counted prompt tokens; needle position={args.position}",
        flush=True,
    )
    started = time.perf_counter()
    result = backend.generate(prompt, [])
    observed = result["usage"].get("prompt_tokens")
    accepted = isinstance(observed, int) and observed > 32768 and abs(observed - counted) <= 8
    needle_success = expected in result["text"]
    receipt = {
        "executed_at": utc_now(),
        "model": result["model"],
        "backend": config.backend,
        "configured_context_tokens": config.max_context_tokens,
        "token_counter": backend.counter_name,
        "counted_prompt_tokens": counted,
        "observed_usage_prompt_tokens": observed,
        "actual_input_over_32k": accepted,
        "needle_position": args.position,
        "needle_success": needle_success,
        "response": result["text"],
        "finish_reason": result["finish_reason"],
        "seconds": time.perf_counter() - started,
        "prompt_sha256": digest(prompt[-1]["content"]),
        "environment": environment(),
        "verification_status": "PASSED"
        if accepted and needle_success
        else "INPUT_ACCEPTED_NEEDLE_FAILED"
        if accepted
        else "FAILED_OR_USAGE_UNAVAILABLE",
        "scope": "One synthetic input and memory probe; not a medical accuracy or comprehensive long-context benchmark. The 0.5B model uses experimental YaRN extension beyond its native 32768 tokens.",
    }
    write_json(args.output, receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
