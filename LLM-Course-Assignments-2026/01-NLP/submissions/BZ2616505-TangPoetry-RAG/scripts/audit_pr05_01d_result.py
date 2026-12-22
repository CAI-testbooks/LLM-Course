#!/usr/bin/env python3
"""Supplemental, non-mutating review of the original PR05-01D experiment."""
from __future__ import annotations
import argparse, hashlib, json, re, sys
from pathlib import Path

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def review(directory):
    rp = directory/"pr05_01d_report.json"
    qp = directory/"long_context_request.json"
    ap = directory/"long_context_response.json"
    hashes = {p.name:digest(p) for p in (rp,qp,ap)}
    original, request, response = read(rp),read(qp),read(ap)
    require(original["stage"]=="PR05-01D" and original["request_sha256"]==hashes[qp.name],
            "Original request/report mismatch")
    require(original["status"]=="PARTIAL" and original["capacity_passed"] is True and
            original["retrieval_passed"] is False, "Unexpected original evidence status")
    choice = response["choices"][0]; answer = choice["message"]["content"]
    usage = response["usage"]; timings = response["timings"]
    require(answer==original["answer"] and choice["finish_reason"]==original["finish_reason"]=="stop",
            "Original response mismatch")
    require(original["prepared_prompt_tokens"]==original["actual_prompt_tokens"]==original["evaluated_prompt_tokens"]==
            usage["prompt_tokens"]==timings["prompt_n"]>32768 and original["context_size"]>=usage["total_tokens"] and
            usage["prompt_tokens_details"]["cached_tokens"]==original["cached_prompt_tokens"]==0,
            "Long-context count/cache mismatch")
    expected = original["expected"]
    require(set(expected)=={"START","MIDDLE","END"}, "Unexpected expected fields")
    prompt = "\n".join(m["content"] for m in request["messages"])
    positions = {}
    counts = {}
    for key,value in expected.items():
        pattern = r"(?<![A-Za-z0-9])"+re.escape(value)+r"(?![A-Za-z0-9])"
        require(len(list(re.finditer(pattern,prompt)))==1, "Expected value not unique in original prompt")
        matches = list(re.finditer(pattern,answer))
        counts[key] = len(matches)
        positions[key] = matches[0].start() if matches else None
    result = {
        "stage":"PR05-01D supplemental review","original_status":original["status"],
        "capacity_passed":original["capacity_passed"],
        "strict_retrieval_passed":original["retrieval_passed"],
        "strict_correct_retrievals":original["correct_retrievals"],
        "actual_prompt_tokens":usage["prompt_tokens"],"evaluated_prompt_tokens":timings["prompt_n"],
        "cached_tokens":0,"elapsed_seconds":original["elapsed_seconds"],
        "prefill_tokens_per_second":timings["prompt_per_second"],
        "generation_tokens_per_second":timings["predicted_per_second"],
        "expected":expected,"literal_value_occurrence_counts":counts,
        "literal_values_unique_and_present":sum(n==1 for n in counts.values()),
        "literal_values_in_expected_order":all(positions[k] is not None for k in ("START","MIDDLE","END")) and
            positions["START"] < positions["MIDDLE"] < positions["END"],
        "original_answer":answer,"original_evidence_sha256":hashes,
        "strict_structured_output_retest_required":True,
        "interpretation":"Supplemental literal value presence only; does not upgrade PARTIAL to PASSED or establish strict key-value correctness."
    }
    require(all(digest(directory/name)==h for name,h in hashes.items()),"Original evidence changed")
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evidence",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a = p.parse_args()
    try:
        result = review(a.evidence)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x",encoding="utf-8") as f:
            json.dump(result,f,ensure_ascii=False,indent=2)
            f.write("\n")
        print(json.dumps(result,ensure_ascii=True,indent=2))
        print("PR05-01D SUPPLEMENTAL REVIEW RECORDED (original PARTIAL preserved)")
        return 0
    except Exception as e:
        print(f"REVIEW FAILED: {e}",file=sys.stderr)
        return 1

if __name__=="__main__":
    sys.exit(main())
