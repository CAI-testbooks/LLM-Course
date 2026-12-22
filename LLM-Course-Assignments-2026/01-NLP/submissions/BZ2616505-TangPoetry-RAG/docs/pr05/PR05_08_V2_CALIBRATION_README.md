# PR05-08 V2 — pre-inference source oracle calibration

## Reason and scope

The V1 evaluator scanned 149,028 accepted source witnesses and stopped before model inference: Q10, Q16, Q18 and Q21 had zero source matches under the declared predicates. Q31 was consistent numerically (zero under its contradictory author filter) but its linked unfiltered Q10 quote also had zero matches, so it was not an informative contradictory-filter control. This correction is based only on the source snapshot, not on retrieval results or model scores.

- The V1 spec, evaluator, failed gold and failed report remain byte-for-byte unchanged; they are pinned and copied to the V2 calibration evidence.
- Preserve all 36 case IDs, all eight category counts, 24 positive cases, 12 refusal cases, all predeclared author/dataset filters, and 31 complete case objects.
- Q10: try a fixed ordered list of full-line spelling variants, then single-line or phrase variants of the same poem. Require a real source witness recorded under 王勃 and no witness recorded under 孟郊; Q31 uses the exact same selected quotation under the original 孟郊 filter.
- Q16/Q18: require a recorded title containing the original poem name (for 鹿柴, explicitly allow 鹿砦/鹿寨), recorded author 王维, and a matching original line or listed alternative from that poem. Select the first attested quotation; choose a real title string by prefix preference, then shortest normalized title, then stable lexical order. The revised query and title-prefix oracle use that same recorded title.
- Q21: keep author 王翰 and source chinese_poetry_b2 unchanged; select the first attested spelling/line variant from the fixed list for the same intended poem. If no eligible row exists, stop rather than relaxing filters or fabricating a source.
- The selection procedure and trial lists live in scripts/calibrate_pr05_08_v2.py. All choices and candidate evidence, including bounded diagnostic-only matches outside original filters, are recorded. No retrieved candidates, inference scores, or model outputs feed the choice.
- Freeze V2 in a new runtime folder and independently scan the complete source JSONL. Compare every unchanged gold case against V1. If inconsistent, do not start inference.

The original paired evaluation method, identical models, generation constraints, metrics, evidence/citation policy and retrieval arms are unchanged. Both arms get the same V2 questions. The runner compares the evaluator gold and spec hashes to the V2 calibration receipt. PASSED means the experiment ran to completion; it does not impose an accuracy or improvement threshold.

## Execution (Windows PowerShell)

From the development repository:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_pr05_08_v2.ps1"

Requires the accepted PR05 runtime, prior V1 source and failed run (the exact known hashes are checked). No new dependencies or model downloads. No rebuilding the index or rerunning the 32K long-context experiment. Outputs are separate timestamped calibration/evaluation directories, plus one evidence ZIP in Downloads. The V2 calibration report, V1 failure, V2 frozen oracle, all 72 evaluation cases and the evaluation report are included if produced.

## Interpretation

This is a source-derived, corpus-calibrated benchmark, not independent historical ground truth. V1 failed before predictions; revision is not based on errors from a tested arm. Report both V1 and V2 and explicitly document the five case changes in the final report. Quantitative comparisons must be based on actual V2 results. Unit tests use synthetic / mocked cases and are not reported as full-corpus evaluation.
