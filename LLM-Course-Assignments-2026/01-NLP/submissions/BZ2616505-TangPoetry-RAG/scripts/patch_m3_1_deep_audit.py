from pathlib import Path
import shutil
import datetime

path = Path("scripts/audit_m3_1_deep_profile.py")
source = path.read_text(encoding="utf-8-sig")

replacements = {
    'for item in sorted(longest, reverse=True)[:10]:':
    'for item in sorted(longest, key=lambda x: (x[0], x[1] or "", x[2] or "", x[3] or ""), reverse=True)[:10]:',

    'for c in read_jsonl(V11 / "candidate_memberships.jsonl"):':
    'for c in read_jsonl(V1 / "work_candidates.jsonl"):'
}

updated = source

for old, new in replacements.items():
    if old in updated:
        if updated.count(old) != 1:
            raise RuntimeError(
                f"Unexpected occurrence count: {old}"
            )
        updated = updated.replace(old, new, 1)
    elif new not in updated:
        raise RuntimeError(
            f"Expected source line not found: {old}. No modification made."
        )

if updated == source:
    print("Both fixes already present.")
else:
    backup = path.with_name(
        path.name + ".bak_" +
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    shutil.copy2(path, backup)
    compile(updated, str(path), "exec")
    path.write_text(updated, encoding="utf-8")
    print("Patch successful.")
    print("Backup:", backup)

print("Syntax check: PASS")
print("Candidate source: V1/work_candidates.jsonl")
print("Original datasets: NOT MODIFIED")
