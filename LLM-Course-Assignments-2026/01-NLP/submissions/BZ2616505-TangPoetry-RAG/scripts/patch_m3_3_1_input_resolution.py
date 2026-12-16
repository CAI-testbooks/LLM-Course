from pathlib import Path
import shutil
import datetime

p = Path("scripts/build_m3_3_1_candidate_gap.py")
source = p.read_text(encoding="utf-8-sig")

old = '''def find_file(base, name):
    matches = list(base.rglob(name))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one {name}, found {len(matches)}: {matches[:5]}"
        )
    return matches[0]
'''

new = '''def find_file(base, name):
    # Priority 1: canonical file at the specified data root.
    preferred = base / name
    if preferred.is_file():
        return preferred

    # Priority 2: unique active file, excluding historical copies.
    excluded = {
        "evidence_review_round1",
        "reports",
        "archive",
        "archives",
        "backup",
        "backups",
        "audit",
        "audits"
    }

    matches = [
        item for item in base.rglob(name)
        if not any(
            part.lower() in excluded
            for part in item.relative_to(base).parts[:-1]
        )
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Cannot resolve canonical {name}. "
            f"Active matches: {matches[:10]}"
        )

    return matches[0]
'''

count = source.count(old)

if count != 1:
    raise RuntimeError(
        f"Expected one find_file function, found {count}. "
        "No modification made."
    )

backup = p.with_name(
    p.name + ".bak_before_path_fix"
)

if backup.exists():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = p.with_name(p.name + f".bak_{stamp}")

shutil.copy2(p, backup)

updated = source.replace(old, new, 1)
compile(updated, str(p), "exec")
p.write_text(updated, encoding="utf-8")

print("File resolution patched: PASS")
print("Canonical V1 root files have priority.")
print("Historical audit copies excluded from fallback.")
print("Syntax validation: PASS")
print("Backup:", backup)
