from pathlib import Path
import shutil
import datetime

path = Path("scripts/build_v1_1_normalization_catalog.py")

source = path.read_text(encoding="utf-8-sig")

old = 'return prefix + digest(namespace + "|" + key)[:32]'
new = 'return prefix + "-" + digest(namespace + "|" + key)[:32]'

count = source.count(old)

if count != 1:
    raise RuntimeError(
        f"Expected exactly one stable_id implementation, found {count}. "
        "No modification made."
    )

backup = path.with_name(
    path.name + ".bak_before_id_format"
)

if backup.exists():
    suffix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(
        path.name + f".bak_{suffix}"
    )

shutil.copy2(path, backup)

updated = source.replace(old, new, 1)

compile(updated, str(path), "exec")

path.write_text(updated, encoding="utf-8")

print("stable_id format fixed.")
print("NPR- and NRL- prefixes now include required hyphen.")
print("Python syntax: PASS")
print("Backup:", backup)
