from pathlib import Path
import shutil
import codecs

path = Path("scripts/validate_v1_1_contract_v0_2.py")

raw = path.read_bytes()
has_bom = raw.startswith(codecs.BOM_UTF8)
source = raw.decode("utf-8-sig")

old = "        path = v11_dir / filename\n"

new = '''        # Resolve V1.1 files using the canonical layered directory.
        relative_dirs = {
            "normalization_profiles": "normalization",
            "normalization_rules": "normalization",
            "normalization_results": "normalization",

            "text_segments": "segmentation",
            "segmentation_decisions": "segmentation",

            "candidate_decisions": "candidates",
            "candidate_memberships": "candidates",
            "candidate_relations": "candidates",

            "work_entities": "works",
            "work_versions": "works",
            "work_version_text_links": "works",
            "collection_memberships": "works",
            "work_relations": "works",

            "author_entities": "authors",
            "author_names": "authors",
            "author_name_entity_links": "authors",
            "attribution_assertions": "authors",

            "title_assertions": "titles",
            "evidence": "evidence",
        }

        relative_dir = relative_dirs.get(logical, "")
        canonical_path = (
            v11_dir / relative_dir / filename
            if relative_dir
            else v11_dir / filename
        )

        # Backward compatibility with the original flat layout.
        root_fallback = v11_dir / filename
        path = canonical_path if canonical_path.exists() else root_fallback
'''

count = source.count(old)

if count != 1:
    raise RuntimeError(
        f"Expected exactly one path-resolution statement; found {count}. "
        "No modification made."
    )

backup = path.with_name(
    path.name + ".bak_before_layered_paths"
)

if backup.exists():
    raise RuntimeError(
        f"Backup already exists: {backup}. "
        "No modification made."
    )

shutil.copy2(path, backup)

updated = source.replace(old, new, 1)

output = updated.encode("utf-8")
if has_bom:
    output = codecs.BOM_UTF8 + output

path.write_bytes(output)

compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")

print("Validator path resolution updated successfully.")
print(f"Backup: {backup}")
print(f"Updated: {path}")
print("Python syntax check: PASS")
print("No data files or schemas modified.")
