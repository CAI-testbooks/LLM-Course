import ast
import shutil
import datetime
from pathlib import Path

p = Path("scripts/build_m3_3_1_candidate_gap.py")
source = p.read_text(encoding="utf-8-sig")

marker = "# M3_3_1_PATH_KEY_COMPATIBILITY"

if marker not in source:

    tree = ast.parse(source)

    refs = set()
    ref_nodes = []

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == "paths"
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            refs.add(node.slice.value)
            ref_nodes.append(node)

    if not ref_nodes:
        raise RuntimeError("No literal paths[] references found.")

    first_ref = min(ref_nodes, key=lambda n: n.lineno)

    aliases = tuple(sorted(refs))

    alias_code = f'''
{marker}
_required_path_keys = {aliases!r}

_added_path_aliases = []

for _key in _required_path_keys:
    _filename = _key + ".jsonl"

    if _key not in paths and _filename in paths:
        paths[_key] = paths[_filename]
        _added_path_aliases.append((_key, _filename))

_unresolved_path_keys = [
    _key for _key in _required_path_keys
    if _key not in paths
]

if _unresolved_path_keys:
    raise RuntimeError(
        "Unresolved paths dictionary keys: "
        + repr(_unresolved_path_keys)
    )

print("Path key compatibility: PASS")
print("Aliases added:", _added_path_aliases)
'''

    lines = source.splitlines(keepends=True)
    lines.insert(first_ref.lineno - 1, alias_code + "\n")

    updated = "".join(lines)
    compile(updated, str(p), "exec")

    backup = p.with_name(
        p.name + ".bak_before_key_compat"
    )

    if backup.exists():
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = p.with_name(p.name + ".bak_" + stamp)

    shutil.copy2(p, backup)
    p.write_text(updated, encoding="utf-8")

    print("Compatibility patch: PASS")
    print("Backup:", backup)

else:
    print("Compatibility patch already exists.")

# Final syntax check
ast.parse(p.read_text(encoding="utf-8-sig"))
print("Python syntax: PASS")
