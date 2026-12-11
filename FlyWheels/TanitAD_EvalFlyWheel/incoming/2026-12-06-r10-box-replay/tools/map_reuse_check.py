"""MM 2026-12-06: may a map overfit record bound at one commit be reused at another? launch_gate.judge_closure recomputes every recorded module
(and probed module) git blob AT THE LAUNCH COMMIT and refuses one changed or absent blob. This runs the same comparison against a launch tree.
Usage: python map_reuse_check.py <map_closure.json> <launch tree dir>    -> prints MAP-REUSE-OK or MAP-REUSE-REFUSED (last line)."""
import hashlib
import json
import sys
from pathlib import Path

c = json.load(open(sys.argv[1], encoding="utf-8"))
tree = Path(sys.argv[2])
bad = []
for rel, blob in [*c.get("modules", []), *c.get("probed", [])]:
    p = tree / rel
    if not p.is_file():
        bad.append(("absent", rel))
        continue
    b = p.read_bytes()
    if hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() != blob:
        bad.append(("changed", rel))
ROOTS = ("stack", "taniteval", "stack/scripts", "tools")      # launch_gate._CLOSURE_IMPORT_ROOTS (+ the script's own dir, as judge_closure adds)
extra = [(tree / str(c.get("script") or "")).parent] if c.get("script") else []
for name in c.get("absent", []):
    parts = [x for x in name.split(".") if x]
    for base in [*(tree / r for r in ROOTS), *extra]:
        q = base.joinpath(*parts) if parts else None
        if q is not None and any(x.is_file() for x in (q.parent / (q.name + ".py"), q / "__init__.py")):
            bad.append(("absent_now_present", name))
            break
print("modules", len(c.get("modules", [])), "probed", len(c.get("probed", [])), "absent_names", len(c.get("absent", [])), "bad", bad[:10])
print("MAP-REUSE-OK" if not bad else "MAP-REUSE-REFUSED")
