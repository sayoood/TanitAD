"""STUB of vagt_check_run / extras / fixture_setup, for the chain-LOGIC test only (markers, resume, waits, sha gate). Computes nothing."""
import hashlib, json, os, sys
from pathlib import Path
a = sys.argv[1:]
def opt(k):
    return a[a.index(k) + 1] if k in a else None
c = a[0]
if c == "preflight": print("stub preflight ok")
elif c in ("tokens-first-sorted", "det-spec", "external", "p2controls", "quality"): Path(opt("--out")).write_text("{}" if c != "tokens-first-sorted" else "t\n"); print("stub", c)
elif c == "make-spec": Path(opt("--out")).write_text(json.dumps({"stub": 1})); print("stub spec")
elif c == "bits":
    d = Path(opt("--out")); d.mkdir(parents=True, exist_ok=True); i, n = opt("--shard").split("/"); (d / f"DONE_{i}of{n}").write_text("x"); print("stub bits", i, n)
elif c == "calibrate":
    o = Path(opt("--out")); o.write_text(json.dumps({"navtest_allowed": os.environ.get("STUB_CALNULL") != "1"}, indent=1))
    o.with_name("CALIB.sha256").write_text(hashlib.sha256(o.read_bytes()).hexdigest() + " *CALIB.json\n"); print("stub calib")
elif c == "controls": Path(opt("--out")).write_text("{}")
elif c == "read": Path(opt("--out")).write_text('{"outcome": "stub"}'); Path(opt("--out")).with_name("picks_navtest.npz").write_bytes(b"x"); print("stub read")
else:   # fixture_setup <fx> <dd> <markers>
    fx, dd, mk = map(Path, a[:3])
    for d in (fx, dd, mk): d.mkdir(parents=True, exist_ok=True)
    for h in ("s0", "s1", "shuf"):
        for s in ("hc40", "navtest", "navtest_det"): (dd / f"{s}__{h}.npz").write_bytes(b"x")
    for m in ("DUMP_HC40_ASM", "DUMP_NT_ASM", "DUMP_NT_DET", "DUMP_ALL"): (mk / f"{m}.DONE").write_text("x")
