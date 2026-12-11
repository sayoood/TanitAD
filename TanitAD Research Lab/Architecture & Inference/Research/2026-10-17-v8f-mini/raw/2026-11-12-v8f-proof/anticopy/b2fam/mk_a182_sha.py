"""mk_a182_sha.py -- ADD182 sha table of the two evaluated checkpoints (the trained train/ckpt_last.pt of each pulled run; the pinned class loads them directly, see CFG_EXPORT.json).
  (no argument)  refuses unless both checkpoints exist and hash to A182_SHA.json (exit 0 = ok, exit 2 = mismatch or absent)
  --write        writes A182_SHA.json from the pulled checkpoints on disk; refuses to overwrite a table that disagrees with the files; also asserts each hash equals its RUN_RECORD.json ckpt_sha256
Root of the pulled runs: $A182_RUNS or C:/Users/Admin/v8proof_runs (folders A182_<RUN>)."""
import hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "A182_SHA.json")
RUNS = os.environ.get("A182_RUNS", "C:/Users/Admin/v8proof_runs")
NAMES = ("U2D10_s0", "U2D30_s0")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def path(r): return "%s/A182_%s/train/ckpt_last.pt" % (RUNS, r)
if "--write" in sys.argv:
    t = {}
    for r in NAMES:
        if not os.path.exists(path(r)): print("ABSENT", r); sys.exit(2)
        t["ACX_" + r] = sha(path(r))
        rr = json.load(open("%s/A182_%s/RUN_RECORD.json" % (RUNS, r)))["ckpt_sha256"]
        if rr != t["ACX_" + r]: print("RUN_RECORD sha differs", r); sys.exit(2)
    if os.path.exists(T) and json.load(open(T)) != t: print("REFUSED: A182_SHA.json exists and differs from the files on disk"); sys.exit(2)
    json.dump(t, open(T, "w", newline="\n"), indent=1); print("WROTE", T, len(t)); sys.exit(0)
if not os.path.exists(T): print("NO-TABLE"); sys.exit(2)
S = json.load(open(T))
if sorted(S) != sorted("ACX_" + r for r in NAMES): print("TABLE-KEYS-WRONG"); sys.exit(2)
for k, v in S.items():
    r = k.replace("ACX_", ""); p = path(r)
    if not os.path.exists(p) or sha(p) != v: print("MISMATCH", r); sys.exit(2)
print("OK", len(S))
