"""mk_axc1d_sha.py -- AXC1D (ADD178) sha table of the two evaluated (i1-stripped) checkpoints.
  (no argument)  refuses unless both stripped checkpoints exist and hash to AXC1D_SHA.json (exit 0 = ok, exit 2 = mismatch or absent)
  --write        writes AXC1D_SHA.json from the stripped checkpoints on disk (pull_axc1d.sh calls it after the pod-verified pull); refuses to overwrite a table that disagrees with the files
Root of the pulled runs: $AXC1D_RUNS or C:/Users/Admin/v8proof_runs."""
import hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "AXC1D_SHA.json")
RUNS = os.environ.get("AXC1D_RUNS", "C:/Users/Admin/v8proof_runs")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def path(r): return "%s/%s/stripped/ckpt_stripped.pt" % (RUNS, r)
if "--write" in sys.argv:
    t = {}
    for r in ("AXC1D_s0", "AXC1D_s1"):
        if not os.path.exists(path(r)): print("ABSENT", r); sys.exit(2)
        t["ACX_" + r] = sha(path(r))
    if os.path.exists(T) and json.load(open(T)) != t: print("REFUSED: AXC1D_SHA.json exists and differs from the files on disk"); sys.exit(2)
    json.dump(t, open(T, "w", newline="\n"), indent=1); print("WROTE", T, len(t)); sys.exit(0)
if not os.path.exists(T): print("NO-TABLE"); sys.exit(2)
S = json.load(open(T))
for k, v in S.items():
    r = k.replace("ACX_", ""); p = path(r)
    if not os.path.exists(p) or sha(p) != v: print("MISMATCH", r); sys.exit(2)
print("OK", len(S))
