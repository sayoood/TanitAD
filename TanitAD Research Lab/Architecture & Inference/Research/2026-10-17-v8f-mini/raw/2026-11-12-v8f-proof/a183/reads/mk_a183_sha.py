"""mk_a183_sha.py -- ADD183 sha table of the four EVALUATED checkpoints = the cfg-stripped export of each pulled run (a183_cfg_export.py: the port trainer wrote two B2 cfg fields, wm_aux / w_wm_aux, that the pinned
model class refuses; they are dropped, every tensor bit-equal; CFG_EXPORT.json PASS). Keys ACX_INTW_s0 ... as box2_a183_queue.py reads them.
  (no argument)  refuses unless the four exports exist, their CFG_EXPORT.json says PASS, trained sha == RUN_RECORD ckpt_sha256 and the export hashes to A183_SHA.json (exit 0 ok, 2 otherwise)
  --write        writes A183_SHA.json from the exports on disk; refuses to overwrite a table that disagrees with the files
Roots: $A183_RUNS (default C:/Users/Admin/v8proof_runs, folders A183_<RUN>), $A183_EXPORTS (default C:/Users/Admin/v8proof_reads_a183/exports)."""
import hashlib, json, os, sys
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "A183_SHA.json")
RUNS = os.environ.get("A183_RUNS", "C:/Users/Admin/v8proof_runs"); EXP = os.environ.get("A183_EXPORTS", "C:/Users/Admin/v8proof_reads_a183/exports")
NAMES = ("INTW_s0", "CTLrW_s0", "INTW_s1", "CTLrW_s1")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def path(r): return "%s/%s/ckpt_cfgstripped.pt" % (EXP, r)
def table():
    t = {}
    for r in NAMES:
        if not os.path.exists(path(r)): return None, "ABSENT export " + r
        ce = json.load(open("%s/%s/CFG_EXPORT.json" % (EXP, r)))
        rr = json.load(open("%s/A183_%s/RUN_RECORD.json" % (RUNS, r)))["ckpt_sha256"]
        if not ce.get("PASS") or ce.get("trained_sha256") != rr: return None, "CFG_EXPORT not PASS or trained sha != RUN_RECORD for " + r
        if sha(path(r)) != ce["evaluated_sha256"]: return None, "export file differs from CFG_EXPORT.json for " + r
        t["ACX_" + r] = ce["evaluated_sha256"]
    return t, None
if "--write" in sys.argv:
    t, err = table()
    if t is None: print(err); sys.exit(2)
    if os.path.exists(T) and json.load(open(T)) != t: print("REFUSED: A183_SHA.json exists and differs from the files on disk"); sys.exit(2)
    json.dump(t, open(T, "w", newline="\n"), indent=1); print("WROTE", T, len(t)); sys.exit(0)
if not os.path.exists(T): print("NO-TABLE"); sys.exit(2)
S = json.load(open(T))
if sorted(S) != sorted("ACX_" + r for r in NAMES): print("TABLE-KEYS-WRONG"); sys.exit(2)
t, err = table()
if t is None or t != S: print(err or "MISMATCH"); sys.exit(2)
print("OK", len(S))
