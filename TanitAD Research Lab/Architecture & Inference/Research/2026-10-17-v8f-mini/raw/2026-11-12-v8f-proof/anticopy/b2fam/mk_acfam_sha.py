"""mk_acfam_sha.py -- writes ACFAM_SHA.json (key ACX_<ARM>_s<m> -> sha256 of the evaluated ckpt) from C:/Users/Admin/v8proof_reads/INPUTS_LIST.json; refuses unless all 11 runs are present and the files hash to it."""
import hashlib, json, sys, os
L = json.load(open("C:/Users/Admin/v8proof_reads/INPUTS_LIST.json"))
want = ["RKHI_s0", "CTL_s0", "AXRK_s0", "AX1_s0", "CTLb_s0", "RKHI_s1", "CTL_s1", "AXRK_s1", "AX1_s1", "RKLO_s0", "RKLO_s1"]
miss = [r for r in want if r not in L]
if miss: print("MISSING", miss); sys.exit(2)
out = {}
for r in want:
    h = hashlib.sha256(open(L[r]["ckpt"], "rb").read()).hexdigest()
    if h != L[r]["sha256"]: print("SHA-MISMATCH", r); sys.exit(2)
    arm, s = r.rsplit("_s", 1); out["ACX_%s_s%s" % (arm, s)] = h
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ACFAM_SHA.json"), "w"), indent=1); print("OK", len(out))
