#!/usr/bin/env python3
"""render_add179.py -- dry render of the 5 ADD179 arm argvs (PREREG_V8F_PROOF_ADD179.md section 3) with pod paths, through
a179_chain.render_arm itself (one rule, no copy). Source = the pod's ADD156 CTL_s<b> argv pulled to next_arms/pulled (base 2 from CTL_s1).
Pure text; touches no pod, no GPU. Usage: python -I render_add179.py   (writes next_arms/dry_add179/)"""
import hashlib, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a179_chain", os.path.join(HERE, "a179_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "a179code", "PROBES_ADD179.json")))
C.PROBE, C.WSTR = PJ["probes"], PJ["w"]
out = os.path.join(HERE, "dry_add179")
os.makedirs(out, exist_ok=True)
rec = {}
for r in C.NAMES:
    s = C.SPEC[r]
    src = json.load(open(os.path.join(HERE, "pulled", f"CTL_s{min(s['base'], 1)}.argv.json")))["argv"]
    n = C.render_arm(r, src)
    json.dump({"run": r, "arm": s["arm"], "base": f"RH_s{s['base']}", "argv": n}, open(os.path.join(out, f"{r}.argv.json"), "w"), indent=1)
    rec[r] = {"tokens": len(n), "argv_sha256": hashlib.sha256(" ".join(n).encode()).hexdigest()}
json.dump(rec, open(os.path.join(out, "RENDER_ADD179.json"), "w"), indent=1)
print(json.dumps(rec, indent=1))
