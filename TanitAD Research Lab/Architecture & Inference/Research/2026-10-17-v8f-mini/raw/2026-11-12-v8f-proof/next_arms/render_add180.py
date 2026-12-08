#!/usr/bin/env python3
"""render_add180.py -- dry render of the 2 ADD180 (draft) arm argvs with pod paths, through a180_chain.render_arm itself (one rule, no copy).
Source = the pod's ADD156 CTL_s0 argv pulled to next_arms/pulled. Pure text; touches no pod, no GPU. Usage: python -I render_add180.py   (writes next_arms/dry_add180/)"""
import hashlib, importlib.util, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("a180_chain", os.path.join(HERE, "a180_chain.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PJ = json.load(open(os.path.join(HERE, "a180code", "PROBES_ADD180.json")))
C.PROBE, C.WSTR, C.PPATH = PJ["probes"], PJ["w"], PJ["probe_path"]
out = os.path.join(HERE, "dry_add180")
os.makedirs(out, exist_ok=True)
src = json.load(open(os.path.join(HERE, "pulled", "CTL_s0.argv.json")))["argv"]
rec = {}
for r in C.NAMES:
    s = C.SPEC[r]
    n = C.render_arm(r, src)
    json.dump({"run": r, "arm": s["arm"], "base": f"RH_s{s['base']}", "argv": n}, open(os.path.join(out, f"{r}.argv.json"), "w"), indent=1)
    rec[r] = {"tokens": len(n), "argv_sha256": hashlib.sha256(" ".join(n).encode()).hexdigest(), "added_tokens_vs_CTL_s0": sorted(set(n) - set(src)), "dropped_tokens_vs_CTL_s0": sorted(set(src) - set(n))}
json.dump(rec, open(os.path.join(out, "RENDER_ADD180.json"), "w"), indent=1)
print(json.dumps(rec, indent=1))
