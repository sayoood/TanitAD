"""Gate F2 (MM 2026-11-29 ~19:10Z, written BEFORE any F2 dump part existed). Rule as committed in make_mft.py's docstring:
deciding cells nc_ttc|{agg32, pdac*p_ep}|d0m (MAP-FREE checker, t0-annotated agents, true future), gate F's bar CI-lo > 0 and point >= +0.8.
Outcome 2 STANDS iff some ranking qualifies on d0m (ranking = the qualifying one with the larger point); else the VAGT build stops at the map
term. VOID unless the merge (control 6) and controls 1-5 all PASS. a0m and the real-map d0 are reported beside."""
import json

F = "E:/Projects/TanitAD-artifacts/ttcveto/mft/TTC_FEASIBILITY.json"
r = json.load(open(F, encoding="utf-8"))
mg = json.load(open("E:/Projects/TanitAD-artifacts/ttcveto/mft/MERGE_F2.json", encoding="utf-8"))
RANKS = ("agg32", "pdac*p_ep")
out = {"source": F, "merge_control_6": mg, "controls_pass": r["controls_pass"], "cells": {}}
for v in ("d0m", "a0m", "d0", "a0", "c"):
    for rk in RANKS:
        c = r["cells"][f"nc_ttc|{rk}|{v}"]; p = c["pdms"]
        out["cells"][f"{v}|{rk}"] = {"point": p["point"], "lo": p["lo"], "hi": p["hi"], "share": c.get("share_of_ceiling"),
                                     "dDAC": c["dac"], "dTTC": c["ttc"], "dNC": c["nc"], "dEP": c["ep"], "n_switched": c["n_switched"]}
q = [(out["cells"][f"d0m|{rk}"]["point"], rk) for rk in RANKS if out["cells"][f"d0m|{rk}"]["lo"] > 0 and out["cells"][f"d0m|{rk}"]["point"] >= 0.8]
if not (mg["PASS"] and r["controls_pass"].get("ALL")):
    out["outcome"] = "VOID"
elif q:
    out["outcome"] = "OUTCOME 2 STANDS (map-free)"; out["ranking"] = max(q)[1]
else:
    out["outcome"] = "STOP AT THE MAP TERM"
json.dump(out, open("E:/Projects/TanitAD-artifacts/ttcveto/mft/GATE_F2.json", "w", encoding="utf-8"), indent=1)
print(json.dumps({k: out[k] for k in ("outcome", "controls_pass")}), out.get("ranking"))
