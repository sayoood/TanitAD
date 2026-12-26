"""Prints what RESULTS_HACT_NAVTEST.md needs from READ_NAVTEST.json: bars, levels, seeds, parts, controls, and every family row that is separated in some cell. usage: sum_nt.py READ_NAVTEST.json"""
import json, sys
R = json.load(open(sys.argv[1], encoding="utf-8")); f = lambda q: "%+.2f [%+.2f, %+.2f]" % (q["delta"], q["lo"], q["hi"]) if q.get("status") == "OK" else "not computed: " + str(q.get("reason"))[:90]
N = ("PDMS", "NC", "DAC", "TTC", "EP", "C"); print(R["outcome"], "->", R["next"]); print(R["n"], "worse:", R["bar2_separated_worse"]); print("controls", R["controls"]["pass"])
print("PL - planner", {n: f(R["bar1_PL_minus_planner"][n]) for n in N}); b = R["beside"]
for k in ("P_minus_planner", "B_minus_planner", "PL_minus_P", "PL_minus_B"): print(k, {n: f(b[k][n]) for n in N[:5]})
print("devkit", R["devkit"]); print("levels", {k: v for k, v in R["level"].items() if k in ("planner", "PL", "P", "B")}); print("seeds", {k: f(v) for k, v in b["every_seed_minus_planner"].items()})
print("picks changed", {k: round(v, 3) for k, v in b["picks_changed"].items()}); print("score 0", {k: round(100 * v, 2) for k, v in b["scenes_with_score_0"].items()}); print("room", round(b["best_plan_minus_planner"], 2)); print("level removed", {k: f(v) for k, v in b["levels_removed_PL"].items()})
for t in ("by_city", "by_distance_to_training"):
    for k, v in R[t].items(): print(t, k, v["scenes"], "scenes", v["logs"], "logs | planner", round(v["planner"], 2) if v["planner"] else None, "| PL - planner", f(v["PL_minus_planner"]))
c = R["controls"]; print("K1", c["K1_planner_against_banked"]); print("K2", c["K2_shared_scenes_logs_recordings"]); print("K3", c["K3_picks_changed_by_untrained"]); print("K4", c["K4_dating"]); print("K5", f(c["K5_cells_of_another_drive_minus_own"]), "| at 8x20", f(c["cells_at_8x20_minus_own"])); print("K6", c["K6_looked_up_against_devkit"])
def walk(q, p=""):
    if isinstance(q, dict):
        if "delta" in q and "lo" in q: yield p, q
        elif "status" in q and q.get("status") not in ("OK", "COMPUTED") and not any(isinstance(v, dict) for v in q.values()): yield p, q
        else:
            for k, v in q.items(): yield from walk(v, p + "/" + str(k))
F = {k: dict(walk(v)) for k, v in R["families"].items()}; ks = list(F); seen = 0
for r in F[ks[0]]:
    q = [F[k].get(r) or {} for k in ks]; w, g = sum(bool(x.get("separated_worse")) for x in q), sum(bool(x.get("separated_better")) for x in q); d = [x.get("delta") for x in q]
    if any(x is None for x in d): print("----", r, "|", str(q[0].get("reason"))[:150], "n", q[0].get("n")); continue
    seen += 1
    if w or g or "slices" not in r: print(("WORSE %d" % w if w else "       "), ("better %d" % g if g else "        "), r, "| base", [round(x["base_mean_error"], 4) if "base_mean_error" in x else None for x in q[:1]], "|", " ".join("%+.4g [%+.3g,%+.3g]" % (x["delta"], x["lo"], x["hi"]) for x in q))
print("family rows read", seen, "cells", ks)
