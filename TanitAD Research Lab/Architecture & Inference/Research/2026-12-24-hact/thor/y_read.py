"""The reading of card H-HACT2-24. Official per-scene score on the simulated scenes, paired bootstrap over recordings (B 2,000, 95 %)."""
import csv, glob, json, sys
import numpy as np
from y_com import *
TERMS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance", "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort")


def rows(files):
    out = {}
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            if not r["token"].startswith("extended_pdm_score"):
                assert r["token"] not in out and r["valid"] in ("True", "true", "1"), (f, r["token"])
                out[r["token"]] = r
    return out


def arm(a):
    fs = sorted(glob.glob(W + f"scores/{a}_k*/score_{a}_k*__navhard_two_stage.csv")); assert len(fs) == (1 if REH or a == "CTL" else 6), (a, fs)
    return rows(fs)


z = np.load(W + "in.npz"); tok, log, I = z["token"].tolist(), z["log"].astype(str), z["swap_i"]; N = len(tok)
ref = {a: rows(glob.glob(NR + f"scores_navhard_thor/{a}_THOR/*__navhard_two_stage.csv")) for a in ("PRIOR_ha0p", "R8_LEGAL")}
R = {"HAct 2 alone": arm("HACT"), "echo": arm("ECHO"), "swapped": arm("SWAP"), "holding": ref["PRIOR_ha0p"], "planner": ref["R8_LEGAL"]}
for a, r in R.items():
    assert all(t in r for t in tok), "a scene has no official row: " + a
S = {a: 100 * np.array([float(r[t]["score"]) for t in tok]) for a, r in R.items()}; assert all(np.isfinite(v).all() for v in S.values())
# control: the scorer repeats the stored rows
c = arm("CTL"); dif, cells = 0.0, 0
for t, r in c.items():
    for k, v in r.items():
        if k in ("", "token", "valid"):
            continue
        w = ref["PRIOR_ha0p"][t][k]; assert (v == "") == (w == ""), (t, k)
        if v:
            dif = max(dif, abs(float(v) - float(w))); cells += 1
assert dif < 1e-6, f"the scorer does not repeat the stored rows: {dif}"


def boot(lg, x):
    u = np.unique(lg); by = [np.flatnonzero(lg == q) for q in u]; s = np.array([x[i].sum() for i in by]); n = np.array([len(i) for i in by], float)
    g = np.random.default_rng(0); d = g.integers(0, len(u), (2000, len(u))); v = s[d].sum(1) / n[d].sum(1)
    return [round(float(q), 3) for q in (x.mean(), *np.percentile(v, [2.5, 97.5]))]


J = {"scenes": N, "recordings": len(set(log)), "rehearsal": REH, "scorer control": {"rows": len(c), "cells": cells, "largest difference": dif}}
J["score"] = {a: boot(log, v) for a, v in S.items() if a != "swapped"}
J["terms, mean over the simulated scenes"] = {a: {k: round(float(np.mean([float(R[a][t][k + "_stage_two"]) for t in tok])), 4) for k in TERMS if all(R[a][t][k + "_stage_two"] != "" for t in tok)} for a in R if a != "swapped"}
d1, d2 = boot(log, S["HAct 2 alone"] - S["echo"]), boot(log, S["HAct 2 alone"] - S["holding"]); d3 = boot(log[I], S["swapped"][I] - S["HAct 2 alone"][I])
J["marks"] = {"1 HAct 2 alone - echo": [*d1, "PASS" if d1[1] >= 10 else "FAIL"], "2 HAct 2 alone - holding the motion": [*d2, "PASS" if d2[1] >= 10 else "FAIL"], "3 other picture - own picture, on the swapped scenes": [*d3, "PASS" if d3[2] < 0 else "FAIL"]}
J["mark 3 levels"] = {"scenes": len(I), "own picture": boot(log[I], S["HAct 2 alone"][I]), "other picture": boot(log[I], S["swapped"][I])}
J["beside"] = {"HAct 2 alone - planner": boot(log, S["HAct 2 alone"] - S["planner"]), "echo - holding": boot(log, S["echo"] - S["holding"])}
off = z["off_path_m"]; bins = {}
for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9)):
    w = (off >= lo) & (off < hi)
    if w.sum() > 1:
        bins[f"{lo} to {hi if hi < 1e8 else 'more'} m"] = {"scenes": int(w.sum()), **{a: round(float(S[a][w].mean()), 2) for a in S if a != "swapped"}, "HAct 2 - echo": boot(log[w], (S["HAct 2 alone"] - S["echo"])[w])}
J["by how far the car stands from the recorded path"] = bins
J["controls"] = {"echo largest difference on D, m": float(np.load(W + "plan_echo.npz")["ctl"])}
for n, f in (("navtest picks", "picks.json"), ("encoder, processor against graphics card", "enc.json")):
    J["controls"][n] = json.load(open(Y + "ctl/" + f)) if os.path.exists(Y + "ctl/" + f) else "PENDING (y_enc.py waits for the graphics card's numbers)"
json.dump(J, open(W + "read.json", "w"), indent=1); print(json.dumps(J, indent=1))
ok = all(v[-1] == "PASS" for v in J["marks"].values()); enc = J["controls"]["encoder, processor against graphics card"]
print("ZZEGOY_READ" + (" (REHEARSAL, not a result)" if REH else ""), "DRIVES BY WHAT IT SEES:", "YES" if ok else "NO", "|", " | ".join(f"mark {k.split()[0]} {v[-1]} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in J["marks"].items()),
      "| score HAct2 %.2f echo %.2f holding %.2f planner %.2f" % tuple(J["score"][a][0] for a in ("HAct 2 alone", "echo", "holding", "planner")), "| scorer control", dif, "| encoder control", "pending" if isinstance(enc, str) else enc["largest difference"])
