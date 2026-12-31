"""Gate F (MM; written 2026-11-29 16:23Z, BEFORE ttcveto/ANALYSE_DONE existed). Applies DESIGN_DRAFT_VAGT.md's committed outcomes mechanically.
Clarification committed with this script (the draft left it open): a variant qualifies if EITHER ranking (agg32, pdac*p_ep) meets the bar on
checker nc_ttc; the head's pre-registered ranking is the qualifying ranking with the larger point estimate for the variant that decides the
outcome. Picking the larger of two on navtest is a small optimistic selection; it is stated in the verdict, and the head's own read still
needs a replicate seed (H-ESTIM-SEED-1).
  outcome 1: variant a: CI-lo > 0 and point >= +0.8 (some ranking)  -> build box + velocity head, CV forecast first
  outcome 2: not 1, and variant d: CI-lo > 0 and point >= +0.8      -> head must predict the 8-step future
  outcome 3: otherwise                                              -> do not build; read the decomposition
Controls 1-4 must all PASS (controls_pass.ALL) or the gate is VOID.

AMENDMENT 1 (MM 2026-11-29 ~16:52Z; the TTC dump had NOT written a single part: its first waiter never launched a shard because of a
carriage-return path bug (a backslash-r in a plain string), and the relaunch at 16:44Z runs the phantom-patched dump). NAVSIM's metric cache puts a track seen in only ONE 2 Hz frame
at EVERY step, t0 included, so variants a / d (agent set = cache step 0) contain phantoms no t0 camera frame can show (16 / 16 checked,
vagt/build/diag_t0set.py). The DECIDING cells are therefore a0 / d0 (agents annotated in the t0 frame); a / d are reported beside them.
Same bar, same rankings, same order. Controls now include 5 (phantom monotonicity) inside controls_pass.ALL. v1 kept as gate_f_v1.py."""
import json, sys

F = "E:/Projects/TanitAD-artifacts/ttcveto/TTC_FEASIBILITY.json"
r = json.load(open(F, encoding="utf-8"))
BAR = 0.8
RANKS = ("agg32", "pdac*p_ep")
out = {"source": F, "controls_pass": r["controls_pass"], "phantoms": r.get("phantoms"), "amendment": 1, "cells": {}}
for v in ("a0", "d0", "a", "d", "c"):
    for rk in RANKS:
        c = r["cells"][f"nc_ttc|{rk}|{v}"]
        p = c["pdms"]
        out["cells"][f"{v}|{rk}"] = {"point": p["point"], "lo": p["lo"], "hi": p["hi"], "share": c.get("share_of_ceiling"),
                                     "n_switched": c["n_switched"], "better": c["n_switched_better"], "worse": c["n_switched_worse"]}


def qual(v):
    q = [(out["cells"][f"{v}|{rk}"]["point"], rk) for rk in RANKS
         if out["cells"][f"{v}|{rk}"]["lo"] > 0 and out["cells"][f"{v}|{rk}"]["point"] >= BAR]
    return max(q)[1] if q else None


if not r["controls_pass"].get("ALL"):
    out["outcome"] = "VOID (controls did not all pass)"
elif qual("a0"):
    out["outcome"] = 1; out["ranking"] = qual("a0"); out["decided_by"] = "a0"
elif qual("d0"):
    out["outcome"] = 2; out["ranking"] = qual("d0"); out["decided_by"] = "d0"
else:
    out["outcome"] = 3
json.dump(out, open("E:/Projects/TanitAD-artifacts/agentlab/GATE_F.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
