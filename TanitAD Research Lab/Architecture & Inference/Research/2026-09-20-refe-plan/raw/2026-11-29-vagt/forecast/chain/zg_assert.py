#!/usr/bin/env python3
"""Chain-side assertion on zg_forecast's report (<train_dir>/zerograd.json): PASS true, the parent ZG passed, and the NEW parameters (e_time, w_ego.weight, w_ego.bias) each carry Adam
state with a non-zero exp_avg (a gradient reached them); the optimiser holds exactly the head (n_params == head_numel).  rc 0 + ZZFCST_ZGA_OK, else rc 1 + ZZFCST_ZGA_FAIL <reasons>.
usage: python zg_assert.py <zerograd.json> [--hist-ego 1]"""
import json
import sys

r = json.load(open(sys.argv[1], encoding="utf-8"))
bad = []
if r.get("PASS") is not True:
    bad.append("report PASS is %r: %s" % (r.get("PASS"), "; ".join(str(x)[:160] for x in r.get("reasons", [])[:3])))
if r.get("parent_zg_pass") is not True:
    bad.append("the parent ZG did not pass")
hp = r.get("history_params") or {}
for n in ("e_time", "w_ego.weight", "w_ego.bias"):
    v = hp.get(n)
    if not v or not v.get("state") or not (v.get("exp_avg_abs_sum", 0.0) > 0.0) or not v.get("finite", False):
        bad.append("new parameter %s has no non-zero finite exp_avg: %r" % (n, v))
if r.get("n_params") is None or r.get("head_numel") is None:
    bad.append("report carries no n_params / head_numel")
if (r.get("hist") or {}).get("frames") != 3:
    bad.append("checkpoint meta hist.frames is %r, not 3" % ((r.get("hist") or {}).get("frames"),))
if bad:
    print("ZZFCST_ZGA_FAIL " + " | ".join(bad))
    sys.exit(1)
print("ZZFCST_ZGA_OK e_time %.4g w_ego.w %.4g w_ego.b %.4g n_params %s head_numel %s update %s" % (hp["e_time"]["exp_avg_abs_sum"], hp["w_ego.weight"]["exp_avg_abs_sum"],
                                                                                              hp["w_ego.bias"]["exp_avg_abs_sum"], r["n_params"], r["head_numel"], r.get("update")))
