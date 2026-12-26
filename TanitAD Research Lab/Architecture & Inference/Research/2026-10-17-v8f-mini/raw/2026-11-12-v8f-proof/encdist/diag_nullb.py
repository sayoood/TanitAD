"""diag_nullb.py -- null-B of every ADD175 arm (MID), with its interval and name (coordinator diagnostic, decides nothing)."""
import json
for arm in ("E0", "E1_s0", "E1_s1", "EP_s0"):
    d = json.load(open(f"D:/tanitad/encdist/run/read/{arm}/ARM173_MID-DEP-8x20.json"))["section6"]
    nb, pb, sb = d["null_B"], d["planted_B"], d["sanity_B"]
    print(arm, "null_B", {k: nb[k] for k in nb if k in ("delta", "ci", "lo", "hi", "name", "PASS", "perm_max")}, "| planted", round(pb["delta"], 4), pb["PASS"], "| sanity", round(sb["delta"], 4), sb["PASS"])
