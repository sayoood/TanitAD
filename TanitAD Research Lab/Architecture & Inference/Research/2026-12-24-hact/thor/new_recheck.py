"""new_recheck.py: NAVSIM's scorer again on the planner's 149 plans of the 86 new moments the launch check will draw, against the scores in the pack: they must be the same to the last bit. The records come from a union folder:
work2/mc_all/<recording>/<main|new> -> the records of the official scenes and those of the new moments."""
import json, os, sys
import numpy as np
H = "/home/nvidia/hact/"; sys.path[:0] = [H + "tree_nf/stack/scripts", H + "tree_nf/stack"]; MC, NEW, ALL = os.environ["MC"], H + "open/new/mc_check", H + "work2/mc_all"
for tag, root in (("main", MC), ("new", NEW)):
    for g in os.listdir(root):
        k = os.path.join(root, g)
        kinds = [x for x in os.listdir(k) if os.path.isdir(os.path.join(k, x))] if os.path.isdir(k) else []
        if g == "metadata" or not kinds: continue
        assert len(kinds) == 1, (g, kinds)
        os.makedirs(os.path.join(ALL, g), exist_ok=True); p = os.path.join(ALL, g, tag)
        if not os.path.islink(p): os.symlink(os.path.join(k, kinds[0]), p)
os.environ["HACT_METRIC_CACHE"] = ALL
import hact2_gate as G
z = np.load(H + "work2/pack2_o.npz"); P = {k: z[k] for k in ("token", "log", "fan", "terms")}; want = set(json.load(open(H + "open/new/check.json"))["tokens"])
i = np.flatnonzero(np.isin(P["token"].astype(str), sorted(want))); y = G.relabeller()(P, i); d = np.abs(np.nan_to_num(y, nan=9.0) - P["terms"][i])
j = np.roll(i, 1); print("ZZRECHECK scenes", len(i), "largest difference %.2g" % d.max(), "| control, the scores of the scene before: %.3f" % np.abs(np.nan_to_num(y, nan=9.0) - P["terms"][j]).max(), "| union folder", len(os.listdir(ALL)), "recordings")
