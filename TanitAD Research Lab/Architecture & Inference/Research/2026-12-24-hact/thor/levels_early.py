"""levels_early.py: mark 2 of card H-HACT2-28 (LEVELS SAY MORE) with the judge's own function (six_read.levels), before the nine sets of cameras are read. It changes nothing the judge reads or writes."""
import argparse, json, os, sys
H = os.environ.get("HACT_ROOT", "/home/nvidia/hact")
sys.path.insert(0, f"{H}/every")
import six_read as Q
import numpy as np
W = f"{H}/work2"
a = argparse.Namespace(levels_d=f"{W}/lev/lev_d.npz", levels_train=[f"{W}/pack2_train.npz={W}/lev/lev_train.npz", f"{W}/pack2_x.npz={W}/lev/lev_x.npz"])
z = np.load(f"{W}/pack2_d.npz", allow_pickle=False)
P = {k: z[k] for k in ("token", "log", "cmd", "v0")}
S = Q.same_scenes(Q.load(f"{W}/infer/Uf0_d_six.npz", "six"), P, "the reading with six cameras")
o, told = Q.levels(a, P, S, P["log"].astype(str))
json.dump(o, open(f"{W}/early_levels_Uf0.json", "w"), indent=1)
print(told)
print("lane changes", o["lane_changes"])
lev = {"places": all(o[f"place_{t}s"]["model_minus_table_m"][2] < 0 for t in (10, 20, 30)), "next": o["next"]["right_minus_table"][1] > 0, "names": all(o[k]["mean_over_names"]["difference"][1] > 0 for k in ("lat", "lon"))}
print("ZZLEVELS", lev, "MARK 2", "PASS" if all(lev.values()) else "FAIL")
