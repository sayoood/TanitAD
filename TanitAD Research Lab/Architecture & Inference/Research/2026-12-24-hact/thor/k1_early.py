"""Early K1: the planner's own picks in the finished parts against the devkit's banked navtest rows (no HAct involved)."""
import csv, glob, sys, numpy as np
W = "/home/nvidia/hact/work_nt/"; N = "/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv/scores_navtest/"; B = "/home/nvidia/r8ns/nt/thor_read/r10rlv_s0/navtest/rrv/bridge_navtest/"
for s, arm in (("nts0", "R8_LEGAL"), ("nts1", "R8_LEGAL_s1")):
    fs = sorted(glob.glob(W + f"fan_sh/{s}.*/part_*.npz"))
    if not fs: continue
    z = [np.load(f) for f in fs]; F = {k: np.concatenate([q[k] for q in z]) for k in ("token", "fan", "pick", "terms")}
    rows = {q["token"]: q for q in csv.DictReader(open(N + f"r8nt_rrv_{arm}/r8nt_rrv_{arm}.csv"))}; seam = np.load(B + f"seam_{arm}.npz"); at = {t: i for i, t in enumerate(seam["token"].tolist())}
    n = len(F["token"]); i = np.arange(n); t = F["terms"][i, F["pick"]].astype(float); kn = F["fan"][i, F["pick"]]
    o = np.array([[float(rows[k][c]) for c in ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "comfort", "ego_progress", "score")] for k in F["token"].tolist()])
    pd = t[:, 0] * t[:, 1] * (5 * t[:, 4] + 5 * t[:, 2] + 2 * t[:, 3]) / 12; d = 100 * np.abs(np.concatenate([t, pd[:, None]], 1) - o)
    dk = np.abs(kn - seam["knots"][[at[k] for k in F["token"].tolist()]]).max((1, 2))
    print(s, "scenes", n, "| plans equal to the banked run in", int((dk == 0).sum()), "largest metres", float(dk.max()), "| score differences in points: largest", d.max(0).round(6).tolist(), "scenes off by more than 0.01:", int((d.max(1) > 0.01).sum()), "| score off:", int((d[:, 5] > 0.01).sum()))
    for j in np.argsort(-d.max(1))[:5]: print("   ", F["token"][j], "ours", t[j].round(5).tolist(), "devkit", o[j].round(5).tolist())
