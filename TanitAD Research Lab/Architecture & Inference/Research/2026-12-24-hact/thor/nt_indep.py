"""Independent recount of H-HACT2-20: PDMS off the official devkit rows alone, with its own formula and its own bootstrap; no code of the reader."""
import csv, glob, os, pickle, sys
import numpy as np
O = "/home/nvidia/hact/work_nt/official_free/"
def rows(f):
    r = [q for q in csv.DictReader(open(f)) if q["token"] not in ("average", "average_all_frames")]; return {q["token"]: q for q in r}
print("columns", list(csv.DictReader(open(O + "Tf0P_nts0.csv")).fieldnames))
new = {k: rows(O + f"{k}.csv") for k in ("Tf0P_nts0", "Tf0B_nts0", "Tf0B_nts1")}
old = ["/home/nvidia/hact/work_nt/official2/Tf0_nts0.csv", "/home/nvidia/hact/work_nt/official2/Tf0_nts1.csv"]
ref = {os.path.basename(f)[:-4]: rows(f) for f in sorted(old)}
D = np.load("/home/nvidia/hact/work_nt/pack_nts0.npz")
tok, log = D["token"].astype(str), D["log"].astype(str); print(len(tok), "scenes", len(set(log)), "logs")
def S(r):
    g = lambda k: np.array([float(r[t][k]) for t in tok]); nc, dac, ttc, c, ep = (g(k) for k in ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "comfort", "ego_progress")); s = nc * dac * (5 * ttc + 2 * c + 5 * ep) / 12; assert np.abs(s - g("score")).max() < 1e-6, np.abs(s - g("score")).max(); return np.stack([100 * s, 100 * nc, 100 * dac, 100 * ttc, 100 * c, 100 * ep], 1)
R = np.mean([S(r) for r in ref.values()], 0); P = S(new["Tf0P_nts0"]); B = (S(new["Tf0B_nts0"]) + S(new["Tf0B_nts1"])) / 2
u, inv = np.unique(log, return_inverse=True); n = np.bincount(inv); w = np.random.default_rng(77).multinomial(len(u), np.ones(len(u)) / len(u), 4000)
print("Tf0", R.mean(0).round(3), "P", P.mean(0).round(3), "B", B.mean(0).round(3), "| B per seed", S(new["Tf0B_nts0"])[:, 0].mean().round(3), S(new["Tf0B_nts1"])[:, 0].mean().round(3))
for name, x in (("P - Tf0", P - R), ("B - Tf0", B - R), ("B - P", B - P)):
    s = np.stack([np.bincount(inv, x[:, j]) for j in range(6)], 1); q = np.percentile(w @ s / (w @ n)[:, None], [2.5, 97.5], axis=0); print(name, " ".join(f"{k} {x[:, j].mean():+.3f} [{q[0, j]:+.3f}, {q[1, j]:+.3f}]" for j, k in enumerate(("PDMS", "NC", "DAC", "TTC", "C", "EP"))))
