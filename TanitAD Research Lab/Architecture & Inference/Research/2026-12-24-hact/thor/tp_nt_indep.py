"""tp_nt_indep.py [ARM]: independent recount of H-HACT2-27: PDMS off the official devkit rows alone, with its own formula and its own bootstrap; no code of the reader. ARM (Tp0) against Tf0 in the same form and as adopted."""
import csv, sys
import numpy as np
W = "/home/nvidia/hact/work_nt/"; O = W + "official_free/"; ARM = sys.argv[1] if len(sys.argv) > 1 else "Tp0"
D = np.load(W + "pack_nts0.npz"); tok, log = D["token"].astype(str), D["log"].astype(str)
def S(f):
    r = {q["token"]: q for q in csv.DictReader(open(f)) if not q["token"].startswith("average")}; assert set(r) == set(tok), f
    g = lambda k: np.array([float(r[t][k]) for t in tok]); nc, dac, ttc, c, ep = (g(k) for k in ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "comfort", "ego_progress")); s = nc * dac * (5 * ttc + 2 * c + 5 * ep) / 12
    assert np.abs(s - g("score")).max() < 1e-6; return np.stack([100 * s, 100 * nc, 100 * dac, 100 * ttc, 100 * c, 100 * ep], 1)
mean = lambda *f: np.mean([S(x) for x in f], 0); A = {"Tf0 adopted": mean(W + "official2/Tf0_nts0.csv", W + "official2/Tf0_nts1.csv")}
for a in dict.fromkeys(("Tf0", ARM)): A[a + " P"] = S(O + a + "P_nts0.csv"); A[a + " B"] = mean(O + a + "B_nts0.csv", O + a + "B_nts1.csv")
u, inv = np.unique(log, return_inverse=True); n = np.bincount(inv); w = np.random.default_rng(78).multinomial(len(u), np.ones(len(u)) / len(u), 4000); K = ("PDMS", "NC", "DAC", "TTC", "C", "EP"); print(len(tok), "scenes", len(u), "logs"); [print(f"{k:12s}", dict(zip(K, x.mean(0).round(3).tolist()))) for k, x in A.items()]
for a, b in ((ARM + " P", "Tf0 P"), (ARM + " B", "Tf0 B"), (ARM + " P", "Tf0 adopted"), (ARM + " B", "Tf0 adopted"), (ARM + " B", ARM + " P")):
    x = A[a] - A[b]; s = np.stack([np.bincount(inv, x[:, j]) for j in range(6)], 1); q = np.percentile(w @ s / (w @ n)[:, None], [2.5, 97.5], axis=0); print(a, "-", b, "|", " ".join(f"{k} {x[:, j].mean():+.3f} [{q[0, j]:+.3f}, {q[1, j]:+.3f}]" for j, k in enumerate(K)))
