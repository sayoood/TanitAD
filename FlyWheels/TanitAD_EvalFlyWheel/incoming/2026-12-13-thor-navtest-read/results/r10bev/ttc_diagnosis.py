import csv, json, numpy as np
W = "F:/TanitAD-scratch/thorread/"; P = {"A": W + "thor_a1xc/navtest/xc/", "B": W + "r10bev/navtest/rb/"}; tag = {"A": "r8nt_xc_", "B": "r8nt_rb_"}
def load(a, s):
    with open(f"{P[a]}scores_navtest/{tag[a]}{s}/{tag[a]}{s}.csv", encoding="utf-8") as f: R = list(csv.DictReader(f))
    return {r["token"]: r for r in R if len(r["token"]) == 16}
def seam(a, s):
    z = np.load(f"{P[a]}bridge_navtest/seam_{s}.npz", allow_pickle=False); return z
rng = np.random.default_rng(0); keep = {}
for s in ("R8_LEGAL", "R8_LEGAL_s1"):
    A, B, za, zb = load("A", s), load("B", s), seam("A", s), seam("B", s); T = [str(t) for t in za["token"]]; ib = {str(t): i for i, t in enumerate(zb["token"])}; pa, pb = za["poses"].astype(float), zb["poses"].astype(float)[[ib[t] for t in T]]
    c = lambda R, k: np.array([float(R[t][k]) for t in T]); t = c(B, "time_to_collision_within_bound") - c(A, "time_to_collision_within_bound"); n = c(B, "no_at_fault_collisions") - c(A, "no_at_fault_collisions"); dac = c(B, "drivable_area_compliance") - c(A, "drivable_area_compliance"); ep = c(B, "ego_progress") - c(A, "ego_progress")
    L = lambda p: np.linalg.norm(np.diff(np.concatenate([np.zeros((len(p), 1, 2)), p[:, :, :2]], 1), axis=1), axis=2).sum(1); dl = L(pb) - L(pa); dlat = np.abs(pb[:, 7, 1] - pa[:, 7, 1]); far = np.linalg.norm(pb[:, 7, :2] - pa[:, 7, :2], axis=1)
    print(f"== {s}: path length 4 s: mean change {dl.mean():+.3f} m | TTC lost {int((t < 0).sum())}, won {int((t > 0).sum())}, net {t.sum():+.0f}")
    for nm, m in (("TTC lost", t < 0), ("TTC won", t > 0), ("unchanged", t == 0), ("DAC won", dac > 0), ("DAC lost", dac < 0)):
        print(f"  {nm:10s} n={int(m.sum()):5d} path-length change median {np.median(dl[m]):+.2f} m, longer in {np.mean(dl[m] > 0):.2f} | endpoint moved median {np.median(far[m]):.2f} m, sideways {np.median(dlat[m]):.2f} | progress {ep[m].mean():+.3f} | NC also changed {np.mean(n[m] != 0):.2f} | DAC won in {np.mean(dac[m] > 0):.2f}")
    b = (n == 0); print(f"  TTC net where the plan got > 0.5 m longer {t[dl > .5].sum():+.0f} (n={int((dl > .5).sum())}), > 0.5 m shorter {t[dl < -.5].sum():+.0f} (n={int((dl < -.5).sum())}), within 0.5 m {t[np.abs(dl) <= .5].sum():+.0f}")
    keep[s] = {T[i]: t[i] for i in np.where(t != 0)[0]}
a, b = keep.values(); la, lb = {k for k, v in a.items() if v < 0}, {k for k, v in b.items() if v < 0}; print("same scenes lost at both seeds", len(la & lb), "of", len(la), "/", len(lb), "| lost in one, won in the other", len(la & {k for k, v in b.items() if v > 0}) + len(lb & {k for k, v in a.items() if v > 0}))
A0, A1 = load("A", "R8_LEGAL"), load("A", "R8_LEGAL_s1"); d = np.array([float(A1[k]["time_to_collision_within_bound"]) - float(A0[k]["time_to_collision_within_bound"]) for k in A0]); print(f"A1X-C seed 1 - seed 0, TTC: lost {int((d < 0).sum())} won {int((d > 0).sum())} net {100 * d.mean():+.3f} points")
