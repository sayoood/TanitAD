"""moving.py : where does Xf0 gain or lose against Bf0: by moving cars near, on held-back simulated scenes and on D. EXPLORATORY, stored picks only.
Written before the read: if the simulator's cars (half the real speed, braking) are what is learned, the gain on simulated scenes sits where cars move, and D scenes with moving cars gain nothing or lose; without moving cars D may gain."""
import sys
import numpy as np
sys.argv = ["x"]; import sim_likeness as Q
for s in ("heldx", "d", "r1s0"):
    S = Q.load(s); q = np.load(Q.W + f"pack2_{s}.npz"); B = q["box"].astype(np.float32); ok = q["box_ok"]; k = q["kind"]; v = np.linalg.norm(np.nan_to_num(B[:, :, 1, :2] - B[:, :, 0, :2]), axis=-1) / .5; d = np.linalg.norm(np.nan_to_num(B[:, :, 0, :2], nan=1e3), axis=-1); there = ok[:, :, 0] & ok[:, :, 1] & (k == 0)
    mv = (there & (v > 1) & (d < 40)).sum(1); cars = (there & (d < 40)).sum(1); g = S["drv"] if s == "heldx" else S["log"]; print("==", s, len(mv), "scenes; no moving car within 40 m: %.1f %%; no car at all %.1f %%" % (100 * (mv == 0).mean(), 100 * (cars == 0).mean()))
    for t, w in (("all", mv >= 0), ("no moving car within 40 m", mv == 0), ("  and slower than 5 m/s", (mv == 0) & (q["v0"] < 5)), ("  and faster", (mv == 0) & (q["v0"] >= 5)), ("1 or 2 moving", (mv > 0) & (mv < 3)), ("3 and more", mv >= 3)):
        print("  %-26s %5d | Bf0 %.1f" % (t, w.sum(), S["q"]["Bf0"]["PDMS"][w].mean()), " | ".join("%s %s" % (c, Q.f(Q.wb((S["q"]["Xf0"][c] - S["q"]["Bf0"][c])[w], np.ones(w.sum()), g[w]))) for c in ("PDMS", "NC", "DAC", "TTC", "EP")))
q = np.load(Q.W + "pack2_e.npz"); B = q["box"].astype(np.float32); ok = q["box_ok"]; v = np.linalg.norm(np.nan_to_num(B[:, :, 1, :2] - B[:, :, 0, :2]), axis=-1) / .5; d = np.linalg.norm(np.nan_to_num(B[:, :, 0, :2], nan=1e3), axis=-1); mv = (ok[:, :, 0] & ok[:, :, 1] & (q["kind"] == 0) & (v > 1) & (d < 40)).sum(1); print("training, simulated: no moving car within 40 m: %.1f %% of %d" % (100 * (mv == 0).mean(), len(mv)))
t = q["terms"]; bad = (t[..., 0] < 1) | (t[..., 2] < 1); print("plans of simulated training scenes that hit or come too close: %.1f %%; in scenes without a moving car %.1f %%, with %.1f %%" % (100 * bad.mean(), 100 * bad[mv == 0].mean(), 100 * bad[mv > 0].mean()))
