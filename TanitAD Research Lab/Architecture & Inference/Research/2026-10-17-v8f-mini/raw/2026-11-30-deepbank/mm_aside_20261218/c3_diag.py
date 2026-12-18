"""C3 diagnostic (post-hoc, names nothing): which speed does the label cell v_a_ms hold?"""
import sys
import numpy as np
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry/out/"
for arm in ("BS4_s0", "BS_s1"):
    z = np.load(D + arm + "_code.npz")
    r = np.load(D + arm + ".npz", allow_pickle=True)
    m = (z["has"] > 0) & np.isfinite(z["v_a"])
    va, ov, lv, dv = z["v_a"][m], z["own_v"][m], z["logged_v"][m], z["dv"][m]
    print(arm, "n", m.sum(), "median|dv|", round(float(np.median(np.abs(dv))), 3))
    print("  |va-logged_v|", round(float(np.median(np.abs(va - lv))), 3), " |va-own_v|", round(float(np.median(np.abs(va - ov))), 3),
          " |va-(2own-logged)|", round(float(np.median(np.abs(va - (2 * ov - lv)))), 3))
    own, lg = r["own"], r["logged"]                     # (n, P+1, 4): steps t0-P .. t0
    print("  record shapes", own.shape, lg.shape, "rec ci==code ci", bool(np.array_equal(r["ci"].astype(float), z["ci"])))
    om, lm = own[m], lg[m]
    for k in (0, 5, 10, 15, 20, 25, 28, 29, 30):
        print("   step t0-%2d  |va-logged_track v| %.3f  |va-own_track v| %.3f" % (30 - k, np.median(np.abs(va - lm[:, k, 3])), np.median(np.abs(va - om[:, k, 3]))))
    print("  logged_v vs logged track at t0", round(float(np.median(np.abs(lv - lm[:, -1, 3]))), 4), " own_v vs own track at t0", round(float(np.median(np.abs(ov - om[:, -1, 3]))), 4))
    q = np.percentile(np.abs(va - lv), [10, 25, 50, 75, 90]); print("  |va-logged_v| pct 10/25/50/75/90", np.round(q, 3))
    a = np.polyfit(lv, va, 1); print("  fit va = %.3f*logged_v + %.3f ; corr %.4f" % (a[0], a[1], np.corrcoef(lv, va)[0, 1]))
