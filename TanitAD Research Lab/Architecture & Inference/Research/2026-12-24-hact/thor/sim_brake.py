"""brake.py : how simulated and real cars (kind 0) that move now go on, every half second. CPU."""
import numpy as np
W = "/home/nvidia/hact/work2/"
for s in ("e", "d", "train"):
    q = np.load(W + f"pack2_{s}.npz"); n = min(len(q["v0"]), 6000); B = q["box"][:n].astype(np.float32); ok = q["box_ok"][:n]; k = q["kind"][:n]; near = np.linalg.norm(np.nan_to_num(B[:, :, 0, :2], nan=1e3), axis=-1) < 40
    c = near & ok[:, :, 0] & (k == 0); w = c & ok[:, :, :9].all(-1); b = B[w][:, :9, :2]; v = np.linalg.norm(np.diff(b, axis=1), axis=-1) / .5; m = v[:, 0] > 1
    print(s, "cars", c.sum(), "there all 4 s %.1f %%" % (100 * w.sum() / c.sum()), "moving", m.sum())
    print("   mean speed   ", np.round(v[m].mean(0), 2)); print("   median speed ", np.round(np.median(v[m], 0), 2)); print("   standing     ", np.round((v[m] < .1).mean(0), 2)); a = np.diff(v[m], axis=1) / .5
    print("   change m/s2  ", np.round(a.mean(0), 2), "10/50/90 % of the 1st:", np.round(np.percentile(a[:, 0], [10, 50, 90]), 2))
    for lo, hi in ((1, 3), (3, 6), (6, 10), (10, 30)):
        i = m & (v[:, 0] >= lo) & (v[:, 0] < hi); print("   %2d to %2d m/s: %5d, after 4 s %.1f, standing %.0f %%" % (lo, hi, i.sum(), v[i, -1].mean(), 100 * (v[i, -1] < .1).mean()))
    sc = np.nonzero(w)[0][m]; ex = v[m][:6]; print(np.round(ex, 1))
    print("   own car: speed now %.1f, driven path per half second %s" % (q["v0"][:n].mean(), np.round(np.nanmean(np.linalg.norm(np.diff(np.concatenate([np.zeros((n, 1, 2)), q["log_xy"][:n, :8]], 1), axis=1), axis=-1) / .5, 0), 1)))
