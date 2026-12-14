import hashlib, io, zipfile, numpy as np
z = zipfile.ZipFile("r10_str_navtrain_v1.zip"); g = lambda n: np.load(io.BytesIO(z.read(n + ".npy")), allow_pickle=False); cid, xy, ok = g("clip_id"), g("xy").astype(float), g("log_ok") > 0
v = np.load("v9_labels_nt_train.npz", allow_pickle=False); r = lambda k: v["row__" + k].astype(float); sha = {s: i for i, s in enumerate(v["clip__sha12"])}
for nm, f in (("sha256", hashlib.sha256), ("sha1", hashlib.sha1), ("md5", hashlib.md5)):
    h = [f(c.encode()).hexdigest()[:12] for c in cid]; m = np.array([sha.get(x, -1) for x in h]); print(nm, "joined", int((m >= 0).sum()), end=" | ")
    if (m >= 0).sum() > 90000: break
print(); assert (v["clip__n_rows"] == 1).all() and (m >= 0).all(); row = v["clip__row0"][m].astype(int)
d8, vn, x50, y50, va = (r(k)[row] for k in ("lon_d_reach_m", "v_now_ms", "rc_A50_x", "rc_A50_y", "rc_A50_valid")); t8 = r("lon_t_reach_s")[row]; ve = r("v_end_ms")[row]
D = np.hypot(*xy.T); rng = np.random.default_rng(0); c = lambda a, b: np.corrcoef(a, b)[0, 1]; s = ok & np.isfinite(d8) & np.isfinite(ve) & (np.abs(t8 - 8) < 1e-6); p = d8 + 2 * ve; i = np.where(s)[0]; j = rng.permutation(i)
print(f"distance: n={len(i)} corr(10 s label, 8 s distance + 2 s at its end speed) {c(D[i], p[i]):.3f} | shuffled {c(D[j], p[i]):.3f} | label longer than the driven distance + 5 m: {np.mean(D[i] > p[i] + 5):.4f} | now speed {c(D[i], vn[i]):.3f}")
b = ok & (va > 0) & np.isfinite(y50) & (np.abs(y50) > 5) & (D > 30); i = np.where(b)[0]; j = rng.permutation(i); sg = np.sign
print(f"side: n={len(i)} same side as the 50 m point {np.mean(sg(xy[i,1]) == sg(y50[i])):.4f} | shuffled {np.mean(sg(xy[j,1]) == sg(y50[i])):.3f} | left share {np.mean(y50[i] > 0):.3f}")
n = ok & (va > 0) & (np.abs(D - 50) < 3) & (np.abs(y50) < 60); i = np.where(n)[0]; e = np.hypot(xy[i, 0] - x50[i], xy[i, 1] - y50[i]); print(f"scenes whose 10 s point is ~50 m away: n={len(i)} median distance to the independent 50 m point {np.median(e):.2f} m, p90 {np.percentile(e, 90):.1f} m | shuffled {np.median(np.hypot(xy[rng.permutation(i),0]-x50[i], xy[rng.permutation(i),1]-y50[i])):.1f} m")
print("masked values all zero:", bool((xy[~ok] == 0).all()))
