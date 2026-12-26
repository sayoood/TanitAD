"""inv.py -- card ADD165: per-arm inverse-gap labels (lead_gap column = 1/gap inside the bin, NaN outside, all else unchanged) + control kI1,
kI4 (state sha256), and kM (fold-mean predictor r2, labels only, deciding nothing).
  python -I inv.py [--kn4-only]  -> C:/Users/Admin/wua_work/add165/<ARM>/labels/WUA_LABELS.npz (+ .json) ; add165/KI1.json ; add165/KI4_<tag>.json ; add165/KM.json
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1

W = "C:/Users/Admin/wua_work"
D = f"{W}/add165"
CORP = {"pool400": (f"{W}/pool400/ext", f"{W}/pool400/labels/WUA_LABELS.npz"), "eval141": (f"{W}/ext", f"{W}/labels/WUA_LABELS.npz")}
BINS = {"NEAR": (0.0, 30.0), "MID": (30.0, 60.0), "FAR": (60.0, np.inf)}
ARMS = {"POOL-NEAR": ("pool400", "NEAR"), "POOL-MID": ("pool400", "MID"), "EVAL-NEAR": ("eval141", "NEAR"), "EVAL-MID": ("eval141", "MID"), "EVAL-FAR": ("eval141", "FAR")}
COUNTS = {"POOL-NEAR": 8603, "POOL-MID": 4671, "EVAL-NEAR": 2520, "EVAL-MID": 1466, "EVAL-FAR": 611}   # card section 2


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def kn4(tag):
    out = {}
    for c, (ext, _) in CORP.items():
        for s in (0, 1, 2):
            p = f"{ext}/WUA_RH_s{s}.npz"
            want = json.load(open(f"{ext}/WUA_RH_s{s}.json"))["npz_sha256"]
            got = sha(p)
            out[f"{c}/s{s}"] = {"sha256": got, "banked": want, "equal": got == want}
    out["PASS"] = all(v["equal"] for v in out.values())
    os.makedirs(D, exist_ok=True)
    json.dump(out, open(f"{D}/KI4_{tag}.json", "w"), indent=1)
    print("kI4", tag, out["PASS"])
    return out["PASS"]


def rows_of(E):
    t = E["t"].astype(int); v, a, y = E["v"], E["a"], E["yaw_rate"]
    keep = t >= A1.H
    for i in np.where(keep)[0]:
        if not (np.isfinite(v[i - A1.H:i + 1]).all() and np.isfinite(a[i - A1.H:i + 1]).all() and np.isfinite(y[i - A1.H:i + 1]).all()):
            keep[i] = False
    return keep


def fold_mean_r2(y, fo):
    """out-of-fold r2 of predicting each frame by the mean of its training folds (pooled, as wua_a1's r2)."""
    p = np.full(y.shape, np.nan)
    for f in range(5):
        te = fo == f
        if te.any():
            p[te] = y[~te].mean()
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    if "--kn4-only" in sys.argv:
        return 0 if kn4("after") else 1
    ok = kn4("before")
    km = {}
    for arm, (c, b) in ARMS.items():
        ext, lab = CORP[c]
        L = np.load(lab, allow_pickle=True)
        arrs = {k: L[k] for k in L.files}
        names = [str(n) for n in arrs["names"]]; ig = names.index("lead_gap")
        Y0 = arrs["Y"]; Y = Y0.copy(); g = Y0[:, ig]
        lo, hi = BINS[b]
        inb = np.isfinite(g) & (g >= lo) & (g < hi)
        col = np.full(g.shape, np.nan, dtype=Y.dtype)
        col[inb] = 1.0 / g[inb]
        Y[:, ig] = col
        arrs["Y"] = Y
        p = f"{D}/{arm}/labels/WUA_LABELS.npz"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, **arrs)
        R = np.load(p, allow_pickle=True)
        E = np.load(f"{ext}/WUA_RH_s0.npz")
        Yr = R["Y"]
        other = [j for j in range(Y0.shape[1]) if j != ig]
        same_other = bool(((Yr[:, other] == Y0[:, other]) | (np.isnan(Yr[:, other]) & np.isnan(Y0[:, other]))).all())
        fin = np.isfinite(Yr[:, ig])
        b164 = np.load(f"{W}/add164/{arm}/labels/WUA_LABELS.npz", allow_pickle=True)
        f164 = np.isfinite(b164["Y"][:, [str(n) for n in b164["names"]].index("lead_gap")])
        prod = Yr[inb, ig] * g[inb]
        k = {"n_bin_frames": int(fin.sum()), "expected": COUNTS[arm], "other_columns_unchanged": same_other,
             "finite_equals_in_bin": bool((fin == inb).all()), "finite_equals_add164_arm": bool((fin == f164).all()),
             "max_abs_inv_times_gap_minus_1": float(np.abs(prod - 1).max()) if inb.any() else 0.0,
             "aligned_with_ext": bool((R["clips"] == E["clips"]).all() and (R["clip_idx"] == E["clip_idx"]).all() and (R["t"] == E["t"]).all()),
             "inv_min": float(np.nanmin(Yr[:, ig])), "inv_max": float(np.nanmax(Yr[:, ig]))}
        k["PASS"] = bool(k["n_bin_frames"] == k["expected"] and same_other and k["finite_equals_in_bin"] and k["finite_equals_add164_arm"]
                         and k["max_abs_inv_times_gap_minus_1"] <= 1e-12 and k["aligned_with_ext"])
        json.dump({"card": "ADD165", "arm": arm, "target": "1/gap (1/m) in column lead_gap", "bin_m": [lo, None if hi == np.inf else hi], "src": lab,
                   "src_sha256": sha(lab), "sha256": sha(p), "kI1": k, "tool_sha256": sha(os.path.abspath(__file__))}, open(p + ".json", "w"), indent=1)
        print(arm, json.dumps(k))
        ok &= k["PASS"]
        # kM, deciding nothing: fold-mean predictor r2 on the probe frames, in metres and in 1/gap
        keep = rows_of(E) & inb
        fo = A1.fold_of([str(x) for x in E["clips"]])[E["clip_idx"][keep]]
        km[arm] = {"n": int(keep.sum()), "r2_fold_mean_metres": round(fold_mean_r2(g[keep], fo), 4), "r2_fold_mean_inv": round(fold_mean_r2(1.0 / g[keep], fo), 4)}
    json.dump({"arms": {a: json.load(open(f"{D}/{a}/labels/WUA_LABELS.npz.json"))["kI1"] for a in ARMS}, "PASS": bool(ok)}, open(f"{D}/KI1.json", "w"), indent=1)
    json.dump({"note": "deciding nothing (card section 4); labels only", "arms": km, "tool_sha256": sha(os.path.abspath(__file__))}, open(f"{D}/KM.json", "w"), indent=1)
    print("kI1 PASS", ok, "kM", json.dumps(km))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
