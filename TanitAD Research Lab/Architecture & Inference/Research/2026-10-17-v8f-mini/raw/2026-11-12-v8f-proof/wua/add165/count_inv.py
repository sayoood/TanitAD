"""count_inv.py -- card ADD165: n per lead_gap distance bin for the inverse-gap target 1/gap, on POOL-400 and eval-141. Counts and ranges only; no probe, no fit.
  python -I count_inv.py -> C:/Users/Admin/wua_work/add165/INV_COUNTS.json
The bins are ADD164's, on the gap in metres; the target inside a bin is 1/gap (1/m).
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add164")
import wua_a1 as A1
W = "C:/Users/Admin/wua_work"
CORP = {"pool400": (f"{W}/pool400/ext", f"{W}/pool400/labels/WUA_LABELS.npz"), "eval141": (f"{W}/ext", f"{W}/labels/WUA_LABELS.npz")}
BINS = {"near": (0.0, 30.0), "mid": (30.0, 60.0), "far": (60.0, np.inf)}


def rows_of(E):
    t = E["t"].astype(int); v, a, y = E["v"], E["a"], E["yaw_rate"]
    keep = t >= A1.H
    for i in np.where(keep)[0]:
        if not (np.isfinite(v[i - A1.H:i + 1]).all() and np.isfinite(a[i - A1.H:i + 1]).all() and np.isfinite(y[i - A1.H:i + 1]).all()):
            keep[i] = False
    return keep


def q(x):
    return [round(float(v), 6) for v in np.quantile(x, [0.0, 0.05, 0.5, 0.95, 1.0])]


out = {}
for c, (ext, lab) in CORP.items():
    E = np.load(f"{ext}/WUA_RH_s0.npz"); L = np.load(lab, allow_pickle=True)
    assert (E["clip_idx"] == L["clip_idx"]).all() and (E["t"] == L["t"]).all()
    keep = rows_of(E)
    names = [str(n) for n in L["names"]]; g = L["Y"][:, names.index("lead_gap")]
    fo = A1.fold_of([str(x) for x in E["clips"]])
    out[c] = {"gap_min_m": float(np.nanmin(g)), "n_gap_le_0": int((np.isfinite(g) & (g <= 0)).sum()), "bins": {}}
    for b, (lo, hi) in BINS.items():
        m = np.isfinite(g) & (g >= lo) & (g < hi)
        mp = m & keep
        cl = np.unique(E["clip_idx"][mp])
        inv = 1.0 / g[mp] if mp.any() else np.array([np.nan])
        out[c]["bins"][b] = {"n_label_frames": int(m.sum()), "n_probe_frames": int(mp.sum()), "n_clips": int(len(cl)),
                             "clips_per_fold": np.bincount(fo[cl], minlength=5).tolist() if len(cl) else [0] * 5,
                             "inv_finite_all": bool(np.isfinite(inv).all()) if mp.any() else None,
                             "inv_quantiles_0_5_50_95_100": q(inv) if mp.any() else None,
                             "gap_quantiles_0_5_50_95_100": q(g[mp]) if mp.any() else None}
out["tool_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
os.makedirs(f"{W}/add165", exist_ok=True)
json.dump(out, open(f"{W}/add165/INV_COUNTS.json", "w"), indent=1)
print(json.dumps(out, indent=1))
