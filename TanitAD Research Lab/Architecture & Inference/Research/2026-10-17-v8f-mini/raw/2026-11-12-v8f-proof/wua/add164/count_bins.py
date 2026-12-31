"""count_bins.py -- card ADD164: n per lead_gap distance bin (frames the A1 probe can use, clips, folds) on POOL-400 and eval-141. Counts only; no probe.
  python -I count_bins.py -> C:/Users/Admin/wua_work/add164/BIN_COUNTS.json
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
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


out = {}
for c, (ext, lab) in CORP.items():
    E = np.load(f"{ext}/WUA_RH_s0.npz"); L = np.load(lab, allow_pickle=True)
    assert (E["clip_idx"] == L["clip_idx"]).all() and (E["t"] == L["t"]).all()
    for s in (1, 2):
        Es = np.load(f"{ext}/WUA_RH_s{s}.npz")
        assert all(np.array_equal(Es[k], E[k], equal_nan=True) for k in ("v", "a", "yaw_rate", "t", "clip_idx"))
    keep = rows_of(E)
    names = [str(n) for n in L["names"]]; g = L["Y"][:, names.index("lead_gap")]
    fo = A1.fold_of([str(x) for x in E["clips"]])
    out[c] = {"n_label_frames": int(np.isfinite(g).sum()), "n_probe_frames": int((np.isfinite(g) & keep).sum()), "gap_max_m": float(np.nanmax(g)), "bins": {}}
    for b, (lo, hi) in BINS.items():
        m = np.isfinite(g) & (g >= lo) & (g < hi)
        mp = m & keep
        cl = np.unique(E["clip_idx"][mp])
        out[c]["bins"][b] = {"n_label_frames": int(m.sum()), "n_probe_frames": int(mp.sum()), "n_clips": int(len(cl)),
                             "clips_per_fold": np.bincount(fo[cl], minlength=5).tolist() if len(cl) else [0] * 5,
                             "probe_runs": bool(mp.sum() >= 50 and len(cl) >= 10)}
ev9 = np.load(f"{W}/evalv9/labels/WUA_LABELS.npz", allow_pickle=True); L = np.load(CORP["eval141"][1], allow_pickle=True)
n9 = [str(n) for n in ev9["names"]]; g9 = ev9["Y"][:, n9.index("lead_gap")]; g = L["Y"][:, [str(n) for n in L["names"]].index("lead_gap")]
both = np.isfinite(g) & np.isfinite(g9)
out["eval141_row221_vs_v9_lead_gap"] = {"n_both": int(both.sum()), "max_abs_diff": float(np.abs(g[both] - g9[both]).max()) if both.any() else None,
                                       "n_row221_only": int((np.isfinite(g) & ~np.isfinite(g9)).sum()), "n_v9_only": int((~np.isfinite(g) & np.isfinite(g9)).sum()),
                                       "v9_max_m": float(np.nanmax(g9))}
out["tool_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
os.makedirs(f"{W}/add164", exist_ok=True)
json.dump(out, open(f"{W}/add164/BIN_COUNTS.json", "w"), indent=1)
print(json.dumps(out, indent=1))
