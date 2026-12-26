"""u60_labels.py -- card ADD162 arm U60: row 221's eval-141 labels with lead_gap set NaN where it is >= 60 m; control kU2.

  python -I u60_labels.py   -> C:/Users/Admin/wua_work/u60/labels/WUA_LABELS.npz (+ .json with kU2)
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np

SRC = "C:/Users/Admin/wua_work/labels/WUA_LABELS.npz"
OUT = "C:/Users/Admin/wua_work/u60/labels/WUA_LABELS.npz"
CAP = 60.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    L = np.load(SRC, allow_pickle=True)
    keys = list(L.files)
    arrs = {k: L[k] for k in keys}
    names = [str(n) for n in arrs["names"]]
    ig = names.index("lead_gap")
    Y0 = arrs["Y"]
    Y = Y0.copy()
    g = Y0[:, ig]
    m = np.isfinite(g) & (g >= CAP)
    Y[m, ig] = np.nan
    arrs["Y"] = Y
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **arrs)
    # kU2: the labels differ from row 221's only in lead_gap, only on frames with gap >= 60 m, all NaN
    same = (Y == Y0) | (np.isnan(Y) & np.isnan(Y0))
    dr, dc = np.where(~same)
    ku2 = {"n_changed": int(len(dr)), "columns_changed": sorted(set(names[c] for c in dc)), "n_gap_ge_60": int(m.sum()),
           "changed_rows_equal_ge60_rows": bool(set(dr.tolist()) == set(np.where(m)[0].tolist())), "all_changed_nan": bool(np.isnan(Y[dr, dc]).all()),
           "max_gap_removed_m": float(g[m].max()) if m.any() else None, "min_gap_removed_m": float(g[m].min()) if m.any() else None,
           "n_gap_kept": int(np.isfinite(Y[:, ig]).sum())}
    ku2["PASS"] = bool(ku2["columns_changed"] == ["lead_gap"] and ku2["changed_rows_equal_ge60_rows"] and ku2["all_changed_nan"] and ku2["n_changed"] == 611)
    info = {"card": "ADD162", "arm": "U60", "src_sha256": sha(SRC), "sha256": sha(OUT), "keys": keys, "kU2": ku2, "tool_sha256": sha(os.path.abspath(__file__))}
    json.dump(info, open(OUT + ".json", "w"), indent=1)
    print(json.dumps(info, indent=1))
    return 0 if ku2["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
