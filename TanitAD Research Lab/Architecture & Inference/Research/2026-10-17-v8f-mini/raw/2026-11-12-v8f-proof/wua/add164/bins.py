"""bins.py -- card ADD164: per-arm binned labels (lead_gap NaN outside the bin, all else unchanged) + control kN1, and kN4 (state sha256).
  python -I bins.py [--kn4-only]  -> C:/Users/Admin/wua_work/add164/<ARM>/labels/WUA_LABELS.npz (+ .json) ; add164/KN4_<tag>.json
"""
import hashlib, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np

W = "C:/Users/Admin/wua_work"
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
    os.makedirs(f"{W}/add164", exist_ok=True)
    json.dump(out, open(f"{W}/add164/KN4_{tag}.json", "w"), indent=1)
    print("kN4", tag, out["PASS"])
    return out["PASS"]


def main():
    if "--kn4-only" in sys.argv:
        return 0 if kn4("after") else 1
    ok = kn4("before")
    part = {}
    for arm, (c, b) in ARMS.items():
        ext, lab = CORP[c]
        L = np.load(lab, allow_pickle=True)
        arrs = {k: L[k] for k in L.files}
        names = [str(n) for n in arrs["names"]]; ig = names.index("lead_gap")
        Y0 = arrs["Y"]; Y = Y0.copy(); g = Y0[:, ig]
        lo, hi = BINS[b]
        inb = np.isfinite(g) & (g >= lo) & (g < hi)
        out = np.isfinite(g) & ~inb
        Y[out, ig] = np.nan
        arrs["Y"] = Y
        p = f"{W}/add164/{arm}/labels/WUA_LABELS.npz"
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.savez(p, **arrs)
        R = np.load(p, allow_pickle=True)
        E = np.load(f"{ext}/WUA_RH_s0.npz")
        Yr = R["Y"]
        same = (Yr == Y0) | (np.isnan(Yr) & np.isnan(Y0))
        dr, dc = np.where(~same)
        k = {"n_bin_frames": int(np.isfinite(Yr[:, ig]).sum()), "expected": COUNTS[arm], "columns_changed": sorted(set(names[x] for x in dc)),
             "changed_rows_equal_outside_rows": bool(set(dr.tolist()) == set(np.where(out)[0].tolist())), "all_changed_nan": bool(np.isnan(Yr[dr, dc]).all()),
             "aligned_with_ext": bool((R["clips"] == E["clips"]).all() and (R["clip_idx"] == E["clip_idx"]).all() and (R["t"] == E["t"]).all()),
             "gap_min_m": float(np.nanmin(Yr[:, ig])), "gap_max_m": float(np.nanmax(Yr[:, ig]))}
        k["PASS"] = bool(k["n_bin_frames"] == k["expected"] and k["columns_changed"] in (["lead_gap"], []) and (len(dr) == 0 or k["changed_rows_equal_outside_rows"])
                         and k["all_changed_nan"] and k["aligned_with_ext"] and lo <= k["gap_min_m"] and k["gap_max_m"] < hi)
        part.setdefault(c, {"n_finite": int(np.isfinite(g).sum()), "sum_bins": 0})
        part[c]["sum_bins"] += int(inb.sum())
        json.dump({"card": "ADD164", "arm": arm, "bin_m": [lo, None if hi == np.inf else hi], "src": lab, "src_sha256": sha(lab), "sha256": sha(p), "kN1": k,
                   "tool_sha256": sha(os.path.abspath(__file__))}, open(p + ".json", "w"), indent=1)
        print(arm, json.dumps(k))
        ok &= k["PASS"]
    # partition: near + mid (+ far) = all finite gap frames per corpus
    for c in part:
        part[c]["PASS"] = part[c]["n_finite"] == part[c]["sum_bins"]
        ok &= part[c]["PASS"]
    json.dump({"partition": part, "PASS": bool(ok)}, open(f"{W}/add164/KN1.json", "w"), indent=1)
    print("partition", part, "PASS", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
