"""probe170.py -- card ADD170: linear lead-gap probe on frozen DINOv3 tokens of the native-resolution crop.
Primary: ADD164's POOL-MID rows (pool400, 30 to 60 m), CROP against DEP (the box-2 cache_full/train tokens stage B was given), at 8 x 20 and 4 x 10.
Secondary: eval-141's EVAL-FAR rows, the crop's unpooled 16 x 40 grid, beside the same grid pooled to 8 x 20 (kX: reproduces ADD169's cell).

  python -I probe170.py --synthetic   # memory and wiring check on random arrays of both arms' shapes; reads no label and no feature file
  python -I probe170.py               # -> C:/Users/Admin/wua_work/add170/RESULT_ADD170.json
Per arm and representation: per outer fold PCA(256) fitted on that fold's training rows (label-free; sklearn randomized, random_state 0), then
wua_a1.oof_ridge(only=f) on [PCA256, EGO] against wua_a1.oof_ridge on [EGO]; wua_a1.r2_stats with wua_a1.boot_w (clip bootstrap, B 2,000).
Permutation: 19 clip derangements among the arm's in-bin clips (rng 100..118, wua_a1_perm.derange), each clip's in-bin rows in t order taking the
deranged clip's in-bin labels in t order, repeated cyclically (ADD169's scheme); c1 the same at rng 7. probe169's helpers are imported unedited.
"""
import argparse, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, WUA); sys.path.insert(0, f"{WUA}/add169")
import wua_a1 as A1            # noqa: E402  (unedited)
import probe169 as P9          # noqa: E402  (unedited: pca_folds, oof_feat, derange_rows, label, sha, peak_mb)

WK = "C:/Users/Admin/wua_work"
OUT = f"{WK}/add170"
B164 = f"{WUA}/add164/results"
R169 = f"{WUA}/add169/results/RESULT_ADD169.json"
LAB = {"POOL-MID": f"{WK}/pool400/labels/WUA_LABELS.npz", "EVAL-FAR": f"{WK}/labels/WUA_LABELS.npz"}
ROWSF = {"POOL-MID": "ROWS_POOL.npz", "EVAL-FAR": "ROWS_EVAL.npz"}
NDRAW = 19
KX_TOL = 0.01


def pool16_to8(X16):
    """[n, 640, 1024] (16 x 40 row-major) -> [n, 160, 1024] by mean over 2 x 2 cells, crop169.encode's rule."""
    return X16.reshape(-1, 8, 2, 20, 2, 1024).mean((2, 4)).reshape(-1, 160, 1024)


def read_cell(X, EG, y, ci, t, fo, W, pe, ys, pes):
    PF = P9.pca_folds(X, fo); del X
    pf = P9.oof_feat(PF, EG, y, ci, fo)
    st = A1.r2_stats(y, pf, pe, ci, W); st.update({"n": int(len(y)), "n_clips": int(len(np.unique(ci)))})
    cell = {"obs": st}
    draws = []
    for d in range(NDRAW):
        q = P9.oof_feat(PF, EG, ys[d], ci, fo); ok = np.isfinite(ys[d])
        draws.append(float(A1.r2_stats(ys[d][ok], q[ok], pes[d][ok], ci[ok], W)["delta"]))
    q = P9.oof_feat(PF, EG, ys["c1"], ci, fo); ok = np.isfinite(ys["c1"])
    stc = A1.r2_stats(ys["c1"][ok], q[ok], pes["c1"][ok], ci[ok], W)
    cell["c1"] = {"delta": stc["delta"], "ci": stc["ci"], "label": P9.label(stc)[0]}
    cell["perm"] = draws; cell["perm_max"] = max(draws)
    cell["label"], cell["exceeds_all"] = P9.label(st, draws)
    return cell, pf


def synthetic():
    t0 = time.time(); out = {"synthetic": True}
    for tag, n, nc, d in (("POOL-MID-8x20", 4179, 146, 160 * 1024), ("EVAL-FAR-16x40", 570, 25, 640 * 1024)):
        rng = np.random.default_rng(0)
        ci = np.sort(rng.integers(0, nc, n)); fo = A1.fold_of([str(c) for c in range(nc)])[ci]; t = np.arange(n) % 90 + 10
        EG = rng.normal(size=(n, 33)); y = rng.normal(size=n)
        X = rng.standard_normal(size=(n, d), dtype=np.float32)
        W = A1.boot_w(nc)
        pe = A1.oof_ridge(EG, y, ci, fo)
        ys = {k: P9.derange_rows(ci, t, y, 100 + k) for k in range(2)}; ys["c1"] = P9.derange_rows(ci, t, y, 7)
        pes = {k: A1.oof_ridge(EG, v, ci, fo) for k, v in ys.items()}
        PF = P9.pca_folds(X, fo); del X
        pf = P9.oof_feat(PF, EG, y, ci, fo)
        st = A1.r2_stats(y, pf, pe, ci, W)
        out[tag] = {"n": n, "delta": st["delta"], "seconds_one_rep_no_perm": round(time.time() - t0, 1)}
        t0 = time.time()
    out["peak_wset_MB"] = P9.peak_mb()
    print(json.dumps(out)); return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true")
    if ap.parse_args().synthetic:
        return synthetic()
    t0 = time.time()
    res = {"card": "ADD170", "tier": "T0 (frozen-encoder read on logged frames, never driving performance)", "cells": {}, "controls": {}}
    kR, c1 = {}, {}
    for arm in ("POOL-MID", "EVAL-FAR"):
        R = np.load(f"{OUT}/{ROWSF[arm]}", allow_pickle=True)
        clips = [str(c) for c in R["clips"]]; rows = R["rows"]
        L = np.load(LAB[arm], allow_pickle=True); names = [str(x) for x in L["names"]]; gap = L["Y"][:, names.index("lead_gap")]
        ci = R["clip_idx"][rows]; t = R["t"][rows]; fo = A1.fold_of(clips)[ci]; W = A1.boot_w(len(clips))
        EG = R["egoh"][rows]; y = gap[rows].astype(np.float64)
        pe = A1.oof_ridge(EG, y, ci, fo)
        kR[arm] = abs(A1.r2_stats(y, pe, pe, ci, W)["r2_full"] - json.load(open(f"{B164}/{arm}/a1/RESULT_A1_s0.json"))["cells"]["L1|lead_gap"]["r2_ego"])
        ys = {d: P9.derange_rows(ci, t, y, 100 + d) for d in range(NDRAW)}; ys["c1"] = P9.derange_rows(ci, t, y, 7)
        pes = {k: A1.oof_ridge(EG, v, ci, fo) for k, v in ys.items()}
        if arm == "POOL-MID":
            src = {"CROP-8x20": "CROP_P8.f16", "DEP-8x20": "DEP_P8.f16", "CROP-4x10": "CROP_P4.f16", "DEP-4x10": "DEP_P4.f16"}
            getX = lambda rep: np.load(f"{OUT}/{src[rep]}", mmap_mode="r")[:].astype(np.float32).reshape(len(rows), -1)
            reps = list(src)
        else:
            def getX(rep):
                M = np.load(f"{OUT}/CROP_E16.f16", mmap_mode="r")[:].astype(np.float32)
                return (M if rep == "CROP-16x40" else pool16_to8(M)).reshape(len(rows), -1)
            reps = ["CROP-16x40", "CROP-8x20-from16"]
        preds = {}
        for rep in reps:
            cell, preds[rep] = read_cell(getX(rep), EG, y, ci, t, fo, W, pe, ys, pes)
            res["cells"][f"{arm}|{rep}"] = cell; c1[f"{arm}|{rep}"] = cell["c1"]["label"]
            o = cell["obs"]
            print(f"{arm}|{rep} delta {o['delta']:+.4f} ci [{o['ci'][0]:+.4f}, {o['ci'][1]:+.4f}] permmax {cell['perm_max']:+.4f} {cell['label']} "
                  f"{time.time() - t0:.0f}s peak {P9.peak_mb()}", flush=True)
        pairs = ([("CROP-8x20", "DEP-8x20", "CROP-minus-DEP-8x20"), ("CROP-4x10", "DEP-4x10", "CROP-minus-DEP-4x10")] if arm == "POOL-MID"
                 else [("CROP-16x40", "CROP-8x20-from16", "16x40-minus-8x20")])
        for p, q, nm in pairs:
            sp = A1.r2_stats(y, preds[p], preds[q], ci, W)
            res["cells"][f"{arm}|{nm}"] = {"delta": sp["delta"], "ci": sp["ci"], "lower_above_0": bool(sp["ci"][0] > 0)}
    cel, ctl = res["cells"], res["controls"]
    rj = json.load(open(f"{OUT}/ROWS.json")); kj = json.load(open(f"{OUT}/KA.json")); pj = json.load(open(f"{OUT}/PULL.json"))
    r9 = json.load(open(R169))
    ctl["kL"] = {"PASS": bool(rj["kL_PASS"]), "n": rj["n"], "n_add164": rj["n_add164"]}
    ctl["kR"] = {"per_arm": kR, "PASS": bool(max(kR.values()) <= 1e-6)}
    ctl["kM"] = {k: pj[k] for k in ("n", "md5_equal", "manifest_sha256", "PASS")}
    ctl["kA"] = kj
    ctl["c1"] = {"labels": c1, "PASS": all(v == "NOT-ENCODED" for v in c1.values())}
    x9 = r9["cells"]["EVAL-FAR|CROP-8x20"]["obs"]["delta"]; x0 = cel["EVAL-FAR|CROP-8x20-from16"]["obs"]["delta"]
    ctl["kX"] = {"add169_delta": x9, "this_delta": x0, "abs_diff": abs(x0 - x9), "tol": KX_TOL, "PASS": bool(abs(x0 - x9) <= KX_TOL)}
    ctl["kV1_carried_from_ADD169"] = {"label": r9["controls"]["kV1"]["DEP-8x20_near"], "PASS": bool(r9["controls"]["kV1"]["PASS"])}
    withhold = not all(ctl[k]["PASS"] for k in ("kL", "kR", "kM", "kA", "c1"))
    tag = {"ENCODED-BEYOND-EGO": "ENCODED", "PARTIAL": "PARTIAL", "NOT-ENCODED": "NOT"}
    comp_p = f"POOL-NATIVE-MID-{tag[cel['POOL-MID|CROP-8x20']['label']]}"
    comp_s = f"NATIVE-FAR-16x40-{tag[cel['EVAL-FAR|CROP-16x40']['label']]}"
    res.update({"computed_primary": comp_p, "computed_secondary": comp_s,
                "res_gain_pool_mid_8x20": cel["POOL-MID|CROP-minus-DEP-8x20"]["lower_above_0"],
                "controls_withhold": withhold, "instrument_valid": ctl["kV1_carried_from_ADD169"]["PASS"]})
    res["name_primary"] = None if withhold else (comp_p if res["instrument_valid"] else "POOL-NATIVE-INSTRUMENT-LIMITED")
    res["name_secondary"] = None if (withhold or not ctl["kX"]["PASS"]) else comp_s
    res.update({"seconds": round(time.time() - t0, 1), "peak_wset_MB": P9.peak_mb(), "labels_sha256": {k: P9.sha(v) for k, v in LAB.items()},
                "tool_sha256": P9.sha(os.path.abspath(__file__))})
    json.dump(res, open(f"{OUT}/RESULT_ADD170.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("name_primary", "name_secondary", "computed_primary", "computed_secondary", "res_gain_pool_mid_8x20",
                                          "controls_withhold", "instrument_valid", "peak_wset_MB")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
