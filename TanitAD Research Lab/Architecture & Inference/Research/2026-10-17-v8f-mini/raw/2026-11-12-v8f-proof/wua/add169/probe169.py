"""probe169.py -- card ADD169: linear lead-gap probe per distance bin on frozen DINOv3 tokens, native-resolution crop (CROP) against the deployed
frame (DEP, the eval cache stage B read), each joined with EGO against ridge on EGO. CPU, zero training.

  python -I probe169.py --synthetic     # memory and wiring check on random arrays of the arms' shapes; reads no label and no feature file
  python -I probe169.py                 # -> C:/Users/Admin/wua_work/add169/RESULT_ADD169.json
Per arm and representation: per outer fold, PCA(256) fitted on that fold's training rows (label-free; sklearn randomized, random_state 0, as wua_a1's
TOK-GRID), then wua_a1.oof_ridge(only=f) on [PCA256, EGO] against wua_a1.oof_ridge on [EGO]; wua_a1.r2_stats with wua_a1.boot_w (clip bootstrap, B 2,000).
Permutation (test arms): 19 clip derangements among the arm's in-bin clips (rng 100..118, wua_a1_perm.derange); each clip's in-bin rows in t order take the
deranged clip's in-bin labels in t order, repeated cyclically. c1 is the same scheme at rng 7.
"""
import argparse, hashlib, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np
from sklearn.decomposition import PCA

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, WUA)
import wua_a1 as A1          # noqa: E402  (unedited: fold_of, oof_ridge, r2_stats, boot_w)
import wua_a1_perm as AP     # noqa: E402  (unedited: derange)

WK = "C:/Users/Admin/wua_work"
OUT = f"{WK}/add169"
LAB = f"{WK}/labels/WUA_LABELS.npz"
B164 = f"{WUA}/add164/results"
CACHE = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/clips"
ARMS = ("EVAL-FAR", "EVAL-MID", "EVAL-NEAR")
TEST = ("EVAL-FAR", "EVAL-MID")
REPS = ("CROP-8x20", "DEP-8x20", "CROP-4x10", "DEP-4x10")
NPC, BAR, NDRAW = 256, 0.10, 19


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def peak_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1)
    except Exception:
        return None


def pca_folds(X, fo):
    out = {}
    for f in range(5):
        p = PCA(n_components=NPC, svd_solver="randomized", random_state=0).fit(X[fo != f])
        out[f] = p.transform(X).astype(np.float64)
    return out


def oof_feat(PF, EG, y, ci, fo):
    P = np.full(y.shape, np.nan)
    for f in range(5):
        Q = A1.oof_ridge(np.concatenate([PF[f], EG], 1), y, ci, fo, only=f)
        P[fo == f] = Q[fo == f]
    return P


def derange_rows(ci, t, y, seed):
    u = np.unique(ci); p = AP.derange(len(u), seed)
    rows_of = {c: np.where(ci == c)[0][np.argsort(t[ci == c], kind="stable")] for c in u}
    yp = np.full(y.shape, np.nan)
    for k, c in enumerate(u):
        src = rows_of[u[p[k]]]; dst = rows_of[c]
        yp[dst] = y[np.resize(src, len(dst))]
    return yp


def label(st, draws=None):
    lo, d = st["ci"][0], st["delta"]
    ex = None if draws is None else bool(all(d > x for x in draws))
    if lo > 0 and d >= BAR and ex in (None, True):
        return "ENCODED-BEYOND-EGO", ex
    if lo > 0 and ex in (None, True):
        return "PARTIAL", ex
    return "NOT-ENCODED", ex


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.synthetic:
        rng = np.random.default_rng(0)
        n, nc = 2217, 51
        ci = np.sort(rng.integers(0, nc, n)); fo = A1.fold_of([str(c) for c in range(nc)])[ci]; t = np.arange(n) % 90 + 10
        EG = rng.normal(size=(n, 33)); y = rng.normal(size=n)
        X = rng.normal(size=(n, 160 * 1024)).astype(np.float32)
        PF = pca_folds(X, fo); del X
        pe = A1.oof_ridge(EG, y, ci, fo); pf = oof_feat(PF, EG, y, ci, fo)
        st = A1.r2_stats(y, pf, pe, ci, A1.boot_w(nc))
        yp = derange_rows(ci, t, y, 100)
        out = {"synthetic": True, "n": n, "delta": st["delta"], "ci": st["ci"], "perm_rows_finite": int(np.isfinite(yp).sum()),
               "seconds": round(time.time() - t0, 1), "peak_wset_MB": peak_mb()}
        print(json.dumps(out)); return 0
    import torch
    R = np.load(f"{OUT}/ROWS.npz", allow_pickle=True)
    clips = [str(c) for c in R["clips"]]; ci_all, t_all, egoh = R["clip_idx"], R["t"], R["egoh"]
    folds_clip = A1.fold_of(clips); W = A1.boot_w(len(clips))
    L = np.load(LAB, allow_pickle=True); names = [str(x) for x in L["names"]]; gap = L["Y"][:, names.index("lead_gap")]
    allr = np.load(f"{OUT}/CROP_ROWS.npy"); pos = {int(i): k for k, i in enumerate(allr)}
    C8 = np.load(f"{OUT}/CROP_8x20.f16", mmap_mode="r"); C4 = np.load(f"{OUT}/CROP_4x10.f16", mmap_mode="r")
    cache = {}

    def dep(rows, grid):
        out = np.empty((len(rows), 160 if grid == "8x20" else 40, 1024), np.float32)
        for k, i in enumerate(rows):
            c = clips[ci_all[i]]
            if (c, grid) not in cache:
                cache[(c, grid)] = torch.load(f"{CACHE}/{c}.pt", weights_only=False, map_location="cpu")[f"pool{grid}"].float().numpy()
            out[k] = cache[(c, grid)][int(t_all[i])]
        return out.reshape(len(rows), -1)

    res = {"card": "ADD169", "tier": "T0 (frozen-encoder read on logged frames, never driving performance)", "cells": {}, "controls": {}}
    kR = {}; c1 = {}; obs_dep = {}
    for arm in ARMS:
        rows = R[arm]
        ci, t, fo = ci_all[rows], t_all[rows], folds_clip[ci_all[rows]]
        EG = egoh[rows]; y = gap[rows].astype(np.float64)
        pe = A1.oof_ridge(EG, y, ci, fo)
        st_e = A1.r2_stats(y, pe, pe, ci, W)
        kR[arm] = abs(st_e["r2_full"] - json.load(open(f"{B164}/{arm}/a1/RESULT_A1_s0.json"))["cells"]["L1|lead_gap"]["r2_ego"])
        ys = {"obs": y}
        if arm in TEST:
            for d in range(NDRAW):
                ys[d] = derange_rows(ci, t, y, 100 + d)
            ys["c1"] = derange_rows(ci, t, y, 7)
        pes = {k: (pe if k == "obs" else A1.oof_ridge(EG, v, ci, fo)) for k, v in ys.items()}
        preds = {}
        for rep in REPS:
            src, grid = rep.split("-")
            X = (np.asarray(C8 if grid == "8x20" else C4)[[pos[int(i)] for i in rows]].astype(np.float32).reshape(len(rows), -1)
                 if src == "CROP" else dep(rows, grid))
            PF = pca_folds(X, fo); del X
            pf = oof_feat(PF, EG, y, ci, fo); preds[rep] = pf
            st = A1.r2_stats(y, pf, pe, ci, W); st.update({"n": int(len(y)), "n_clips": int(len(np.unique(ci)))})
            cell = {"obs": st}
            draws = None
            if arm in TEST:
                draws = []
                for d in range(NDRAW):
                    q = oof_feat(PF, EG, ys[d], ci, fo)
                    ok = np.isfinite(ys[d])
                    draws.append(float(A1.r2_stats(ys[d][ok], q[ok], pes[d][ok], ci[ok], W)["delta"]))
                q = oof_feat(PF, EG, ys["c1"], ci, fo); ok = np.isfinite(ys["c1"])
                stc = A1.r2_stats(ys["c1"][ok], q[ok], pes["c1"][ok], ci[ok], W)
                cell["c1"] = {"delta": stc["delta"], "ci": stc["ci"], "label": label(stc)[0]}
                c1[f"{arm}|{rep}"] = cell["c1"]["label"]
                cell["perm"] = draws; cell["perm_max"] = max(draws)
            cell["label"], cell["exceeds_all"] = label(st, draws)
            res["cells"][f"{arm}|{rep}"] = cell
            print(f"{arm}|{rep} delta {st['delta']:+.3f} ci [{st['ci'][0]:+.3f}, {st['ci'][1]:+.3f}] {cell['label']} {time.time() - t0:.0f}s", flush=True)
        for grid in ("8x20", "4x10"):
            sp = A1.r2_stats(y, preds[f"CROP-{grid}"], preds[f"DEP-{grid}"], ci, W)
            res["cells"][f"{arm}|CROP-minus-DEP-{grid}"] = {"delta": sp["delta"], "ci": sp["ci"], "RES_GAIN": bool(sp["ci"][0] > 0)}
    cel = res["cells"]
    ctl = res["controls"]
    rj = json.load(open(f"{OUT}/ROWS.json")); kj = json.load(open(f"{OUT}/KA.json"))
    ctl["kL"] = {"PASS": bool(rj["kL_PASS"]), "n": rj["n"], "n_add164": rj["n_add164"]}
    ctl["kR"] = {"per_arm": kR, "PASS": bool(max(kR.values()) <= 1e-6)}
    ctl["kA"] = kj
    ctl["c1"] = {"labels": c1, "PASS": all(v == "NOT-ENCODED" for v in c1.values())}
    ctl["kV1"] = {"DEP-8x20_near": cel["EVAL-NEAR|DEP-8x20"]["label"], "PASS": cel["EVAL-NEAR|DEP-8x20"]["label"] == "ENCODED-BEYOND-EGO"}
    withhold = not (ctl["kL"]["PASS"] and ctl["kR"]["PASS"] and ctl["kA"]["PASS"] and ctl["c1"]["PASS"])
    tag = {"ENCODED-BEYOND-EGO": "ENCODED", "PARTIAL": "PARTIAL", "NOT-ENCODED": "NOT"}
    comp_p = f"NATIVE-FAR-{tag[cel['EVAL-FAR|CROP-8x20']['label']]}"
    comp_s = f"NATIVE-MID-{tag[cel['EVAL-MID|CROP-8x20']['label']]}"
    res.update({"computed_primary": comp_p, "computed_secondary": comp_s,
                "res_gain_far_8x20": cel["EVAL-FAR|CROP-minus-DEP-8x20"]["RES_GAIN"], "res_gain_mid_8x20": cel["EVAL-MID|CROP-minus-DEP-8x20"]["RES_GAIN"],
                "controls_withhold": withhold, "instrument_valid": ctl["kV1"]["PASS"]})
    res["name_primary"] = None if withhold else (comp_p if ctl["kV1"]["PASS"] else "NATIVE-INSTRUMENT-LIMITED")
    res["name_secondary"] = None if withhold else comp_s
    res.update({"seconds": round(time.time() - t0, 1), "peak_wset_MB": peak_mb(), "labels_sha256": sha(LAB), "tool_sha256": sha(os.path.abspath(__file__))})
    json.dump(res, open(f"{OUT}/RESULT_ADD169.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("name_primary", "name_secondary", "computed_primary", "computed_secondary", "res_gain_far_8x20", "res_gain_mid_8x20",
                                          "controls_withhold", "instrument_valid", "peak_wset_MB")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
