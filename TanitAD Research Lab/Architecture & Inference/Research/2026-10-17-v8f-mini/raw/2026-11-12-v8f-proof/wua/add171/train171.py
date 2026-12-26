"""train171.py -- card ADD171: a TRAINED lead-distance read (B2-style) on frozen DINOv3 tokens, mid (30 to 60 m) and far (60 m and over) bins.

Arms (tokens re-created by ADD170's crop170.py, unedited, into C:/Users/Admin/wua_work/add170; far DEP from the eval cache):
  MID-DEP-8x20    ADD164's POOL-MID rows (146 clips), the deployed frame's cached 8 x 20 tokens (box-2 cache_full/train, md5 vs manifest)
  MID-CROP-8x20   the same rows, the native-resolution centre crop's 8 x 20 tokens
  FAR-DEP-8x20    eval-141's EVAL-FAR rows (25 clips), the deployed frame's 8 x 20 tokens from the eval cache
  FAR-CROP-16x40  the same rows, the crop's unpooled 16 x 40 tokens
Trained read (fixed before data, tuned on nothing but synthetic arrays): per outer fold and seed, a token PCA to 64 fitted on that fold's
training rows only (label-free; randomized, random_state 0, up to 200,000 token vectors drawn at rng = seed), each channel z-scored on the
training rows' tokens, pooled per row as [mean, max, min over tokens] (192 features). EGO enters only through its ridge (wua_a1.oof_ridge):
the read is a gradient-boosted tree regressor (sklearn HistGradientBoosting: learning rate 0.05, 15 leaves, 40 rows per leaf, l2 1.0,
max_features 0.5, random_state = seed) trained on the EGO ridge's inner out-of-fold residual, its tree count chosen (up to 500) on an inner
validation split of 20 % of the TRAINING fold's clips (rng 1 + seed); the outer test fold is never seen. Prediction = EGO ridge + read.
Outer folds: wua_a1.fold_of (5, clip-disjoint). EGO-only baseline: the same regressor on EGO alone (no tokens), same recipe and seeds.
A neural attention-pooling head was tried first on synthetic arrays only and under-fit a planted cue; it is not used.
  python -I train171.py --synthetic   # timing and memory on random arrays of both shapes; reads no label and no token file
  python -I train171.py --arm NAME    # one arm -> OUT/ARM_<NAME>.json (resumable: an arm with its json is skipped)
  python -I train171.py --assemble    # -> OUT/RESULT_ADD171.json with names and controls
"""
import argparse, json, math, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, WUA); sys.path.insert(0, f"{WUA}/add169")
import wua_a1 as A1            # noqa: E402  (unedited)
import probe169 as P9          # noqa: E402  (unedited: pca_folds, oof_feat, derange_rows, label, sha, peak_mb, BAR)

WK = "C:/Users/Admin/wua_work"
SRC = f"{WK}/add170"
OUT = f"{WK}/add171"
CACHE = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/clips"
B164 = f"{WUA}/add164/results"
R169 = f"{WUA}/add169/results/RESULT_ADD169.json"
R170 = f"{WUA}/add170/results/RESULT_ADD170.json"
LAB = {"POOL-MID": f"{WK}/pool400/labels/WUA_LABELS.npz", "EVAL-FAR": f"{WK}/labels/WUA_LABELS.npz"}
ROWSF = {"POOL-MID": "ROWS_POOL.npz", "EVAL-FAR": "ROWS_EVAL.npz"}
ARMS = {"MID-DEP-8x20": ("POOL-MID", "DEP_P8.f16", 160), "MID-CROP-8x20": ("POOL-MID", "CROP_P8.f16", 160),
        "FAR-DEP-8x20": ("EVAL-FAR", None, 160), "FAR-CROP-16x40": ("EVAL-FAR", "CROP_E16.f16", 640)}
LIN_REF = {"MID-DEP-8x20": (R170, "POOL-MID|DEP-8x20"), "MID-CROP-8x20": (R170, "POOL-MID|CROP-8x20"),
           "FAR-DEP-8x20": (R169, "EVAL-FAR|DEP-8x20"), "FAR-CROP-16x40": (R170, "EVAL-FAR|CROP-16x40")}
DPC, VAL_FRAC, PCA_SUB = 64, 0.2, 200_000
SEEDS, NDRAW, PLANT_A, KX_TOL, BAR = (0, 1), 19, 0.5, 0.01, P9.BAR
EG_DIM = 33


HGBP = dict(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, max_features=0.5)
MAXIT = 500


def fit_hgb(F, t, tr, va, te, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    m = HGB(max_iter=MAXIT, early_stopping=False, random_state=seed, **HGBP).fit(F[tr], t[tr])
    curve = [float(((t[va] - q) ** 2).mean()) for q in m.staged_predict(F[va])]
    it = int(np.argmin(curve)) + 1
    for k, q in enumerate(m.staged_predict(F[te])):
        if k + 1 == it:
            return q.astype(np.float64), it


def token_feats(X, fo, seed):
    """per outer fold: PCA(DPC) on up to PCA_SUB token vectors of that fold's training rows (rng = seed; label-free), channels z-scored on the
    training rows' tokens, pooled [mean, max, min] -> {f: F [n, 3*DPC] float32}."""
    from sklearn.decomposition import PCA
    n, T, D = X.shape; out = {}
    for f in range(5):
        trr = np.where(fo != f)[0]; rng = np.random.default_rng(seed)
        flat = rng.choice(len(trr) * T, size=min(PCA_SUB, len(trr) * T), replace=False)
        p = PCA(n_components=DPC, svd_solver="randomized", random_state=0).fit(X[trr[flat // T], flat % T])
        F = np.empty((n, 3 * DPC), np.float32); s1 = np.zeros(DPC); s2 = np.zeros(DPC); cnt = 0
        istr = np.zeros(n, bool); istr[trr] = True
        for b in range(0, n, 256):
            Z = p.transform(X[b:b + 256].reshape(-1, D)).reshape(-1, T, DPC)
            m = istr[b:b + 256]
            s1 += Z[m].sum((0, 1)); s2 += (Z[m].astype(np.float64) ** 2).sum((0, 1)); cnt += int(m.sum()) * T
            F[b:b + 256] = np.concatenate([Z.mean(1), Z.max(1), Z.min(1)], 1)
        mu = s1 / cnt; sd = np.sqrt(np.maximum(s2 / cnt - mu ** 2, 0)) + 1e-6
        F[:, :DPC] = (F[:, :DPC] - mu) / sd; F[:, DPC:2 * DPC] = (F[:, DPC:2 * DPC] - mu) / sd; F[:, 2 * DPC:] = (F[:, 2 * DPC:] - mu) / sd
        out[f] = F
    return out


def inner_val(ci, fo, f, seed=0):
    u = np.unique(ci[fo != f]); p = np.random.default_rng(1 + seed).permutation(u)
    return set(p[:max(1, int(math.ceil(VAL_FRAC * len(u))))].tolist())


def oof_read(FF, EG, y, ci, fo, seed, tokens):
    """out-of-fold predictions (y finite). tokens=True: EGO ridge + the read on token features of the ridge's residual; training-row
    residuals are inner out-of-fold (ridge refit on the other training folds); the test fold gets the ridge fitted on all training rows.
    tokens=False: the EGO-only baseline, the same regressor on EGO -> y. tokens="vision": the same regressor on token features alone -> y
    (no EGO anywhere: the vision-only read, reported beside)."""
    assert np.isfinite(y).all()
    P = np.full(len(y), np.nan); its = []
    for f in range(5):
        vc = inner_val(ci, fo, f, seed); isva = np.array([c in vc for c in ci])
        tr = np.where((fo != f) & ~isva)[0]; va = np.where((fo != f) & isva)[0]; te = np.where(fo == f)[0]
        fr = np.where(fo != f)[0]
        if tokens == "vision":
            base = np.zeros(len(y)); q, it = fit_hgb(FF[f], y, tr, va, te, seed)
        elif tokens:
            base = np.zeros(len(y))
            base[fr] = A1.oof_ridge(EG[fr], y[fr], ci[fr], fo[fr]); base[te] = A1.oof_ridge(EG, y, ci, fo, only=f)[te]
            q, it = fit_hgb(FF[f], y - base, tr, va, te, seed)
        else:
            base = np.zeros(len(y)); q, it = fit_hgb(EG, y, tr, va, te, seed)
        P[te] = base[te] + q; its.append(it)
    return P, its


def load_arm(arm):
    corp, fname, T = ARMS[arm]
    R = np.load(f"{SRC}/{ROWSF[corp]}", allow_pickle=True)
    clips = [str(c) for c in R["clips"]]; rows = R["rows"]
    L = np.load(LAB[corp], allow_pickle=True); names = [str(x) for x in L["names"]]; gap = L["Y"][:, names.index("lead_gap")]
    ci = R["clip_idx"][rows]; t = R["t"][rows]
    if fname is not None:
        X = np.load(f"{SRC}/{fname}", mmap_mode="r")[:].astype(np.float32).reshape(len(rows), T, 1024)
    else:
        import torch
        X = np.empty((len(rows), T, 1024), np.float32); cache = {}
        for k in range(len(rows)):
            c = clips[ci[k]]
            if c not in cache:
                cache = {c: torch.load(f"{CACHE}/{c}.pt", weights_only=False, map_location="cpu")["pool8x20"].float().numpy()}
            X[k] = cache[c][int(t[k])]
        del cache
    return dict(clips=clips, ci=ci, t=t, fo=A1.fold_of(clips)[ci], EG=R["egoh"][rows], y=gap[rows].astype(np.float64), X=X, corp=corp)


def plant_signal(X):
    """label-free planted feature: z-scored max over tokens of the projection on the arm's 2nd principal token direction (rng 11)."""
    from sklearn.decomposition import PCA
    n, T, D = X.shape; rng = np.random.default_rng(11)
    flat = rng.choice(n * T, size=min(50_000, n * T), replace=False)
    S = X[flat // T, flat % T]; p = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(S)
    v = p.components_[1].astype(np.float32); mu = p.mean_.astype(np.float32)
    s = np.concatenate([((X[b:b + 256] - mu) @ v).max(1) for b in range(0, n, 256)]).astype(np.float64)
    return (s - s.mean()) / (s.std() + 1e-12)


def run_arm(arm):
    t0 = time.time()
    D = load_arm(arm); X, EG, y, ci, t, fo = D["X"], D["EG"], D["y"], D["ci"], D["t"], D["fo"]
    W = A1.boot_w(len(D["clips"]))
    res = {"arm": arm, "corpus": D["corp"], "n": int(len(y)), "n_clips": int(len(np.unique(ci))), "token_shape": list(X.shape[1:])}
    pe = A1.oof_ridge(EG, y, ci, fo)
    res["kR"] = abs(A1.r2_stats(y, pe, pe, ci, W)["r2_full"]
                    - json.load(open(f"{B164}/{D['corp']}/a1/RESULT_A1_s0.json"))["cells"]["L1|lead_gap"]["r2_ego"])
    # kX: the linear PCA256 + EGO ridge read on this arm's tokens reproduces the banked ADD169/ADD170 cell
    PF = P9.pca_folds(X.reshape(len(y), -1), fo)
    st_lin = A1.r2_stats(y, P9.oof_feat(PF, EG, y, ci, fo), pe, ci, W); del PF
    ref_p, ref_k = LIN_REF[arm]; ref = json.load(open(ref_p))["cells"][ref_k]["obs"]["delta"]
    res["kX"] = {"this_delta": st_lin["delta"], "ref": ref, "ref_cell": f"{os.path.basename(ref_p)} {ref_k}", "abs_diff": abs(st_lin["delta"] - ref),
                 "tol": KX_TOL, "PASS": bool(abs(st_lin["delta"] - ref) <= KX_TOL)}
    print(f"{arm} kX linear {st_lin['delta']:+.4f} vs {ref:+.4f} {time.time() - t0:.0f}s peak {P9.peak_mb()}", flush=True)
    s_plant = plant_signal(X)
    FF = {sd: token_feats(X, fo, sd) for sd in SEEDS}; del X
    print(f"{arm} token features done {time.time() - t0:.0f}s peak {P9.peak_mb()}", flush=True)
    cells = {}; ph, pm = {}, {}
    for sd in SEEDS:
        ph[sd], ith = oof_read(FF[sd], EG, y, ci, fo, sd, True)
        pm[sd], itm = oof_read(None, EG, y, ci, fo, sd, False)
        st = A1.r2_stats(y, ph[sd], pe, ci, W); sm = A1.r2_stats(y, ph[sd], pm[sd], ci, W); se = A1.r2_stats(y, pm[sd], pe, ci, W)
        cells[f"seed{sd}"] = {"vs_ego_ridge": st, "vs_ego_read": {"delta": sm["delta"], "ci": sm["ci"]},
                              "ego_read_vs_ego_ridge": {"delta": se["delta"], "ci": se["ci"]}, "trees_token_read": ith, "trees_ego_read": itm}
        print(f"{arm} seed{sd} read-vs-ridge {st['delta']:+.4f} [{st['ci'][0]:+.4f}, {st['ci'][1]:+.4f}] read-vs-egoread {sm['delta']:+.4f} "
              f"[{sm['ci'][0]:+.4f}, {sm['ci'][1]:+.4f}] {time.time() - t0:.0f}s", flush=True)
    pv, itv = oof_read(FF[0], EG, y, ci, fo, 0, "vision")
    sv = A1.r2_stats(y, pv, pe, ci, W)
    cells["vision_only_seed0"] = {"r2": sv["r2_full"], "vs_ego_ridge": {"delta": sv["delta"], "ci": sv["ci"]}, "trees": itv}
    sp = A1.r2_stats(y, ph[SEEDS[0]], ph[SEEDS[1]], ci, W)
    cells["seed0_minus_seed1"] = {"delta": sp["delta"], "ci": sp["ci"]}

    def other(v):
        q, _ = oof_read(FF[0], EG, v, ci, fo, 0, True)
        return A1.r2_stats(v, q, A1.oof_ridge(EG, v, ci, fo), ci, W)
    draws = [float(other(P9.derange_rows(ci, t, y, 100 + d))["delta"]) for d in range(NDRAW)]
    print(f"{arm} perm max {max(draws):+.4f} {time.time() - t0:.0f}s", flush=True)
    stc = other(P9.derange_rows(ci, t, y, 7))
    sts = other(np.random.default_rng(5).permutation(y))
    stp = other(y + PLANT_A * y.std() * s_plant)
    cells["perm"] = draws; cells["perm_max"] = max(draws)
    labs = {sd: P9.label(cells[f"seed{sd}"]["vs_ego_ridge"], draws)[0] for sd in SEEDS}
    ego_ok = all(cells[f"seed{sd}"]["vs_ego_read"]["ci"][0] > 0 for sd in SEEDS)
    if all(v == "ENCODED-BEYOND-EGO" for v in labs.values()) and ego_ok:
        name = "ENCODED"
    elif all(v in ("ENCODED-BEYOND-EGO", "PARTIAL") for v in labs.values()) and ego_ok:
        name = "PARTIAL"
    else:
        name = "NOT"
    res.update({"cells": cells, "seed_labels": labs, "ego_read_gate": ego_ok, "computed_name": name,
                "c1": {"delta": stc["delta"], "ci": stc["ci"], "label": P9.label(stc)[0], "PASS": P9.label(stc)[0] == "NOT-ENCODED"},
                "shuffled": {"delta": sts["delta"], "ci": sts["ci"], "label": P9.label(sts)[0], "PASS": P9.label(sts)[0] == "NOT-ENCODED"},
                "planted": {"delta": stp["delta"], "ci": stp["ci"], "PASS": bool(stp["delta"] >= BAR and stp["ci"][0] > 0)},
                "seconds": round(time.time() - t0, 1), "peak_wset_MB": P9.peak_mb()})
    json.dump(res, open(f"{OUT}/ARM_{arm}.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("arm", "computed_name", "seed_labels", "ego_read_gate", "seconds", "peak_wset_MB")}), flush=True)
    return 0


def synthetic():
    out = {"synthetic": True}
    for tag, n, nc, T in (("MID-8x20", 4179, 146, 160), ("FAR-16x40", 570, 25, 640)):
        t0 = time.time(); rng = np.random.default_rng(0)
        ci = np.sort(rng.integers(0, nc, n)); fo = A1.fold_of([str(c) for c in range(nc)])[ci]
        EG = rng.normal(size=(n, EG_DIM)); y = rng.normal(size=n)
        X = rng.standard_normal(size=(n, T, 1024), dtype=np.float32)
        PF = P9.pca_folds(X.reshape(n, -1), fo); del PF
        t1 = time.time(); s_pl = plant_signal(X); FF = token_feats(X, fo, 0); del X; t2 = time.time()
        _, it = oof_read(FF, EG, y, ci, fo, 0, True); t3 = time.time()
        _, im = oof_read(None, EG, y, ci, fo, 0, False); t4 = time.time()
        k = len(SEEDS) + NDRAW + 3
        out[tag] = {"linear_pca256_s": round(t1 - t0, 1), "token_features_s": round(t2 - t1, 1), "read_5folds_s": round(t3 - t2, 1), "trees": it,
                    "ego_read_5folds_s": round(t4 - t3, 1),
                    "est_arm_s": round((t1 - t0) + (t2 - t1) * len(SEEDS) + (t3 - t2) * k + (t4 - t3) * len(SEEDS))}
        del FF
    out["peak_wset_MB"] = P9.peak_mb()
    print(json.dumps(out)); return 0


def assemble():
    res = {"card": "ADD171", "tier": "T0 (frozen-encoder trained read on logged frames, never driving performance)", "arms": {}, "controls": {}}
    rj = json.load(open(f"{SRC}/ROWS.json")); pj = json.load(open(f"{SRC}/PULL.json")); kj = json.load(open(f"{SRC}/KA.json"))
    A = {a: json.load(open(f"{OUT}/ARM_{a}.json")) for a in ARMS}
    ctl = res["controls"]
    ctl["kL"] = {"PASS": bool(rj["kL_PASS"]), "n": rj["n"]}
    ctl["kR"] = {"per_arm": {a: A[a]["kR"] for a in A}, "PASS": bool(max(A[a]["kR"] for a in A) <= 1e-6)}
    ctl["kM"] = {k: pj[k] for k in ("n", "md5_equal", "manifest_sha256", "PASS")}
    ctl["kA"] = kj
    glob_ok = all(ctl[k]["PASS"] for k in ("kL", "kR", "kM", "kA"))
    names = {}
    for a, r in A.items():
        arm_ok = r["kX"]["PASS"] and r["c1"]["PASS"] and r["shuffled"]["PASS"]
        if not (glob_ok and arm_ok):
            nm = None
        elif not r["planted"]["PASS"]:
            nm = f"B2-{a}-INSTRUMENT-LIMITED"
        else:
            nm = f"B2-{a}-{r['computed_name']}"
        names[a] = nm
        res["arms"][a] = {k: r[k] for k in ("n", "n_clips", "token_shape", "computed_name", "seed_labels", "ego_read_gate", "kX", "c1", "shuffled",
                                              "planted", "perm_max", "seconds", "peak_wset_MB") if k in r} | {"cells": r["cells"], "perm_max": r["cells"]["perm_max"]}
    res["names"] = names; res["controls_global_PASS"] = glob_ok
    res["crop_sha256_vs_add170"] = {}
    cj = json.load(open(f"{SRC}/CROP.json")); cb = json.load(open(f"{WUA}/add170/results/CROP.json"))
    for k in cb["sha256"]:
        res["crop_sha256_vs_add170"][k] = bool(cj["sha256"].get(k) == cb["sha256"][k])
    res["tool_sha256"] = P9.sha(os.path.abspath(__file__)); res["labels_sha256"] = {k: P9.sha(v) for k, v in LAB.items()}
    json.dump(res, open(f"{OUT}/RESULT_ADD171.json", "w"), indent=1)
    print(json.dumps({"names": names, "controls_global_PASS": glob_ok, "crop_sha256_vs_add170": res["crop_sha256_vs_add170"]}, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--arm"); ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    if a.synthetic:
        return synthetic()
    if a.assemble:
        return assemble()
    if os.path.exists(f"{OUT}/ARM_{a.arm}.json"):
        print(f"{a.arm} already done"); return 0
    return run_arm(a.arm)


if __name__ == "__main__":
    sys.exit(main())
