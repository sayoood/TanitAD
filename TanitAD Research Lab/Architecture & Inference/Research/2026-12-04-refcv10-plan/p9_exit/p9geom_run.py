"""P9 EXIT-GEOM stage 2 (PREREG_P9_EXIT_GEOM.md sections 3 and 4).  Runs only AFTER the prereg is sealed.
  python p9geom_run.py features <out_dir>   # event features for train4572 events + the 470 outside clips (local-only npz)
  python p9geom_run.py bars <out_dir>       # fit on TUNE, score on SCORE, outside rate, results json"""
import hashlib, json, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p9geom_lib as L
import p9geom_features as F
V = L.V
THR_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
N_BOOT, BOOT_SEED, N_SHUF = 2000, 20261206, 20
EXPECT_OUTSIDE_MD5 = "d4f4cdc7157389fca631675c710fbf18"
OUTSIDE_NPZ = "C:/Users/Admin/p9v2_work/out/exit_eval_outside_v2.npz"


def fold_of(sha12):
    return hashlib.sha256(b"P9GEOM_FOLD_V1|" + sha12.encode()).digest()[0] % 5


def _feat_worker(a):
    key, src, evs = a                     # evs: list of (side, t0, t1, peak)
    B, _ = V._builder_module()
    log = V._load_log(B, src)
    out = [F.event_features(s, t0, t1, pk, log.ts, log.x, log.y, log.yaw, log.v) for s, t0, t1, pk in evs]
    return key, out


def stage_features(out_dir):
    ev_z = np.load(os.path.join(out_dir, "events_train4572_LOCAL_ONLY.npz"))
    ev, sha = ev_z["ev"], [str(s) for s in ev_z["sha12"]]
    z = np.load(V.REL["train4572"], allow_pickle=False)
    r0c, th, t = z["clip__row0"].astype(int), z[V.THETA_COL].astype(float), z["row__now_s"].astype(float)
    src = V._ego_sources(); by = {V.sha12(c): c for c in src}
    jobs = {}
    for i, (ci, s, a, b, lab, sc) in enumerate(ev):
        g = r0c[ci]
        jobs.setdefault(("T", int(ci)), []).append((i, int(s), float(t[g + a]), float(t[g + b]), float(np.max(s * th[g + a:g + b + 1]))))
    # outside clips
    oz = np.load(OUTSIDE_NPZ)
    assert L.V.file_md5(OUTSIDE_NPZ) == EXPECT_OUTSIDE_MD5, "outside store md5 differs"
    osha, on = [str(s) for s in oz["sha12"]], oz["n_rows"].astype(int)
    off = np.concatenate([[0], np.cumsum(on)])
    oev = []
    for j in range(len(osha)):
        sl = slice(off[j], off[j + 1])
        tt, tho, blk = oz["t"][sl], oz["theta"][sl], oz["turn_blocked"][sl]
        evs, _ = V.clip_events(tt, tho, np.zeros(len(tt), bool), np.zeros(len(tt), bool), blk, path_only=True)
        for s, a, b in evs:
            k = len(oev); oev.append((j, s, a, b))
            jobs.setdefault(("O", j), []).append((k, s, float(tt[a]), float(tt[b]), float(np.max(s * tho[a:b + 1]))))
    work = []
    for (kind, c), lst in jobs.items():
        sid = sha[c] if kind == "T" else osha[c]
        work.append(((kind, c), src[by[sid]], [x[1:] for x in lst]))
    t0 = time.time()
    with Pool(16) as p:
        res = dict(p.map(_feat_worker, work, chunksize=4))
    ft = np.full((len(ev), 6), np.nan); fo = np.full((len(oev), 6), np.nan)
    clampT = np.zeros(len(ev), bool); clampO = np.zeros(len(oev), bool)
    for (kind, c), lst in jobs.items():
        for (idx, *_), (f, cl) in zip(lst, res[(kind, c)]):
            (ft if kind == "T" else fo)[idx] = f
            (clampT if kind == "T" else clampO)[idx] = cl
    np.savez(os.path.join(out_dir, "features_LOCAL_ONLY.npz"), ft=ft, clampT=clampT, fo=fo, clampO=clampO,
             oev=np.array(oev, np.int64).reshape(-1, 4), osha=np.array(osha))
    print("features done", len(ev), len(oev), round(time.time() - t0), "s")


# ------------------------------------------------------------------ fitting / bars
def _fit(X, y, mu, sd):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000)
    m.fit((X - mu) / sd, y)
    return m


def _stats(X):
    mu = X.mean(0); sd = np.maximum(X.std(0), 1e-6); return mu, sd


def f1_at(p, y, thr):
    c = p >= thr; tp = (c & (y == 1)).sum(); fp = (c & (y == 0)).sum(); fn = (~c & (y == 1)).sum()
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def choose_threshold(X, y, folds):
    """OOF threshold on TUNE only (5 clip-grouped folds)."""
    oof = np.full(len(y), np.nan)
    for f in range(5):
        te, tr = folds == f, folds != f
        if te.sum() == 0 or len(set(y[tr])) < 2:
            continue
        mu, sd = _stats(X[tr]); oof[te] = _fit(X[tr], y[tr], mu, sd).predict_proba((X[te] - mu) / sd)[:, 1]
    ok = ~np.isnan(oof)
    sc = [f1_at(oof[ok], y[ok], th) for th in THR_GRID]
    best = max(sc)
    return float(THR_GRID[max(i for i, s in enumerate(sc) if s == best)]), float(best)


def pipeline(Xt, yt, ft_folds):
    thr, oof_f1 = choose_threshold(Xt, yt, ft_folds)
    mu, sd = _stats(Xt); m = _fit(Xt, yt, mu, sd)
    return m, mu, sd, thr, oof_f1


def prob(m, mu, sd, X):
    return m.predict_proba((X - mu) / sd)[:, 1]


def auc(p, y):
    from scipy.stats import rankdata
    r = rankdata(p); n1, n0 = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def prf(call, y):
    tp = (call & (y == 1)).sum(); fp = (call & (y == 0)).sum(); fn = (~call & (y == 1)).sum()
    return (tp / (tp + fp) if tp + fp else float("nan")), (tp / (tp + fn) if tp + fn else float("nan"))


def cluster_boot(call, y, clip, rng, n=N_BOOT):
    uc = np.unique(clip); idx = {c: np.flatnonzero(clip == c) for c in uc}
    P, R = [], []
    for _ in range(n):
        pick = rng.choice(uc, len(uc), replace=True)
        ii = np.concatenate([idx[c] for c in pick]); p, r = prf(call[ii], y[ii])
        if not np.isnan(p): P.append(p)
        if not np.isnan(r): R.append(r)
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return q(P), q(R)


def meets_point(p, r, prev):
    return bool(r >= 0.70 and p >= 0.70 and p >= prev + 0.20)


def shuffled_arm(Xt, yt, folds, Xs, ys, prev, permute=True, n=N_SHUF):
    """G3: refit the whole pipeline on permuted TUNE labels, score on TRUE SCORE labels.  permute=False is the mutation arm (true labels)."""
    runs = []
    for s in range(n):
        yy = np.random.default_rng(s).permutation(yt) if permute else yt
        mm, mu2, sd2, th2, _ = pipeline(Xt, yy, folds)
        p2 = prob(mm, mu2, sd2, Xs); pr, rc = prf(p2 >= th2, ys)
        runs.append({"seed": s, "auc": auc(p2, ys), "precision": pr, "recall": rc, "meets_G1G2_point": meets_point(pr, rc, prev)})
    sa = float(np.mean([x["auc"] for x in runs]))
    return runs, sa, bool(0.40 <= sa <= 0.60 and not any(x["meets_G1G2_point"] for x in runs))


def bars(out_dir):
    ev_z = np.load(os.path.join(out_dir, "events_train4572_LOCAL_ONLY.npz")); ev, sha = ev_z["ev"], [str(s) for s in ev_z["sha12"]]
    fz = np.load(os.path.join(out_dir, "features_LOCAL_ONLY.npz")); ft, fo = fz["ft"], fz["fo"]
    lab, sc, clipi = ev[:, 4], ev[:, 5], ev[:, 0]
    ok = np.isfinite(ft).all(1)
    L_ = (lab >= 0) & ok
    tune, score = L_ & (sc == 0), L_ & (sc == 1)
    folds = np.array([fold_of(sha[c]) for c in clipi])
    m, mu, sd, thr, oof_f1 = pipeline(ft[tune], lab[tune], folds[tune])
    ps = prob(m, mu, sd, ft[score]); ys = lab[score]; cs = clipi[score]; call = ps >= thr
    P, R = prf(call, ys); prev = float((ys == 1).mean())
    rng = np.random.default_rng(BOOT_SEED)
    (Pci, Rci) = cluster_boot(call, ys, cs, rng)
    n_pos_clips, n_neg_clips = len(set(cs[ys == 1])), len(set(cs[ys == 0]))
    # AUC with clip bootstrap
    a = auc(ps, ys); ab = []
    uc = np.unique(cs); idx = {c: np.flatnonzero(cs == c) for c in uc}
    for _ in range(500):
        ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
        if len(set(ys[ii])) == 2: ab.append(auc(ps[ii], ys[ii]))
    # D2 (CoT-visible negatives) needs frames: computed in stage features? kept out (needs rows) -> reported as UNVERIFIED if absent
    # G3 shuffled
    shuf, sa, g3 = shuffled_arm(ft[tune], lab[tune], folds[tune], ft[score], ys, prev)
    # G4 outside
    oev = fz["oev"]; po = np.full(len(oev), np.nan); fin = np.isfinite(fo).all(1)
    po[fin] = prob(m, mu, sd, fo[fin]); callo = po >= thr
    n_before = len(set(oev[:, 0])); n_after = len(set(oev[callo, 0]))
    # G5 over all train events (labelled + unlabelled)
    pall = np.full(len(ev), np.nan); fa = np.isfinite(ft).all(1); pall[fa] = prob(m, mu, sd, ft[fa]); calla = pall >= thr
    n_train_clips = len(set(clipi[calla]))
    # D2: NEG events visible to a VLM frame within +-6 s of the event (diagnostic)
    vf = z_vlm = np.load(V.REL["train4572"], allow_pickle=False)
    r0c, vfr, tt = vf["clip__row0"].astype(int), vf["row__vlm_frame"], vf["row__now_s"].astype(float)
    vis = np.zeros(len(ev), bool)
    sidx = np.flatnonzero(score)
    for k, i in enumerate(sidx):
        g = r0c[ev[i, 0]]; ea, eb = ev[i, 2], ev[i, 3]; n = int(vf["clip__n_rows"][ev[i, 0]])
        rows = np.arange(n); m_ = (tt[g:g + n] >= tt[g + ea] - 6) & (tt[g:g + n] <= tt[g + eb] + 6) & (vfr[g:g + n] == 1)
        vis[i] = m_.any()
    keep = (ys == 1) | (vis[sidx] & (ys == 0))
    P_vis, _ = prf(call[keep], ys[keep])
    G0 = bool(n_pos_clips >= 20 and n_neg_clips >= 20)
    G1 = bool(R >= 0.70 and Rci[0] >= 0.50)
    G2 = bool(P >= 0.70 and P >= prev + 0.20 and Pci[0] >= 0.50)
    G4 = bool(40 <= n_after <= 94); G5 = bool(n_train_clips >= 70)
    verdict = "UNDERPOWERED" if not G0 else ("INSTRUMENT_RED" if not g3 else ("PASS" if (G1 and G2 and G4 and G5) else "MISS"))
    res = {"prereg_sha256": open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "PREREG_P9_EXIT_GEOM.sha256")).read().split()[0],
           "events_train4572": {"all": int(len(ev)), "pos": int((lab == 1).sum()), "neg": int((lab == 0).sum()), "unlabeled": int((lab == -1).sum()),
                                "feature_nan": int((~ok).sum()), "clamped_by_log_end_tau6": int(fz["clampT"].sum())},
           "split": {"TUNE": {"pos": int((lab[tune] == 1).sum()), "neg": int((lab[tune] == 0).sum()),
                              "pos_clips": len(set(clipi[tune][lab[tune] == 1])), "neg_clips": len(set(clipi[tune][lab[tune] == 0]))},
                     "SCORE": {"pos": int((ys == 1).sum()), "neg": int((ys == 0).sum()), "pos_clips": n_pos_clips, "neg_clips": n_neg_clips, "prevalence": prev}},
           "threshold_tune_oof": thr, "tune_oof_f1": oof_f1,
           "coef_standardised": dict(zip(F.FEATURES, [float(c) for c in m.coef_[0]])),
           "SCORE": {"precision": P, "precision_ci95": Pci, "recall": R, "recall_ci95": Rci, "auc": a,
                     "auc_ci95_500boot": [float(np.percentile(ab, 2.5)), float(np.percentile(ab, 97.5))] if ab else None,
                     "fire_all_precision": prev, "D2_precision_on_vlm_visible_negatives": P_vis, "D2_n_visible_neg": int((vis[sidx] & (ys == 0)).sum())},
           "G3_shuffled": {"mean_auc": sa, "runs": shuf, "pass": g3},
           "G4_outside": {"event_clips_before": n_before, "event_clips_after": n_after, "rate_before": n_before / 470, "rate_after": n_after / 470,
                          "events_before": int(len(oev)), "events_after": int(callo.sum()), "feature_nan_events": int((~fin).sum())},
           "G5_train_exit_geom_clips": n_train_clips,
           "bars": {"G0": G0, "G1": G1, "G2": G2, "G3": g3, "G4": G4, "G5": G5}, "VERDICT": verdict}
    here = os.path.dirname(os.path.abspath(__file__))
    res["code_md5"] = {n: V.file_md5(os.path.join(here, n)) for n in ("p9geom_lib.py", "p9geom_features.py", "p9geom_run.py", "p9geom_stage1.py")}
    res["code_md5"]["test_p9_exit_geom.py"] = V.file_md5(os.path.join(here, "..", "..", "..", "..", "..", "stack", "tests", "test_p9_exit_geom.py")) if os.path.exists(os.path.join(here, "..", "..", "..", "..", "..", "stack", "tests", "test_p9_exit_geom.py")) else "UNVERIFIED"
    with open(os.path.join(out_dir, "p9geom_results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    L.verify_seal()
    if sys.argv[1] == "features": stage_features(sys.argv[2])
    elif sys.argv[1] == "bars": bars(sys.argv[2])
