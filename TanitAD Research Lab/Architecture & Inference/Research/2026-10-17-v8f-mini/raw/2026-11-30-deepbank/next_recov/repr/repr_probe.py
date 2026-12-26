"""repr_probe.py -- PREREG_REPR_PROBE.md (H-ST-OFFSETREPR-1): does the model's own state at t0 (the input of the O plan head) carry the carried offset?
Estimator of the card: out-of-fold R2 with HistGradientBoostingRegressor (H-ST-OFFSETOBS-1's hyperparameters), 5-fold GroupKFold by clip, PCA to 64 components fit inside each
training fold only, episode-cluster bootstrap over clips B 2000 seed 0. Beside (names nothing): Ridge on the same PCA-64 features; each model on its own rows.
usage: python -I repr_probe.py --rec REPR_T6_s0.npz REPR_T6_s1.npz --banked REC_T6_s0.npz REC_T6_s1.npz --out RESULT_REPR_PROBE_T6.json [--arm-label T6]
       T7: --rec REPR_T7_s0.npz REPR_T7_s1.npz --out RESULT_REPR_PROBE_T7.json   (no --banked: C3 keeps its key check against the T6 records if --keys-from is given, no Pearson)
       python -I repr_probe.py --selftest {carries,blind} --out X.json"""
import argparse
import importlib.util
import json
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OP = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/offset_probe.py"        # imported as is (never edited): the targets, HGB, R2 and the cluster bootstrap
_spec = importlib.util.spec_from_file_location("offset_probe", OP)
OPR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OPR)
HGB, TARGETS, r2, boot_r2 = OPR.HGB, OPR.TARGETS, OPR.r2, OPR.boot_r2
NPC, SEED, ORACLE_M = 64, 0, 0.767          # PCA components; rng seed; the oracle's heading R2 of H-ST-OFFSETOBS-1
M_T = "e_psi"


def hgb():
    return HistGradientBoostingRegressor(**HGB)


def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def oof(model_fn, X, y, groups, ytrain=None, pca=True, plant=None):
    """out-of-fold prediction; PCA (64) fit on the training fold only. ytrain: the target the models are fit on (default y). plant: (column, z) added to one feature column BEFORE the PCA."""
    if plant is not None:
        X = X.copy()
        X[:, plant[0]] += plant[1]
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        if pca:
            p = PCA(n_components=min(NPC, len(tr), X.shape[1]), svd_solver="full", random_state=0).fit(X[tr])
            Xtr, Xte = p.transform(X[tr]), p.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        m = model_fn()
        m.fit(Xtr, (y if ytrain is None else ytrain)[tr])
        pred[te] = m.predict(Xte)
    return pred


def fit_set(X, Y, groups, model=hgb, **kw):
    out = {}
    for t in TARGETS:
        p = oof(model, X, Y[t], groups, **kw)
        out[t] = {"r2": r2(Y[t], p), "ci": boot_r2(Y[t], p, groups)}
    return out


def per_net(fn, X, y, mid, ci):
    """AM1: fit per network (each seed's rows alone: PCA-64 + model inside GroupKFold by clip), the out-of-fold predictions concatenated back in row order."""
    pred = np.empty_like(y)
    for m in np.unique(mid):
        s = mid == m
        pred[s] = fn(X[s], y[s], ci[s], m)
    return pred


def pooled(y, p, ci):
    return {"r2": r2(y, p), "ci": boot_r2(y, p, ci)}


def shuf_net(X, y, ci):
    """C1 for one network: targets permuted across windows within each fold, train and test separately; returns (pred, permuted test target)."""
    rng = np.random.default_rng(SEED)
    pred, ys = np.empty_like(y), np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, ci):
        ytr, yte = y[tr][rng.permutation(len(tr))], y[te][rng.permutation(len(te))]
        p = PCA(n_components=min(NPC, len(tr), X.shape[1]), svd_solver="full", random_state=0).fit(X[tr])
        m = hgb().fit(p.transform(X[tr]), ytr)
        pred[te], ys[te] = m.predict(p.transform(X[te])), yte
    return pred, ys


def probe(X, Y, ci, mid, c3):
    res = {"n_windows": int(len(X)), "n_clips": int(len(np.unique(ci))), "feature_dim": int(X.shape[1]), "n_networks": int(len(np.unique(mid))),
           "target_sd": {t: float(Y[t].std()) for t in TARGETS}, "amendment": "PREREG_REPR_PROBE_AM1.md: per network fit, pooled scoring"}
    ctl = {"C3": c3}
    # C4: constant features (0), per network, pooled score
    c4 = {}
    for t in TARGETS:
        p = per_net(lambda Xs, ys, cs, m: oof(hgb, np.zeros_like(Xs), ys, cs, pca=False), X, Y[t], mid, ci)
        c4[t] = r2(Y[t], p)
    ctl["C4"] = {"r2": c4, "pass": all(v <= 0.01 for v in c4.values())}
    # C2: z-scored e_psi planted in the largest-sd column of EACH network, before that network's PCA
    zpsi = (Y[M_T] - Y[M_T].mean()) / Y[M_T].std()
    cols = {}
    def plant_fit(Xs, ys, cs, m):
        s = mid == m
        col = int(np.argmax(Xs.std(0)))
        cols[int(m)] = {"column": col, "column_sd": float(Xs[:, col].std())}
        return oof(hgb, Xs, zpsi[s], cs, plant=(col, zpsi[s]))
    pp = per_net(plant_fit, X, zpsi, mid, ci)
    ctl["C2"] = {"per_network": cols, "r2": r2(zpsi, pp), "pass": r2(zpsi, pp) >= 0.90, "note": "target = z-scored e_psi; planted per network before its PCA"}
    # C1: shuffled, per network, scored pooled against the permuted targets
    c1 = {}
    for t in TARGETS:
        pr, ys_ = np.empty_like(Y[t]), np.empty_like(Y[t])
        for m in np.unique(mid):
            s = mid == m
            pr[s], ys_[s] = shuf_net(X[s], Y[t][s], ci[s])
        c1[t] = pooled(ys_, pr, ci)
    c1["pass"] = all(c1[t]["ci"][1] <= 0.05 for t in TARGETS)
    ctl["C1"] = c1
    res["controls"] = ctl
    # primary: per network, pooled score
    P = {t: per_net(lambda Xs, ys, cs, m: oof(hgb, Xs, ys, cs), X, Y[t], mid, ci) for t in TARGETS}
    res["F"] = {t: pooled(Y[t], P[t], ci) for t in TARGETS}
    # beside (name nothing): per-seed R2 with intervals; the old single-regressor pooled fit; Ridge per network
    res["per_seed_beside"] = {}
    for m in np.unique(mid):
        s = mid == m
        res["per_seed_beside"][str(int(m))] = {"n_windows": int(s.sum()), "F": {t: pooled(Y[t][s], P[t][s], ci[s]) for t in TARGETS}}
    res["old_single_regressor_beside"] = fit_set(X, Y, ci)
    PR = {t: per_net(lambda Xs, ys, cs, m: oof(ridge, Xs, ys, cs), X, Y[t], mid, ci) for t in TARGETS}
    res["F_ridge_beside"] = {t: pooled(Y[t], PR[t], ci) for t in TARGETS}
    ok = all(v["pass"] is True for v in ctl.values())
    M, lo = res["F"][M_T]["r2"], res["F"][M_T]["ci"][0]
    c1up = c1[M_T]["ci"][1]
    if not ok:
        name = "BLOCKED"
    elif M < 0.20:
        name = "REPR-BLIND"
    elif lo <= c1up:
        name = "REPR-UNRESOLVED"                        # AM1 section 2: counts as REPR-BLIND in the outcome map; every report states it is unresolved
    elif M >= 0.50:
        name = "REPR-CARRIES"
    else:
        name = "REPR-PARTIAL"
    def side(v):
        return "CARRIES" if v >= 0.50 else ("PARTIAL" if v >= 0.20 else "BLIND")
    sides = {k: side(v["F"][M_T]["r2"]) for k, v in res["per_seed_beside"].items()}
    res.update({"M": M, "M_target": M_T, "M_ci": res["F"][M_T]["ci"], "M_fraction_of_oracle": M / ORACLE_M, "controls_pass": ok, "name": name,
                "per_seed_sides": sides, "seeds_straddle_boundary": len(set(sides.values())) > 1,
                "failing_controls": [k for k, v in ctl.items() if v.get("pass") is False]})
    return res



def c3_check(rec, banked):
    """the replay's targets against the banked REC_T6_sK.npz: same window keys, Pearson >= 0.999 per target (the banked own / logged through offset_probe.targets)."""
    out = {"per_record": {}}
    allp = True
    for rp, bp in zip(rec, banked):
        z, b = np.load(rp), np.load(bp)
        same = len(z["ci"]) == len(b["ci"]) and bool((z["ci"] == b["ci"]).all() and (z["t0"] == b["t0"]).all())
        bt = OPR.targets(b["own"], b["logged"])
        pr = {t: (float(np.corrcoef(z[t], bt[t])[0, 1]) if same else None) for t in TARGETS}
        ok = same and all(v >= 0.999 for v in pr.values())
        out["per_record"][rp.replace("\\", "/").split("/")[-1]] = {"same_keys": same, "pearson": pr, "max_abs_diff": {t: float(np.abs(z[t] - bt[t]).max()) for t in TARGETS} if same else None, "pass": ok}
        allp &= ok
    out["pass"] = allp
    return out


def synth(kind, d=512, seed=1):
    """two networks (seeds) x 141 clips x 9 windows, the same clips; each network has its OWN random basis (rank-24 latent, column sd ~0.18 as the real head input). carries: e_psi (and a smaller e_y) are
    a nonlinear function of each network's latent; blind: the targets are independent of the features."""
    rng = np.random.default_rng(seed)
    n1 = 141 * 9
    ci1 = np.repeat(np.arange(141), 9)
    Xs, Ys = [], {"e_psi": [], "e_y": [], "e_x": []}
    for m in range(2):
        Z = rng.normal(0, 1, (n1, 24))
        Xs.append(Z @ rng.normal(0, 0.035, (24, d)) + rng.normal(0, 0.03, (n1, d)))
        sig = np.tanh(Z[:, 0]) * 8.0 + 1.5 * Z[:, 1] * Z[:, 2]
        Ys["e_psi"].append(sig + rng.normal(0, 2.0, n1)); Ys["e_y"].append(0.3 * sig + rng.normal(0, 3.0, n1)); Ys["e_x"].append(rng.normal(0, 7.0, n1))
    Y = {k: np.concatenate(v) for k, v in Ys.items()}
    if kind == "blind":
        Y = {k: rng.permutation(v) for k, v in Y.items()}
    return np.concatenate(Xs).astype(np.float32), Y, np.concatenate([ci1, ci1]), np.repeat([0, 1], n1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", nargs="*", default=[])
    ap.add_argument("--banked", nargs="*", default=[])
    ap.add_argument("--keys-from", nargs="*", default=[], help="T7: the banked T6 records whose window keys the replay must equal (no Pearson: the own track differs per model)")
    ap.add_argument("--selftest", choices=("carries", "blind"))
    ap.add_argument("--arm-label", default="T6")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.selftest:
        X, Y, ci, mid = synth(a.selftest)
        c3 = {"note": "selftest: no banked run", "pass": True}
        res = probe(X, Y, ci, mid, c3)
        res["selftest"] = a.selftest
    else:
        zs = [np.load(p) for p in a.rec]
        X = np.concatenate([z["feat"] for z in zs]).astype(np.float64)
        Y = {t: np.concatenate([z[t] for z in zs]) for t in TARGETS}
        ci = np.concatenate([z["ci"] for z in zs])
        mid = np.concatenate([np.full(len(z["ci"]), i) for i, z in enumerate(zs)])
        if a.banked:
            assert len(a.banked) == len(a.rec)
            c3 = c3_check(a.rec, a.banked)
        else:
            assert len(a.keys_from) == len(a.rec), "no banked records and no --keys-from: C3 cannot be read"
            kk = []
            for rp, bp in zip(a.rec, a.keys_from):
                z, b = np.load(rp), np.load(bp)
                kk.append(bool(len(z["ci"]) == len(b["ci"]) and (z["ci"] == b["ci"]).all() and (z["t0"] == b["t0"]).all()))
            c3 = {"same_keys_as_T6": kk, "pass": all(kk), "note": "no banked record for this arm; window keys equal the T6 records'; the targets differ by model and are not comparable"}
        res = probe(X, Y, ci, mid, c3)
        res["records"] = a.rec
        res["arm_label"] = a.arm_label
    res.update({"prereg": "PREREG_REPR_PROBE.md", "tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU (a representation probe of the model's own state; no recovery claim)",
                "estimator": "AM1: per network (seed) out-of-fold R2, HGB, 5-fold GroupKFold by clip, PCA-64 fit inside each training fold; predictions pooled, R2 pooled; episode-cluster bootstrap over clips B 2000 seed 0", "hgb": HGB,
                "feature_point": "v8f_mini.py:990-992, input of V8FMini.head_o = read_o(cond, sc, pad).flatten(1)",
                "scope": "T1-kin replays the LOGGED frames, so after the pre-roll the frames do not show the own pose; the offset can be sensed only as a mismatch between own odometry and the motion the frames show. This probe measures no recovery under re-perception (T2, not provisioned); a positive result is a T1-kin result."})
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: res[k] for k in ("name", "M", "M_target", "M_ci", "M_fraction_of_oracle", "controls_pass", "failing_controls")}))
    print("R2", {t: round(res["F"][t]["r2"], 3) for t in TARGETS}, "ridge", {t: round(res["F_ridge_beside"][t]["r2"], 3) for t in TARGETS}, "per-seed", res["per_seed_sides"], "old-pooled", {t: round(res["old_single_regressor_beside"][t]["r2"], 3) for t in TARGETS},
          "C1 up", {t: round(res["controls"]["C1"][t]["ci"][1], 3) for t in TARGETS}, "C2", round(res["controls"]["C2"]["r2"], 3), "C4", {t: round(v, 4) for t, v in res["controls"]["C4"]["r2"].items()})
    print("REPR PROBE", res["name"])


if __name__ == "__main__":
    sys.exit(main())
