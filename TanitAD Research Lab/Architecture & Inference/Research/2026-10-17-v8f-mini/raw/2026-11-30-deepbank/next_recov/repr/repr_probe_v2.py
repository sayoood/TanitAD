"""repr_probe_v2.py -- PREREG_REPR_PROBE_V2.md (H-ST-OFFSETREPR-2): the linear probe of the model's own state at t0 for the carried offset.
Primary M_L: per network, inside a 5-fold GroupKFold by clip: PCA-64 (training fold), StandardScaler, Ridge with alpha from an inner 5-fold GroupKFold by clip on
the training fold over {1e-2 .. 1e4}; out-of-fold predictions pooled over networks, R2 pooled, episode-cluster bootstrap over clips B 2000 seed 0.
Second probe M_N: the first card's HGB (repr_probe.py, per network, PCA-64), read with its own shuffled control C1_N; it can only stop a BLIND (REPR-NONLINEAR).
Controls: C1 shuffled (upper CI <= 0.05), C2 planted (>= 0.90), C3 identity, C4 constant (<= 0.01), C5 boundary sensitivity (planted z + N(0,1): read in [0.40, 0.60]).
Reuses repr_probe.py unchanged (imported). usage:
  python -I repr_probe_v2.py --rec REPR_T6_s0.npz REPR_T6_s1.npz --banked ../replay/REC_T6_s0.npz ../replay/REC_T6_s1.npz --out RESULT_REPR_PROBE_V2_T6.json --arm-label T6
  python -I repr_probe_v2.py --rec REPR_T7_s0.npz REPR_T7_s1.npz --keys-from ../replay/REC_T6_s0.npz ../replay/REC_T6_s1.npz --out RESULT_REPR_PROBE_V2_T7.json --arm-label T7
  python -I repr_probe_v2.py --selftest {linear,carries,products,blind} --out X.json"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repr_probe as RP  # noqa: E402

TARGETS, r2, boot_r2 = RP.TARGETS, RP.r2, RP.boot_r2
NPC, SEED, ORACLE_M, M_T = RP.NPC, RP.SEED, RP.ORACLE_M, RP.M_T
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)
CARD = "PREREG_REPR_PROBE_V2.md"


def lin_fold(Xtr, ytr, gtr, Xte):
    """PCA-64 + scaler fit on the training fold; Ridge alpha chosen by an inner 5-fold GroupKFold by clip on the training fold (least inner MSE)."""
    k = min(NPC, Xtr.shape[0], Xtr.shape[1])
    p = PCA(n_components=k, svd_solver="full", random_state=0).fit(Xtr)
    sc = StandardScaler().fit(p.transform(Xtr))
    Ztr, Zte = sc.transform(p.transform(Xtr)), sc.transform(p.transform(Xte))
    mse = []
    for a in ALPHAS:
        e = 0.0
        for itr, iva in GroupKFold(n_splits=5).split(Ztr, ytr, gtr):
            m = Ridge(alpha=a).fit(Ztr[itr], ytr[itr])
            e += float(((m.predict(Ztr[iva]) - ytr[iva]) ** 2).sum())
        mse.append(e)
    best = ALPHAS[int(np.argmin(mse))]
    return Ridge(alpha=best).fit(Ztr, ytr).predict(Zte), best


def oof_lin(X, y, groups, plant=None, ytest=None, permute=False):
    """out-of-fold linear prediction for one network. plant: (column, signal) added to that column before the PCA. permute: C1 (targets permuted within each fold,
    train and test separately; returns the permuted test target too)."""
    if plant is not None:
        X = X.copy()
        X[:, plant[0]] += plant[1]
    rng = np.random.default_rng(SEED)
    pred, ys, alphas = np.empty_like(y), np.empty_like(y), []
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        ytr, yte = y[tr], y[te]
        if permute:
            ytr, yte = ytr[rng.permutation(len(tr))], yte[rng.permutation(len(te))]
        pr, a = lin_fold(X[tr], ytr, groups[tr], X[te])
        pred[te], ys[te] = pr, yte
        alphas.append(a)
    return pred, ys, alphas


def per_net2(fn, X, y, mid, ci):
    """fit per network; returns pooled-order predictions, pooled-order (possibly permuted) targets and the alphas per network."""
    pred, ys, al = np.empty_like(y), np.empty_like(y), {}
    for m in np.unique(mid):
        s = mid == m
        pred[s], ys[s], al[str(int(m))] = fn(X[s], y[s], ci[s], m)
    return pred, ys, al


def probe2(X, Y, ci, mid, c3):
    res = {"n_windows": int(len(X)), "n_clips": int(len(np.unique(ci))), "feature_dim": int(X.shape[1]), "n_networks": int(len(np.unique(mid))),
           "target_sd": {t: float(Y[t].std()) for t in TARGETS}}
    ctl = {"C3": c3}
    zpsi = (Y[M_T] - Y[M_T].mean()) / Y[M_T].std()
    noise = np.random.default_rng(SEED).normal(0.0, 1.0, len(zpsi))
    cols = {}

    def col_of(Xs, m):
        c = int(np.argmax(Xs.std(0)))
        cols[str(int(m))] = {"column": c, "column_sd": float(Xs[:, c].std())}
        return c
    # C4: constant features (no PCA on a rank-0 matrix: Ridge on zeros predicts the training mean)
    c4 = {}
    for t in TARGETS:
        p = np.empty_like(Y[t])
        for m in np.unique(mid):
            s = mid == m
            for tr, te in GroupKFold(n_splits=5).split(X[s], Y[t][s], ci[s]):
                yy = Y[t][s]
                p[np.where(s)[0][te]] = Ridge(alpha=1.0).fit(np.zeros((len(tr), 1)), yy[tr]).predict(np.zeros((len(te), 1)))
        c4[t] = r2(Y[t], p)
    ctl["C4"] = {"r2": c4, "pass": all(v <= 0.01 for v in c4.values())}
    # C2: planted z (first card's form), linear probe
    pp, _, al2 = per_net2(lambda Xs, ys, cs, m: oof_lin(Xs, ys, cs, plant=(col_of(Xs, m), zpsi[mid == m])), X, zpsi, mid, ci)
    ctl["C2"] = {"per_network": dict(cols), "r2": r2(zpsi, pp), "alphas": al2, "pass": r2(zpsi, pp) >= 0.90, "note": "target = z-scored e_psi, added to the largest-sd column per network before its PCA"}
    # C5 (AM1): planted w = u + n with u = z permuted within each network (independent of the features by construction): the best attainable R2 is 0.50
    rng5 = np.random.default_rng(SEED)
    u = zpsi.copy()
    for m in np.unique(mid):
        s = np.where(mid == m)[0]
        u[s] = zpsi[s][rng5.permutation(len(s))]
    p5, _, al5 = per_net2(lambda Xs, ys, cs, m: oof_lin(Xs, ys, cs, plant=(col_of(Xs, m), u[mid == m] + noise[mid == m])), X, u, mid, ci)
    v5 = r2(u, p5)
    ctl["C5"] = {"r2": v5, "alphas": al5, "pass": 0.40 <= v5 <= 0.60, "note": "AM1: planted w = u + n, u = z-scored e_psi permuted within each network (seed 0), n ~ N(0,1) seed 0; target u; ceiling 0.50; bar [0.40, 0.60]"}
    # C1: shuffled, linear probe
    c1 = {}
    for t in TARGETS:
        pr, ys_, _ = per_net2(lambda Xs, ys, cs, m: oof_lin(Xs, ys, cs, permute=True), X, Y[t], mid, ci)
        c1[t] = RP.pooled(ys_, pr, ci)
    c1["pass"] = all(c1[t]["ci"][1] <= 0.05 for t in TARGETS)
    ctl["C1"] = c1
    res["controls"] = ctl
    # primary: linear probe
    F, alphas = {}, {}
    PL = {}
    for t in TARGETS:
        PL[t], _, alphas[t] = per_net2(lambda Xs, ys, cs, m: oof_lin(Xs, ys, cs), X, Y[t], mid, ci)
        F[t] = RP.pooled(Y[t], PL[t], ci)
    res["F_linear"] = F
    res["alphas_per_target_network_fold"] = alphas
    # second probe: the first card's HGB (per network, PCA-64) and its shuffled control C1_N
    PN = {t: RP.per_net(lambda Xs, ys, cs, m: RP.oof(RP.hgb, Xs, ys, cs), X, Y[t], mid, ci) for t in TARGETS}
    res["F_hgb"] = {t: RP.pooled(Y[t], PN[t], ci) for t in TARGETS}
    c1n = {}
    for t in TARGETS:
        pr, ys_ = np.empty_like(Y[t]), np.empty_like(Y[t])
        for m in np.unique(mid):
            s = mid == m
            pr[s], ys_[s] = RP.shuf_net(X[s], Y[t][s], ci[s])
        c1n[t] = RP.pooled(ys_, pr, ci)
    res["C1_N"] = c1n
    res["per_seed_beside"] = {}
    for m in np.unique(mid):
        s = mid == m
        res["per_seed_beside"][str(int(m))] = {"n_windows": int(s.sum()), "linear": {t: RP.pooled(Y[t][s], PL[t][s], ci[s]) for t in TARGETS},
                                               "hgb": {t: RP.pooled(Y[t][s], PN[t][s], ci[s]) for t in TARGETS}}
    ok = all(v.get("pass") is True for v in ctl.values())
    ML, lo = F[M_T]["r2"], F[M_T]["ci"][0]
    c1up = c1[M_T]["ci"][1]
    MN, lon, c1nup = res["F_hgb"][M_T]["r2"], res["F_hgb"][M_T]["ci"][0], c1n[M_T]["ci"][1]
    nonlinear = MN >= 0.20 and lon > c1nup and c1nup <= 0.05
    if not ok:
        name = "BLOCKED"
    elif ML < 0.20:
        name = "REPR-NONLINEAR" if nonlinear else "REPR-BLIND"
    elif lo <= c1up:
        name = "REPR-UNRESOLVED"
    elif ML >= 0.50:
        name = "REPR-CARRIES"
    else:
        name = "REPR-PARTIAL"

    def side(v):
        return "CARRIES" if v >= 0.50 else ("PARTIAL" if v >= 0.20 else "BLIND")
    sides = {k: side(v["linear"][M_T]["r2"]) for k, v in res["per_seed_beside"].items()}
    res.update({"M_L": ML, "M_L_ci": F[M_T]["ci"], "M_N": MN, "M_N_ci": res["F_hgb"][M_T]["ci"], "M_target": M_T, "M_L_fraction_of_oracle": ML / ORACLE_M,
                "nonlinear_condition": bool(nonlinear), "controls_pass": ok, "name": name, "per_seed_sides_linear": sides,
                "seeds_straddle_boundary": len(set(sides.values())) > 1, "failing_controls": [k for k, v in ctl.items() if v.get("pass") is False]})
    return res


def synth2(kind, d=512, seed=1):
    """the first card's synthetic layout (2 networks x 141 clips x 9 windows, each network its own random basis over a rank-24 latent). linear: e_psi linear in
    the latent; carries: the first card's set (repr_probe.synth); products: e_psi = a product of two latents (zero linear part); blind: targets permuted."""
    if kind in ("carries", "blind"):
        return RP.synth(kind, d=d, seed=seed)
    rng = np.random.default_rng(seed)
    n1 = 141 * 9
    ci1 = np.repeat(np.arange(141), 9)
    Xs, Ys = [], {"e_psi": [], "e_y": [], "e_x": []}
    for m in range(2):
        Z = rng.normal(0, 1, (n1, 24))
        if kind == "even":                      # AM1: latent 0 dominant (sd 3), so the first principal component follows it; e_psi even in it (zero linear part)
            Z[:, 0] *= 3.0
        Xs.append(Z @ rng.normal(0, 0.035, (24, d)) + rng.normal(0, 0.03, (n1, d)))
        if kind == "linear":
            sig = 6.0 * Z[:, 0] + 3.0 * Z[:, 3]
        elif kind == "even":
            sig = 6.0 * (np.abs(Z[:, 0]) - 3.0 * np.sqrt(2.0 / np.pi))
        else:
            sig = 4.0 * Z[:, 1] * Z[:, 2]
        Ys["e_psi"].append(sig + rng.normal(0, 2.0, n1)); Ys["e_y"].append(0.3 * sig + rng.normal(0, 3.0, n1)); Ys["e_x"].append(rng.normal(0, 7.0, n1))
    Y = {k: np.concatenate(v) for k, v in Ys.items()}
    return np.concatenate(Xs).astype(np.float32), Y, np.concatenate([ci1, ci1]), np.repeat([0, 1], n1)


SELFTEST_MUST = {"linear": {"REPR-CARRIES"}, "carries": {"REPR-CARRIES", "REPR-PARTIAL", "REPR-NONLINEAR"}, "even": {"REPR-NONLINEAR"}, "blind": {"REPR-BLIND"},
                 "products": None}   # AM1: products = beside only (the second probe's recorded insensitivity), no requirement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", nargs="*", default=[])
    ap.add_argument("--banked", nargs="*", default=[])
    ap.add_argument("--keys-from", nargs="*", default=[])
    ap.add_argument("--selftest", choices=tuple(SELFTEST_MUST))
    ap.add_argument("--arm-label", default="T6")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.selftest:
        X, Y, ci, mid = synth2(a.selftest)
        res = probe2(X.astype(np.float64), Y, ci, mid, {"note": "selftest: no banked run", "pass": True})
        res["selftest"] = a.selftest
        must = SELFTEST_MUST[a.selftest]
        res["selftest_must"] = sorted(must) if must is not None else "beside only (AM1)"
        res["selftest_pass"] = (res["name"] in must) if must is not None else None
    else:
        zs = [np.load(p) for p in a.rec]
        X = np.concatenate([z["feat"] for z in zs]).astype(np.float64)
        Y = {t: np.concatenate([z[t] for z in zs]) for t in TARGETS}
        ci = np.concatenate([z["ci"] for z in zs])
        mid = np.concatenate([np.full(len(z["ci"]), i) for i, z in enumerate(zs)])
        if a.banked:
            assert len(a.banked) == len(a.rec)
            c3 = RP.c3_check(a.rec, a.banked)
        else:
            assert len(a.keys_from) == len(a.rec), "no banked records and no --keys-from: C3 cannot be read"
            kk = []
            for rp, bp in zip(a.rec, a.keys_from):
                z, b = np.load(rp), np.load(bp)
                kk.append(bool(len(z["ci"]) == len(b["ci"]) and (z["ci"] == b["ci"]).all() and (z["t0"] == b["t0"]).all()))
            c3 = {"same_keys_as_T6": kk, "pass": all(kk), "note": "window keys equal the T6 records'; the targets differ by model"}
        res = probe2(X, Y, ci, mid, c3)
        res["records"] = a.rec
        res["arm_label"] = a.arm_label
    res.update({"prereg": CARD, "tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU (a representation probe of the model's own state; no recovery claim)",
                "estimator": "per network: PCA-64 (training fold) + StandardScaler + Ridge, alpha by inner 5-fold GroupKFold by clip over " + str(list(ALPHAS)) +
                             "; outer 5-fold GroupKFold by clip; predictions pooled, R2 pooled; episode-cluster bootstrap over clips B 2000 seed 0. Second probe: the first card's HGB.",
                "feature_point": "v8f_mini.py:990-992, input of V8FMini.head_o = read_o(cond, sc, pad).flatten(1)",
                "scope": "T1-kin replays the LOGGED frames; the offset can be sensed only as a mismatch between own odometry and the motion the frames show. No T2 claim; a positive result is a T1-kin result."})
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    ctl = res["controls"]
    print(json.dumps({k: res[k] for k in ("name", "M_L", "M_L_ci", "M_N", "M_N_ci", "controls_pass", "failing_controls")}))
    print("linear", {t: round(res["F_linear"][t]["r2"], 3) for t in TARGETS}, "hgb", {t: round(res["F_hgb"][t]["r2"], 3) for t in TARGETS},
          "C1 up", {t: round(ctl["C1"][t]["ci"][1], 3) for t in TARGETS}, "C1_N up", {t: round(res["C1_N"][t]["ci"][1], 3) for t in TARGETS},
          "C2", round(ctl["C2"]["r2"], 3), "C5", round(ctl["C5"]["r2"], 3), "C4", {t: round(v, 4) for t, v in ctl["C4"]["r2"].items()}, "seeds", res["per_seed_sides_linear"])
    if a.selftest:
        print("SELFTEST", a.selftest, res["name"], {True: "PASS", False: "FAIL", None: "BESIDE"}[res["selftest_pass"]])
    print("REPR PROBE V2", res["name"])


if __name__ == "__main__":
    sys.exit(main())
