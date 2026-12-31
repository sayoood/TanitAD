"""offset_probe.py -- PREREG_OFFSET_PROBE.md (H-ST-OFFSETOBS-1): is the carried offset at t0 (own pose minus logged pose after the
30-step pre-roll, in the logged t0 frame) recoverable from what a 16-frame window could show, with perfect odometry?
usage: python -I offset_probe.py --rec REC_T6_s0.npz REC_T6_s1.npz --banked OFFS_s0.npz OFFS_s1.npz --out RESULT_OFFSET_PROBE.json
       python -I offset_probe.py --selftest {visible,hidden} --out X.json   (synthetic records; visible must name RECOVERABLE, hidden TIER-LIMIT)"""
import argparse
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P, W, B, SEED = 30, 15, 2000, 0          # pre-roll steps, window steps (hmax 16 frames), bootstrap draws, rng seed
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=0)
TARGETS = ("e_x", "e_y", "e_psi")
NAMING = ("e_y", "e_psi")
MUTANT = None


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rel(tr, a, b):
    """pose at row b relative to the pose at row a, in a's frame: [n, 3] (dx, dy, dpsi rad)."""
    p = tr[:, b, :2] - tr[:, a, :2]
    c, s = np.cos(tr[:, a, 2]), np.sin(tr[:, a, 2])
    return np.stack([c * p[:, 0] + s * p[:, 1], -s * p[:, 0] + c * p[:, 1], wrap(tr[:, b, 2] - tr[:, a, 2])], 1)


def incs(tr, a, b):
    return np.stack([rel(tr, k, k + 1) for k in range(a, b)], 1)            # [n, b - a, 3]


def compose(own_rel, log_rel):
    """own minus logged at the end, in the logged end frame, for two motions that START AT THE SAME POSE."""
    d = own_rel[:, :2] - log_rel[:, :2]
    c, s = np.cos(log_rel[:, 2]), np.sin(log_rel[:, 2])
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], wrap(own_rel[:, 2] - log_rel[:, 2])], 1)


def targets(own, lg):
    d = own[:, P, :2] - lg[:, P, :2]
    c, s = np.cos(lg[:, P, 2]), np.sin(lg[:, P, 2])
    return {"e_x": c * d[:, 0] + s * d[:, 1], "e_y": -s * d[:, 0] + c * d[:, 1], "e_psi": np.degrees(wrap(own[:, P, 2] - lg[:, P, 2]))}


def deg3(x):
    return np.concatenate([x[..., :2], np.degrees(x[..., 2:3])], -1)


def features(own, lg, gt):
    n = len(own)
    D = {}
    for w in (W, P):
        a, e = P - w, P
        if w == W and MUTANT == "prewindow":               # deliberate regression: read rows 0..15, BEFORE the window (must flip "hidden")
            a, e = 0, W
        orel, lrel = rel(own, a, e), rel(lg, a, e)
        D[w] = deg3(compose(orel, lrel))
        own_part = [deg3(incs(own, a, e)).reshape(n, -1), own[:, a:e + 1, 3], deg3(orel)]
        log_part = [deg3(incs(lg, a, e)).reshape(n, -1), lg[:, a:e + 1, 3], deg3(lrel)]
        road = [gt.reshape(n, -1)]
        if w == W:
            F_win = np.concatenate(own_part + log_part + [D[w]] + road, 1)
            F_scene = np.concatenate(log_part + road, 1)
        else:
            F_all30 = np.concatenate(own_part + log_part + [D[w]] + road, 1)
    planted = np.degrees(incs(own, P - W, P)[:, :, 2].sum(1) - incs(lg, P - W, P)[:, :, 2].sum(1))
    return {"F_win": F_win, "F_scene": F_scene, "F_all30": F_all30}, D, planted


def oof(model_fn, X, y, groups):
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = model_fn()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def r2(y, p):
    return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def boot_r2(y, p, groups, rng_seed=SEED):
    """episode-cluster bootstrap of R2 over clips: [lo, hi] 95 % percentile."""
    u, inv = np.unique(groups, return_inverse=True)
    k = len(u)
    agg = lambda v: np.bincount(inv, weights=v, minlength=k)
    n_c, sy, syy, sse = agg(np.ones_like(y)), agg(y), agg(y * y), agg((y - p) ** 2)
    rng = np.random.default_rng(rng_seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)
    N, SY, SYY, SSE = cnt @ n_c, cnt @ sy, cnt @ syy, cnt @ sse
    r = 1.0 - SSE / (SYY - SY * SY / N)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def boot_mean(x, groups, rng_seed=SEED):
    u, inv = np.unique(groups, return_inverse=True)
    k = len(u)
    n_c, sx = np.bincount(inv, minlength=k).astype(np.float64), np.bincount(inv, weights=x, minlength=k)
    rng = np.random.default_rng(rng_seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)
    m = (cnt @ sx) / (cnt @ n_c)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def pose_only_ade(Y, gt):
    """Amendment 1 (beside): ADE over 30 knots of a planner that executes the human's relative future perfectly from the carried pose."""
    a = np.radians(Y["e_psi"])
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    hx, hy = gt[:, :, 0], gt[:, :, 1]
    px, py = Y["e_x"][:, None] + c * hx - s * hy, Y["e_y"][:, None] + s * hx + c * hy
    return np.hypot(px - hx, py - hy).mean(1)


def fit_set(X, Y, groups, model="hgb"):
    fn = (lambda: HistGradientBoostingRegressor(**HGB)) if model == "hgb" else (lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)))
    out = {}
    for t in TARGETS:
        p = oof(fn, X, Y[t], groups)
        out[t] = {"r2": r2(Y[t], p), "ci": boot_r2(Y[t], p, groups)}
    return out


def probe(own, lg, gt, ci, dpos, dpsi_deg, extra_controls):
    Y = targets(own, lg)
    Fs, D, planted = features(own, lg, gt)
    res = {"n_windows": int(len(own)), "n_clips": int(len(np.unique(ci))),
           "target_abs_mean": {t: float(np.abs(Y[t]).mean()) for t in TARGETS}, "target_sd": {t: float(Y[t].std()) for t in TARGETS}}
    ctl = dict(extra_controls)
    # C1 alignment identity
    d1 = float(np.abs(np.hypot(*(own[:, P, :2] - lg[:, P, :2]).T) - dpos).max())
    d2 = float(np.abs(np.abs(Y["e_psi"]) - dpsi_deg).max())
    ctl["C1"] = {"max_abs_d_dpos_m": d1, "max_abs_d_dpsi_deg": d2, "start_rows_equal_max": float(np.abs(own[:, 0, :3] - lg[:, 0, :3]).max()),
                 "pass": d1 <= 1e-6 and d2 <= 1e-6}
    res["F_win"] = fit_set(Fs["F_win"], Y, ci)
    res["F_scene"] = fit_set(Fs["F_scene"], Y, ci)
    res["F_win_ridge"] = fit_set(Fs["F_win"], Y, ci, model="ridge")
    pa = pose_only_ade(Y, gt)
    res["beside_pose_only_ade_m"] = {"mean": float(pa.mean()), "ci": boot_mean(pa, ci), "median": float(np.median(pa)), "note": "Amendment 1; names nothing"}
    res["R2_D15_nofit"] = {t: r2(Y[t], D[W][:, i]) for i, t in enumerate(TARGETS)}
    res["R2_D30_nofit"] = {t: r2(Y[t], D[P][:, i]) for i, t in enumerate(TARGETS)}
    # C3 positive control
    c3 = fit_set(Fs["F_all30"], Y, ci)
    ctl["C3"] = {"F_all30": c3, "pass": all(c3[t]["r2"] >= 0.90 for t in NAMING)}
    # C4 shuffled control
    perm = np.random.default_rng(SEED).permutation(len(own))
    c4 = fit_set(Fs["F_win"], {t: Y[t][perm] for t in TARGETS}, ci)
    ctl["C4"] = {"F_win_shuffled": c4, "pass": all(c4[t]["ci"][1] <= 0.05 for t in TARGETS)}
    # C5 planted control
    pp = oof(lambda: HistGradientBoostingRegressor(**HGB), Fs["F_win"], planted, ci)
    ctl["C5"] = {"r2": r2(planted, pp), "pass": r2(planted, pp) >= 0.90}
    res["controls"] = ctl
    ok = all(v["pass"] is True for v in ctl.values() if isinstance(v, dict) and "pass" in v and v["pass"] is not None)   # None = not applicable (selftest C2)
    best = max(NAMING, key=lambda t: res["F_win"][t]["r2"])
    M, lo = res["F_win"][best]["r2"], res["F_win"][best]["ci"][0]
    if not ok:
        name = "BLOCKED"
    elif M >= 0.50 and lo > c4[best]["ci"][1]:
        name = "OFFSET-RECOVERABLE"
    elif M >= 0.20:
        name = "OFFSET-PARTIAL"
    else:
        name = "OFFSET-TIER-LIMIT"
    res.update({"M": M, "M_target": best, "M_ci": res["F_win"][best]["ci"], "controls_pass": ok, "name": name,
                "failing_controls": [k for k, v in ctl.items() if isinstance(v, dict) and v.get("pass") is False]})
    return res


def synth(kind, seed=1):
    """141 clips x 9 windows x 2 seeds. Logged: a smooth path. Own: logged motion plus a yaw-rate bias plus small independent jitter. visible:
    the bias is constant over the whole pre-roll (the window shows it, and it predicts the earlier part). hidden: the bias acts only in the
    first 15 steps, before the window."""
    rng = np.random.default_rng(seed)
    n = 141 * 9 * 2
    ci = np.repeat(np.arange(141), 18)
    T = P + 1 + 30
    v = rng.uniform(4, 15, (n, 1)) + np.cumsum(rng.normal(0, 0.05, (n, T)), 1)
    om = np.cumsum(rng.normal(0, 0.004, (n, T)), 1) + rng.normal(0, 0.02, (n, 1))
    def integ(v, om):
        psi = np.concatenate([np.zeros((len(v), 1)), np.cumsum(om[:, :-1] * 0.2, 1)], 1)
        mid = psi[:, :-1] + om[:, :-1] * 0.1           # chord at the midpoint heading, as a curving path: body-frame lateral steps are real values, not rounding noise
        xy = np.concatenate([np.zeros((len(v), 1, 2)), np.cumsum(np.stack([np.cos(mid), np.sin(mid)], -1) * (v[:, :-1] * 0.2)[..., None], 1)], 1)
        return np.concatenate([xy, psi[..., None], v[..., None]], -1)
    lg_full = integ(v, om)
    bias = rng.normal(0, 0.03, (n, 1)) * np.ones((1, T))
    if kind == "hidden":
        bias[:, W:] = 0.0
    jitter = rng.normal(0, 0.002, (n, P + 1))           # own-vs-logged yaw-rate noise at every step, independent of the bias (real runs never match
    own = integ(v[:, :P + 1], om[:, :P + 1] + bias[:, :P + 1] + jitter)    # exactly; an exact match leaves rounding noise the quantile bins can read)
    lg = lg_full[:, :P + 1]
    fut = rel(lg_full, P, P)  # placeholder shape helper
    gt = np.stack([rel(lg_full, P, P + k)[:, :2] for k in range(1, 31)], 1)
    dpos = np.hypot(*(own[:, P, :2] - lg[:, P, :2]).T)
    dpsi = np.abs(np.degrees(wrap(own[:, P, 2] - lg[:, P, 2])))
    del fut
    return own, lg, gt, ci, dpos, dpsi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", nargs="*", default=[])
    ap.add_argument("--banked", nargs="*", default=[])
    ap.add_argument("--selftest", choices=("visible", "hidden"))
    ap.add_argument("--mutant", choices=("prewindow",))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global MUTANT
    MUTANT = a.mutant
    assert not (a.mutant and not a.selftest), "a mutant runs on synthetic records only"
    if a.selftest:
        own, lg, gt, ci, dpos, dpsi = synth(a.selftest)
        res = probe(own, lg, gt, ci, dpos, dpsi, {"C2": {"note": "selftest: no banked run", "pass": None}})
        res["selftest"] = a.selftest
    else:
        assert len(a.rec) == len(a.banked) >= 1
        parts, c2 = [], {}
        for rp, bp in zip(a.rec, a.banked):
            z, b = np.load(rp), np.load(bp)
            m = b["kind"] == "model"
            key = {(int(c), int(t)): float(d) for c, t, d in zip(b["ci"][m], b["t0"][m], b["dpos"][m])}
            bd = np.array([key[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])])
            ad = np.abs(bd - z["dpos"])
            pr = float(np.corrcoef(bd, z["dpos"])[0, 1])
            c2[rp.replace("\\", "/").split("/")[-1]] = {"n": int(len(bd)), "n_banked_model": int(m.sum()), "pearson": pr, "median_abs_d_m": float(np.median(ad)),
                                                       "max_abs_d_m": float(ad.max()), "pass": bool(pr >= 0.99 and np.median(ad) <= 0.01 and len(bd) == int(m.sum()))}
            parts.append(z)
        cat = lambda k: np.concatenate([np.asarray(z[k]) for z in parts])
        res = probe(cat("own"), cat("logged"), cat("gt"), cat("ci"), cat("dpos"), cat("dpsi_deg"),
                    {"C2": {"per_record": c2, "pass": all(v["pass"] for v in c2.values())}})
        res["records"] = a.rec
    res.update({"prereg": "PREREG_OFFSET_PROBE.md", "tier": "T1-kin/hb0.2, aged P30 grid (oracle-feature probe, no model call)",
                "estimator": "out-of-fold R2, 5-fold GroupKFold by clip, episode-cluster bootstrap B 2000 seed 0", "hgb": HGB})
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: res[k] for k in ("name", "M", "M_target", "M_ci", "controls_pass", "failing_controls")}))
    print("R2 F_win", {t: round(res["F_win"][t]["r2"], 3) for t in TARGETS}, "F_scene", {t: round(res["F_scene"][t]["r2"], 3) for t in TARGETS},
          "D15 nofit", {t: round(v, 3) for t, v in res["R2_D15_nofit"].items()}, "pose-only ADE", res["beside_pose_only_ade_m"])
    print("OFFSET PROBE", res["name"])


if __name__ == "__main__":
    sys.exit(main())
