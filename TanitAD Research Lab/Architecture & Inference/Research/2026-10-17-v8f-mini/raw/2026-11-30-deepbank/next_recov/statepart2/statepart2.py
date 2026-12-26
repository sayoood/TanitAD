"""statepart2.py -- PREREG_STATEPART2.md (H-ST-STATEPART-2).  CPU only, zero training.  usage: python -I statepart2.py
Reuses statepart.py (imported, not edited) for loading, pairing, ref track and the bootstrap."""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
sys.path.insert(0, NR + "/statepart")
import statepart as SP  # noqa: E402

OUT = NR + "/statepart2"
PREREG = NR + "/PREREG_STATEPART2.md"
BAND, BAR = SP.BAND, SP.BAR


def tangents(tr):
    """unit tangent of tr [n,30,2] per step (central diff, one-sided ends); a step where the motion < 1e-3 m takes the last valid tangent.
    returns t [n,30,2], valid [n,30] (False where no valid tangent exists yet)"""
    d = np.gradient(tr, axis=1)
    nrm = np.hypot(d[..., 0], d[..., 1])
    n, K, _ = tr.shape
    t = np.zeros_like(d)
    ok = np.zeros((n, K), bool)
    last = np.zeros((n, 2))
    have = np.zeros(n, bool)
    for k in range(K):
        v = nrm[:, k] >= 1e-3
        last = np.where(v[:, None], d[:, k] / np.maximum(nrm[:, k], 1e-300)[:, None], last)
        have |= v
        t[:, k], ok[:, k] = last, have
    return t, ok


def decompose(cl, ref):
    """per-window REL_along, REL_cross over BAND, validity, and the C1 residual max |a^2+c^2-|e|^2|"""
    e = cl - ref
    t, ok = tangents(ref)
    a = e[..., 0] * t[..., 0] + e[..., 1] * t[..., 1]
    c = e[..., 0] * t[..., 1] - e[..., 1] * t[..., 0]
    valid = ok[:, BAND].all(1)
    res = np.abs(a**2 + c**2 - (e**2).sum(-1))[:, BAND]
    res = np.where(valid[:, None], res, 0.0)
    return np.abs(a[:, BAND]).mean(1), np.abs(c[:, BAND]).mean(1), valid, float(res.max()), a, c


def seed_block2(kind, k):
    A, F = SP.load_run(kind, "aged", k), SP.load_run(kind, "fresh", k)
    z = np.load(SP.REC[kind][k], allow_pickle=True)
    ka, kf = SP.keyed(A), SP.keyed(F)
    kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg, gt = z["own"][ri], z["logged"][ri], z["gt"][ri]
    ref = SP.ref_track(SP.targets(own, lg), A["g"])
    fi = np.array([kf.get(key, -1) for key in ka], dtype=np.int64)
    pair = fi >= 0
    fic = np.clip(fi, 0, None)
    ra, rc, va, c1a, _, _ = decompose(A["cl"], ref)
    fa_all, fc_all, vf, c1f, _, _ = decompose(F["cl"], F["g"])
    ade_fresh = np.where(pair, SP.ade(F["cl"], F["g"])[fic], np.nan)
    rel = SP.ade(A["cl"], ref)
    return {"ra": ra, "rc": rc, "fa": np.where(pair, fa_all[fic], np.nan), "fc": np.where(pair, fc_all[fic], np.nan),
            "valid": va & np.where(pair, vf[fic], False), "pair": pair, "S_eucl": np.where(pair, rel - ade_fresh, np.nan),
            "dv": own[:, SP.P, 3] - lg[:, SP.P, 3], "dv_rec": z["dv"][ri], "group": np.asarray(A["clip_index"]), "c1": max(c1a, c1f), "n_aged": len(ka)}


def r2(x, y):
    X = np.stack([x, np.ones_like(x)], 1)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    ss = ((y - X @ beta) ** 2).sum()
    return float(1 - ss / ((y - y.mean()) ** 2).sum()), [float(b) for b in beta]


def arm(kind):
    bl = [seed_block2(kind, k) for k in (0, 1)]
    cat = lambda key: np.concatenate([b[key] for b in bl])
    use = cat("valid")
    n_aged, n_pair = int(len(use)), int(cat("pair").sum())
    grp = cat("group")[use]
    da, dc = (cat("ra") - cat("fa"))[use], (cat("rc") - cat("fc"))[use]
    per = lambda f: [float(np.mean(f(b)[b["valid"]])) for b in bl]
    out = {"n_aged": n_aged, "n_paired": n_pair, "n_used": int(use.sum()), "n_excluded_no_tangent_or_no_partner": n_aged - int(use.sum()),
           "n_excluded_no_tangent_among_paired": int((cat("pair") & ~use).sum()), "n_episodes": int(len(np.unique(grp))),
           "S_along": {"S": float(da.mean()), "ci95": SP.boot_mean(da, grp), "per_seed": per(lambda b: b["ra"] - b["fa"])},
           "S_cross": {"S": float(dc.mean()), "ci95": SP.boot_mean(dc, grp), "per_seed": per(lambda b: b["rc"] - b["fc"])},
           "S_euclid_all_paired_H1_form": float(np.nanmean(cat("S_eucl"))), "c1_max_residual": max(b["c1"] for b in bl)}
    dv, y = cat("dv")[use], da
    rr, beta = r2(np.abs(dv), y)
    out["speed_cell_beside"] = {"R2_of_(REL_along-F_along)_on_abs_dv": rr, "fit_slope_intercept": beta, "mean_dv": float(dv.mean()), "mean_abs_dv": float(np.abs(dv).mean()),
                                "sign": "own faster than logged > 0", "dv_source": "own[:,P,3]-logged[:,P,3] at the aged state (P=30); max abs diff to the record dv field %.2e" % max(float(np.abs(b["dv"] - b["dv_rec"]).max()) for b in bl)}
    out["_S_eucl_full"] = np.nanmean(cat("S_eucl"))
    return out


def name_of(a, c, ok):
    if not ok:
        return "BLOCKED"
    (al, ah), (cl, ch) = a["ci95"], c["ci95"]
    if al >= BAR and cl >= BAR:
        return "ALONG-DOMINATED" if al > ch else ("CROSS-DOMINATED" if cl > ah else "BOTH")
    if al >= BAR and al > ch:
        return "ALONG-DOMINATED"
    if cl >= BAR and cl > ah:
        return "CROSS-DOMINATED"
    return "UNRESOLVED"


def main():
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    arms = {k: arm(k) for k in ("T6", "T7")}
    t6 = arms["T6"]
    ctl = {}
    ctl["C1"] = {"max_abs_residual_m2": max(a["c1_max_residual"] for a in arms.values()), "tol": 1e-9}
    ctl["C1"]["pass"] = bool(ctl["C1"]["max_abs_residual_m2"] <= 1e-9)
    ref_S = json.load(open(NR + "/statepart/RESULT_STATEPART.json"))["T6_primary"]["band_10_30_PRIMARY"]["S"]
    s_mine = float(t6["_S_eucl_full"])
    ctl["C2"] = {"recomputed_S": s_mine, "H1_json_S": ref_S, "abs_diff": abs(s_mine - ref_S), "abs_diff_vs_card_6.560164": abs(s_mine - 6.560164), "tol": 1e-9}
    ctl["C2"]["pass"] = bool(ctl["C2"]["abs_diff"] <= 1e-9)
    rng = np.random.default_rng(1)
    ang = rng.uniform(0, 2 * np.pi)
    # straight reference at an arbitrary heading, constant speed
    u = np.array([np.cos(ang), np.sin(ang)])
    ref = (np.arange(30)[:, None] * 0.7 * u)[None]
    nrm = np.array([-u[1], u[0]])
    ra, rc, v, _, _, _ = decompose(ref + 2.0 * u, ref)
    sa, sc, v2, _, _, _ = decompose(ref + 2.0 * nrm, ref)
    ctl["C3"] = {"along_shift": [float(ra[0]), float(rc[0])], "cross_shift": [float(sa[0]), float(sc[0])], "valid": [bool(v[0]), bool(v2[0])], "tol": 1e-9}
    ctl["C3"]["pass"] = bool(v[0] and v2[0] and abs(ra[0] - 2) <= 1e-9 and abs(rc[0]) <= 1e-9 and abs(sa[0]) <= 1e-9 and abs(sc[0] - 2) <= 1e-9)
    n_all = 2542
    ctl["C4"] = {"n_aged_T6": t6["n_aged"], "n_excluded_no_tangent_among_paired_T6": t6["n_excluded_no_tangent_among_paired"],
                 "n_excluded_incl_unpaired_T6": t6["n_excluded_no_tangent_or_no_partner"], "share_no_tangent": t6["n_excluded_no_tangent_among_paired"] / n_all, "limit": 0.02}
    ctl["C4"]["pass"] = bool(t6["n_aged"] == n_all and ctl["C4"]["share_no_tangent"] <= 0.02)
    ok = all(ctl[c]["pass"] for c in ("C1", "C2", "C3", "C4"))
    for a in arms.values():
        a.pop("_S_eucl_full")
    res = {"name": name_of(t6["S_along"], t6["S_cross"], ok), "controls_all_pass": ok, "controls": ctl, "T6_primary": t6, "T7_beside_names_nothing": arms["T7"],
           "T7_beside_would_read": name_of(arms["T7"]["S_along"], arms["T7"]["S_cross"], ok), "bar_m": BAR,
           "tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU", "prereg": PREREG, "band": "steps 10-29",
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled",
           "evidence_class": "MEASURED, statepart2.py", "wall_s": round(time.time() - t0, 1)}
    with open(OUT + "/RESULT_STATEPART2.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"name": res["name"], "controls": {c: ctl[c] for c in ("C1", "C2", "C3", "C4")}, "T6": t6, "T7": arms["T7"], "T7_would": res["T7_beside_would_read"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
