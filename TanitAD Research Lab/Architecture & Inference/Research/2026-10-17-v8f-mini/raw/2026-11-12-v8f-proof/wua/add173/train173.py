"""train173.py -- card ADD173 (PREREG_V8F_PROOF_ADD173.md): ADD171's B2 read (train171.py, imported unedited) with the fixed-share planted
control (section 6) and the read's learning curve (section 7).

  python -I train173.py --arm FAR-DEP-8x20          -> OUT/ARM173_FAR-DEP-8x20.json  (train171.run_arm cells + section 6)
  python -I train173.py --arm MID-DEP-8x20 --curve  -> + the learning curve (section 7)
  python -I train173.py --assemble                  -> OUT/RESULT_ADD173_S1.json (names, stop rule)
Paths are train171's (T.SRC, T.OUT, ...); a wrapper may re-point them (box 2) before calling main().
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
for p in ("F:/TanitAD-scratch/v8proof/wua/add171", "F:/TanitAD-scratch/v8proof/wua/add173"):
    if p not in sys.path:
        sys.path.append(p)
import train171 as T  # noqa: E402  (unedited)
A1, P9 = T.A1, T.P9
OUT173 = "C:/Users/Admin/wua_work/add173"
SHARE, SYN_RNG, NULL_RNG, C1_RNG, CURVE_FR, CURVE_DRAWS, CURVE_RNG = 0.20, 1000, 2000, 7, (0.25, 0.5, 0.75, 1.0), 3, 300
REF171 = "F:/TanitAD-scratch/v8proof/wua/add171/results"


def synth_cue(ci, rng_seed, share=0.92):
    rng = np.random.default_rng(rng_seed); u = rng.standard_normal(ci.max() + 1)
    s = np.sqrt(share) * u[ci] + np.sqrt(1 - share) * rng.standard_normal(len(ci))
    return (s - s.mean()) / s.std()


def plant_fixed(cue, y, fo):
    """section 6: per outer fold f, on its training rows F: b_f = cov_F(cue, y) / var_F(y); c_f = cue - b_f (y - mean_F y);
    a_f = sqrt(SHARE / (1 - SHARE)) sd_F(y) / sd_F(c_f) (= 0.5 sd_F(y) / sd_F(c_f) at SHARE 0.20); yp_f = y + a_f c_f."""
    out, shares = {}, []
    for f in range(5):
        F = fo != f; yF, sF = y[F], cue[F]
        b = np.cov(sF, yF, bias=True)[0, 1] / yF.var()
        c = cue - b * (y - yF.mean())
        a = np.sqrt(SHARE / (1 - SHARE)) * yF.std() / c[F].std()
        yp = y + a * c
        cov_cy = np.cov(c[F], yF, bias=True)[0, 1]
        shares.append(float((a ** 2) * c[F].var() / (yF.var() + (a ** 2) * c[F].var())))
        out[f] = {"yp": yp, "c": c, "b": float(b), "a": float(a), "cov_c_y_train": float(cov_cy)}
    return out, shares


def score_folds(planted, FF, EG, ci, fo, seed, W, mode, cue=None):
    """every model of fold f trained on yp_f; fold f's test rows scored against yp_f (section 6)."""
    from sklearn.linear_model import RidgeCV
    n = len(ci); yev = np.full(n, np.nan); P = np.full(n, np.nan); PE = np.full(n, np.nan)
    for f in range(5):
        yp = planted[f]["yp"]; te = np.where(fo == f)[0]; fr = np.where(fo != f)[0]
        PE[te] = A1.oof_ridge(EG, yp, ci, fo, only=f)[te]; yev[te] = yp[te]
        if mode == "read":
            q, _ = T.oof_read(FF, EG, yp, ci, fo, seed, True); P[te] = q[te]
        else:  # oracle: EGO ridge + OOF ridge on the cue itself, on the EGO residual (power173 / diag171)
            base = np.zeros(n); base[fr] = A1.oof_ridge(EG[fr], yp[fr], ci[fr], fo[fr]); base[te] = PE[te]
            S1 = cue[:, None]; mu, sd = S1[fr].mean(0), S1[fr].std(0) + 1e-6
            m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((S1[fr] - mu) / sd, (yp - base)[fr]); P[te] = base[te] + m.predict((S1[te] - mu) / sd)
    return A1.r2_stats(yev, P, PE, ci, W)


def r2_boot(y, preds, ci, W):
    """wua_a1.r2_stats' estimator for several predictions under the same clip weights: point R^2 and the B bootstrap R^2 per prediction."""
    nc = W.shape[1]; S = lambda v: np.bincount(ci, weights=v, minlength=nc)
    n = S(np.ones(len(y))); sy = S(y); syy = S(y ** 2)
    N = W @ n; sst = (W @ syy) - (W @ sy) ** 2 / N; sst0 = syy.sum() - sy.sum() ** 2 / n.sum()
    return [(1 - S((y - p) ** 2).sum() / sst0, 1 - (W @ S((y - p) ** 2)) / sst) for p in preds]


def curve(D, W):
    """section 7: per outer fold, training clips subsampled; EGO ridge and the read trained on the subsample; seeds 0 and 1."""
    X, EG, y, ci, fo = D["X"], D["EG"], D["y"], D["ci"], D["fo"]; n = len(y); res = {}
    cue = T.plant_signal(X); planted, _ = plant_fixed(cue, y, fo)
    for sd in T.SEEDS:
        for fr in CURVE_FR:
            for d in (range(CURVE_DRAWS) if fr < 1 else [0]):
                P = np.full(n, np.nan); PE = np.full(n, np.nan); PP = np.full(n, np.nan); PPE = np.full(n, np.nan); ntr = []
                for f in range(5):
                    te = np.where(fo == f)[0]; trc = np.unique(ci[fo != f])
                    keep = trc if fr == 1 else np.random.default_rng(CURVE_RNG + d).choice(trc, size=int(round(fr * len(trc))), replace=False)
                    R = np.sort(np.concatenate([np.where(np.isin(ci, keep) & (fo != f))[0], te])); ntr.append(int(len(keep)))
                    FFs = T.token_feats(X[R], fo[R], sd); loc = np.isin(R, te)
                    q, _ = T.oof_read(FFs, EG[R], y[R], ci[R], fo[R], sd, True); P[te] = q[loc]
                    PE[te] = A1.oof_ridge(EG[R], y[R], ci[R], fo[R], only=f)[loc]
                    yp = planted[f]["yp"]
                    qp, _ = T.oof_read(FFs, EG[R], yp[R], ci[R], fo[R], sd, True); PP[te] = qp[loc]
                    PPE[te] = A1.oof_ridge(EG[R], yp[R], ci[R], fo[R], only=f)[loc]
                yev = np.concatenate([planted[f]["yp"][fo == f] for f in range(5)]); order = np.concatenate([np.where(fo == f)[0] for f in range(5)])
                ypv = np.full(n, np.nan); ypv[order] = yev
                key = f"seed{sd}|{fr}|{d}"
                res[key] = {"train_clips_per_fold": ntr, "real": A1.r2_stats(y, P, PE, ci, W), "planted_B": A1.r2_stats(ypv, PP, PPE, ci, W),
                            "_P": P, "_PE": PE}
                print(f"curve {key} real {res[key]['real']['delta']:+.4f} planted-B {res[key]['planted_B']['delta']:+.4f} ntr {ntr}", flush=True)
        # top-two slope, paired on the same test rows: [R2(P100) - R2(PE100)] - [R2(P75,d0) - R2(PE75,d0)]
        a, b = res[f"seed{sd}|1.0|0"], res[f"seed{sd}|0.75|0"]
        (f1, f1b), (e1, e1b), (f2, f2b), (e2, e2b) = r2_boot(y, [a["_P"], a["_PE"], b["_P"], b["_PE"]], ci, W)
        dd = (f1b - e1b) - (f2b - e2b)
        res[f"slope_top2_seed{sd}"] = {"delta": float((f1 - e1) - (f2 - e2)), "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))],
                                       "draw_75": 0}
    for k in list(res):
        if isinstance(res[k], dict):
            res[k].pop("_P", None); res[k].pop("_PE", None)
    pts = {}
    for fr in CURVE_FR:
        ks = [k for k in res if k.count("|") == 2 and k.split("|")[1] == str(fr)]
        pts[str(fr)] = {"mean_real": float(np.mean([res[k]["real"]["delta"] for k in ks])), "mean_train_clips": float(np.mean([np.mean(res[k]["train_clips_per_fold"]) for k in ks]))}
    xs = np.log([pts[str(fr)]["mean_train_clips"] for fr in CURVE_FR]); ys = np.array([pts[str(fr)]["mean_real"] for fr in CURVE_FR])
    sl, ic = np.polyfit(xs, ys, 1); pr = ic + sl * xs; r2 = float(1 - ((ys - pr) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()) if ys.var() > 0 else 0.0
    res["points"] = pts
    res["fit_log_clips"] = {"slope_per_log_clip": float(sl), "r2": r2, "n": 4, "window_train_clips_per_fold": [float(np.exp(xs.min())), float(np.exp(xs.max()))],
                            "quotable": bool(r2 >= 0.80), "note": "dR^2 against log(training clips per fold); no extrapolation beyond 2 x the largest size"}
    return res


def run(arm, do_curve):
    t0 = time.time(); os.makedirs(OUT173, exist_ok=True)
    T.OUT = OUT173
    T.run_arm(arm)                                       # ADD171's cells and controls (its own planted control reported beside)
    base = json.load(open(f"{OUT173}/ARM_{arm}.json"))
    D = T.load_arm(arm); X, EG, y, ci, fo = D["X"], D["EG"], D["y"], D["ci"], D["fo"]; W = A1.boot_w(len(D["clips"]))
    cue = T.plant_signal(X); FF0 = T.token_feats(X, fo, 0)
    pl_s, sh_s = plant_fixed(cue, y, fo)
    syn = synth_cue(ci, SYN_RNG); pl_syn, sh_syn = plant_fixed(syn, y, fo)
    yc1 = P9.derange_rows(ci, D["t"], y, C1_RNG); nul = synth_cue(ci, NULL_RNG); pl_nul, sh_nul = plant_fixed(nul, yc1, fo)
    shares = sh_s + sh_syn + sh_nul
    st_pb = score_folds(pl_s, FF0, EG, ci, fo, 0, W, "read")
    st_sy = score_folds(pl_syn, None, EG, ci, fo, 0, W, "oracle", cue=syn)
    st_nu = score_folds(pl_nul, FF0, EG, ci, fo, 0, W, "read")
    print(f"{arm} planted-B {st_pb['delta']:+.4f} {st_pb['ci']} sanity-B {st_sy['delta']:+.4f} {st_sy['ci']} null-B {st_nu['delta']:+.4f} {st_nu['ci']} "
          f"{time.time() - t0:.0f}s", flush=True)
    sec6 = {"share_check": {"shares": shares, "max_abs_err": float(max(abs(s - SHARE) for s in shares)), "PASS": bool(max(abs(s - SHARE) for s in shares) <= 1e-6)},
            "planted_B": {"delta": st_pb["delta"], "ci": st_pb["ci"], "PASS": bool(st_pb["delta"] >= T.BAR and st_pb["ci"][0] > 0),
                          "b_per_fold": [pl_s[f]["b"] for f in range(5)], "a_per_fold": [pl_s[f]["a"] for f in range(5)]},
            "sanity_B": {"delta": st_sy["delta"], "ci": st_sy["ci"], "PASS": bool(st_sy["delta"] >= T.BAR and st_sy["ci"][0] > 0)},
            "null_B": {"delta": st_nu["delta"], "ci": st_nu["ci"], "label": P9.label(st_nu)[0],
                       "PASS": bool(P9.label(st_nu)[0] == "NOT-ENCODED" and st_nu["ci"][0] <= 0 <= st_nu["ci"][1])}}
    del FF0
    ref = json.load(open(f"{REF171}/ARM_{arm}.json"))["cells"]
    beside = {f"seed{s}": {"this": base["cells"][f"seed{s}"]["vs_ego_ridge"]["delta"], "add171": ref[f"seed{s}"]["vs_ego_ridge"]["delta"]} for s in T.SEEDS}
    out = {"card": "ADD173", "arm": arm, "add171_run_arm": base, "section6": sec6, "cells_vs_add171_beside": beside}
    if do_curve:
        out["curve"] = curve(D, W)
    out["peak_wset_MB"] = P9.peak_mb(); out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(f"{OUT173}/ARM173_{arm}.json", "w"), indent=1)
    print(json.dumps({"arm": arm, "computed_name": base["computed_name"], "section6": {k: v.get("PASS") for k, v in sec6.items()},
                      "peak": out["peak_wset_MB"], "s": out["seconds"]}), flush=True)


def assemble():
    res = {"card": "ADD173", "stage": 1, "tier": "T0", "arms": {}}
    for arm in ("MID-DEP-8x20", "FAR-DEP-8x20"):
        p = f"{OUT173}/ARM173_{arm}.json"
        if not os.path.exists(p):
            continue
        r = json.load(open(p)); b = r["add171_run_arm"]; s6 = r["section6"]
        glob_ok = bool(b["kR"] < 1e-6 and s6["share_check"]["PASS"])
        arm_ok = bool(b["kX"]["PASS"] and b["c1"]["PASS"] and b["shuffled"]["PASS"] and s6["null_B"]["PASS"])
        if not glob_ok or not arm_ok:
            name = f"B2F-{arm}-WITHHELD"
        elif not (s6["planted_B"]["PASS"] and s6["sanity_B"]["PASS"]):
            name = f"B2F-{arm}-INSTRUMENT-LIMITED"
        else:
            name = f"B2F-{arm}-{b['computed_name']}"
        res["arms"][arm] = {"name": name, "computed_read": b["computed_name"], "global_ok": glob_ok, "arm_ok": arm_ok}
        if "curve" in r:
            sl = [r["curve"][f"slope_top2_seed{s}"] for s in T.SEEDS]
            flat = all(x["ci"][0] <= 0 <= x["ci"][1] for x in sl)
            res["arms"][arm]["top2_flat"] = flat
            stop = bool(name.endswith("-NOT") and flat)
            res["stop_rule"] = {"stage2_run": not stop, "reason": "MID-DEP NOT with passing controls and a flat top-two slope" if stop else "otherwise"}
    json.dump(res, open(f"{OUT173}/RESULT_ADD173_S1.json", "w"), indent=1); print(json.dumps(res, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--arm"); ap.add_argument("--curve", action="store_true"); ap.add_argument("--assemble", action="store_true")
    a = ap.parse_args(argv)
    if a.assemble:
        return assemble()
    run(a.arm, a.curve)


if __name__ == "__main__":
    main()
