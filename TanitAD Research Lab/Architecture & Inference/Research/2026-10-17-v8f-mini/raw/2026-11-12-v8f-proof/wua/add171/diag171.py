"""ADD171 post-hoc diagnostic, beside the card, deciding no name: why did every arm's planted control fail?
Reads the same arrays as train171.py (imported, unedited) and asks, per arm, on the planted label y + 0.5 sd s:
  oracle   : EGO ridge + OOF ridge on s itself (the ceiling at this n)
  corr     : max |corr| between s and any of the 192 read features, per outer fold (is the cue in the features?)
  hgb_es   : the card's read (early stopping on the inner clip split), with tree counts
  hgb_fixK : the same regressor at fixed K trees, no early stopping
  ridge_ff : EGO ridge + OOF ridge on the 192 read features
"""
import json, sys, time
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add171")
import train171 as T  # noqa: E402  (unedited)
A1, P9 = T.A1, T.P9


def resid_read(F, EG, y, ci, fo, seed, mode, K=None):
    P = np.full(len(y), np.nan); its = []
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    for f in range(5):
        vc = T.inner_val(ci, fo, f, seed); isva = np.array([c in vc for c in ci])
        tr = np.where((fo != f) & ~isva)[0]; va = np.where((fo != f) & isva)[0]; te = np.where(fo == f)[0]
        fr = np.where(fo != f)[0]; base = np.zeros(len(y))
        base[fr] = A1.oof_ridge(EG[fr], y[fr], ci[fr], fo[fr]); base[te] = A1.oof_ridge(EG, y, ci, fo, only=f)[te]
        Ff = F[f] if isinstance(F, dict) else F
        r = y - base
        if mode == "es":
            q, it = T.fit_hgb(Ff, r, tr, va, te, seed)
        elif mode == "fix":
            m = HGB(max_iter=K, early_stopping=False, random_state=seed, **T.HGBP).fit(Ff[fr], r[fr]); q, it = m.predict(Ff[te]), K
        elif mode == "ridge":
            from sklearn.linear_model import RidgeCV
            mu, sd = Ff[fr].mean(0), Ff[fr].std(0) + 1e-6
            m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((Ff[fr] - mu) / sd, r[fr]); q, it = m.predict((Ff[te] - mu) / sd), float(m.alpha_)
        P[te] = base[te] + q; its.append(it)
    return P, its


def main(arm):
    t0 = time.time(); D = T.load_arm(arm); X, EG, y, ci, fo = D["X"], D["EG"], D["y"], D["ci"], D["fo"]
    W = A1.boot_w(len(D["clips"])); s = T.plant_signal(X); FF = T.token_feats(X, fo, 0); del X
    yp = y + T.PLANT_A * y.std() * s; pe = A1.oof_ridge(EG, yp, ci, fo)
    out = {"arm": arm, "n": int(len(y)), "sd_y": float(y.std()), "share_planted_var": float((T.PLANT_A * y.std() * s).var() / yp.var()),
           "s_kurtosis": float(((s - s.mean()) ** 4).mean() / s.var() ** 2), "s_between_clip_var_share":
           float(np.var([s[ci == c].mean() for c in np.unique(ci)]) / s.var())}
    out["corr_max_per_fold"] = [float(np.nanmax(np.abs([np.corrcoef(s, FF[f][:, j])[0, 1] for j in range(FF[f].shape[1])]))) for f in range(5)]
    S1 = {f: s[:, None] for f in range(5)}
    for key, (F, mode, K) in {"oracle_ridge_s": (S1, "ridge", None), "hgb_es": (FF, "es", None), "hgb_fix100": (FF, "fix", 100),
                              "hgb_fix300": (FF, "fix", 300), "ridge_ff": (FF, "ridge", None), "hgb_es_on_s": (S1, "es", None)}.items():
        P, its = resid_read(F, EG, yp, ci, fo, 0, mode, K); st = A1.r2_stats(yp, P, pe, ci, W)
        out[key] = {"delta": st["delta"], "ci": st["ci"], "its": its}
        print(arm, key, f"{st['delta']:+.4f} [{st['ci'][0]:+.4f}, {st['ci'][1]:+.4f}]", its, f"{time.time() - t0:.0f}s", flush=True)
    out["peak_wset_MB"] = P9.peak_mb(); out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(f"{T.OUT}/DIAG_{arm}.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("arm", "share_planted_var", "s_kurtosis", "s_between_clip_var_share", "corr_max_per_fold")}), flush=True)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
