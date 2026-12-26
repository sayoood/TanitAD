"""power173.py -- card ADD173 sizing (before the card's freeze; reads only data ADD171 already scored): how does the planted ORACLE
(EGO ridge + OOF ridge on the planted feature itself, on the planted label; diag171's 'oracle_ridge_s') scale with the number of clips?

The token files ADD171 planted from are gone (C:/Users/Admin/wua_work/add170 was removed after ADD171), so the planted feature is SYNTHETIC
with the structure diag171 measured on the real one: z-scored, between-clip variance share 0.92 (diag171: 0.90 to 0.94 on mid), planted at
ADD171's amplitude (label + 0.5 sd(label) x s). Labels, EGO, rows, folds and the bootstrap are ADD171's own (crop170.build_rows, in memory).
POOL-MID; clip subsamples 25/50/75/100 %; at each fraction 20 draws (subset rng d and feature rng 1000 + d).
Control kS: ADD171's measured oracles (+0.0844 MID-DEP, +0.1238 MID-CROP) lie inside the 5 to 95 % range of the 100 % synthetic draws.
  python -I power173.py  -> C:/Users/Admin/wua_work/add173/POWER.json
"""
import json, os, sys, time
sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua"); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add170")
import wua_a1 as A1  # noqa: E402  (unedited)
import crop170 as C0  # noqa: E402  (unedited; build_rows only, nothing written)

OUT = "C:/Users/Admin/wua_work/add173"
LAB = "C:/Users/Admin/wua_work/pool400/labels/WUA_LABELS.npz"
FRACS, NDRAW, SHARE, AMP = (0.25, 0.5, 0.75, 1.0), 20, 0.92, 0.5
MEAS = {"MID-DEP-8x20": 0.0844, "MID-CROP-8x20": 0.1238}


def synth_s(ci, d):
    rng = np.random.default_rng(1000 + d); u = rng.standard_normal(ci.max() + 1)
    s = np.sqrt(SHARE) * u[ci] + np.sqrt(1 - SHARE) * rng.standard_normal(len(ci))
    return (s - s.mean()) / s.std()


def oracle(yp, s, EG, ci, clips):
    from sklearn.linear_model import RidgeCV
    fo = A1.fold_of(clips)[ci]; pe = A1.oof_ridge(EG, yp, ci, fo); P = np.full(len(yp), np.nan)
    for f in range(5):
        fr = np.where(fo != f)[0]; te = np.where(fo == f)[0]
        base = np.zeros(len(yp)); base[fr] = A1.oof_ridge(EG[fr], yp[fr], ci[fr], fo[fr]); base[te] = A1.oof_ridge(EG, yp, ci, fo, only=f)[te]
        r = yp - base; S1 = s[:, None]; mu, sd = S1[fr].mean(0), S1[fr].std(0) + 1e-6
        m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((S1[fr] - mu) / sd, r[fr]); P[te] = base[te] + m.predict((S1[te] - mu) / sd)
    st = A1.r2_stats(yp, P, pe, ci, A1.boot_w(len(clips)))
    return float(st["delta"]), [float(st["ci"][0]), float(st["ci"][1])]


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    R, lab_sha = C0.build_rows("POOL-MID"); rows = R["rows"]; clips = [str(c) for c in R["clips"]]
    L = np.load(LAB, allow_pickle=True); names = [str(x) for x in L["names"]]; y = L["Y"][:, names.index("lead_gap")][rows].astype(np.float64)
    ci0 = R["clip_idx"][rows]; EG = R["egoh"][rows]; uc = np.unique(ci0)
    out = {"card": "ADD173", "step": "power (pre-freeze; ADD171's POOL-MID labels, synthetic planted feature)", "label_sha256": lab_sha,
           "n_rows": int(len(rows)), "n_clips": int(len(uc)), "share": SHARE, "amp": AMP, "fracs": {}}
    assert len(rows) == 4179 and len(uc) == 146, (len(rows), len(uc))
    for fr in FRACS:
        dr = []
        for d in range(NDRAW):
            keep = uc if fr == 1 else np.sort(np.random.default_rng(d).choice(uc, size=int(round(fr * len(uc))), replace=False))
            m = np.isin(ci0, keep); remap = {c: k for k, c in enumerate(keep)}
            ci = np.array([remap[c] for c in ci0[m]]); cl = [clips[c] for c in keep]
            s = synth_s(ci, d); yp = y[m] + AMP * y[m].std() * s
            dl, cint = oracle(yp, s, EG[m], ci, cl)
            dr.append({"draw": d, "n_clips": int(len(keep)), "n_rows": int(m.sum()), "delta": dl, "ci": cint})
        D = np.array([x["delta"] for x in dr]); HW = np.array([(x["ci"][1] - x["ci"][0]) / 2 for x in dr]); LB = np.array([x["ci"][0] for x in dr])
        out["fracs"][str(fr)] = {"n_clips": dr[0]["n_clips"], "mean_delta": float(D.mean()), "sd_delta": float(D.std()), "q05_delta": float(np.quantile(D, 0.05)),
                                 "q95_delta": float(np.quantile(D, 0.95)), "mean_halfwidth": float(HW.mean()),
                                 "share_bar_pass": float(np.mean((D >= 0.10) & (LB > 0))), "share_lb_ge_010": float(np.mean(LB >= 0.10)), "draws": dr}
        print(fr, dr[0]["n_clips"], f"mean {D.mean():+.4f} sd {D.std():.4f} hw {HW.mean():.4f} bar-pass {np.mean((D >= 0.10) & (LB > 0)):.2f} {time.time() - t0:.0f}s", flush=True)
    f1 = out["fracs"]["1.0"]
    out["kS"] = {a: {"measured": v, "q05": f1["q05_delta"], "q95": f1["q95_delta"], "PASS": bool(f1["q05_delta"] <= v <= f1["q95_delta"])} for a, v in MEAS.items()}
    n = np.array([out["fracs"][str(f)]["n_clips"] for f in FRACS], float); hw = np.array([out["fracs"][str(f)]["mean_halfwidth"] for f in FRACS])
    b, a = np.polyfit(np.log(n), np.log(hw), 1); pred = np.exp(a + b * np.log(n))
    out["hw_fit"] = {"exponent": float(b), "log_coef": float(a), "r2": float(1 - ((hw - pred) ** 2).sum() / ((hw - hw.mean()) ** 2).sum()), "n_points": 4,
                     "window_clips": [float(n.min()), float(n.max())]}
    import psutil
    out["peak_wset_MB"] = round(psutil.Process().memory_info().peak_wset / 2 ** 20, 1); out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(f"{OUT}/POWER.json", "w"), indent=1)
    print(json.dumps({"kS": out["kS"], "hw_fit": out["hw_fit"], "peak": out["peak_wset_MB"]}), flush=True)


if __name__ == "__main__":
    main()
