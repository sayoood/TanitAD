"""probe_design_diag.py -- ADD179 design diagnostic (beside, decides nothing; CPU, zero training).

Why is ADD157's frozen L2 lead-gap probe weak (train CV R^2 0.36, eval R^2 0.35-0.40) and near-orthogonal
(cos 0.01-0.25) to a ridge fitted on eval-141 states? Three candidate causes, measured on base RH_s<b>:
  (data)  115 labelled clips for 128 dims       -> fit on every EVERY-th train clip (default 4);
  (grid)  lambda at the grid edge (100)          -> grid 0.01 .. 1e5;
  (align) label frame k = 2j may be misaligned   -> CV R^2 for label shifts k = 2j + s, s in SHIFTS.
For the best (shift, lambda) it reports the probe's TRANSFER R^2 on the base's eval-141 L2 states
(C:/Users/Admin/wua_work/ext/WUA_RH_s<b>.npz, the ADD155 extraction) and its cosine with an eval-fitted
ridge at the same lambda. Saves states to a scratch npz (re-creatable) so a second pass is cheap.
Reads only; writes PROBE_DESIGN_DIAG_s<b>.json in --out. The train subset never touches eval-141 (p3).
"""
import argparse, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_probe as FP  # noqa: E402  (subset rule, model loader, ridge; read-only reuse)
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1  # noqa: E402

LAMS = (0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5)
SHIFTS = (-2, -1, 0, 1, 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, required=True)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    FP.EVERY = a.every
    sub, n_man, n_keep = FP.subset()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, f"states_s{a.base}_every{a.every}.npz")
    z = np.load(FP.LEAD, allow_pickle=True)
    sh, kk, ld, gp = (np.asarray(z["sha12"]).astype(str), np.asarray(z["k"], np.int64),
                      np.asarray(z["lead"], np.int64), np.asarray(z["gap"], np.float64))
    t0 = time.time()
    if os.path.exists(cache):
        C = np.load(cache)
        Z, CI, J = C["Z"], C["CI"], C["J"]
    else:
        m, _ = FP.load_model(a.base)
        wm = m.wm
        Zs, CIs, Js = [], [], []
        with torch.no_grad():
            for ci, r in enumerate(sub):
                sel = sh == r["sha12"]
                if not (ld[sel] == 1).any():
                    continue
                d = torch.load(f"{FP.TRAIN}/{r['file']}", map_location="cpu", weights_only=False)
                adapt = m._encode({"feats": d["pool4x10"].float()[None]})[0]
                z2 = wm.stack.encoders[0](wm.z1(adapt[None])[0]).float().numpy()
                Zs.append(z2); CIs.append(np.full(len(z2), ci)); Js.append(np.arange(len(z2)))
                if (ci + 1) % 100 == 0:
                    print(f"[diag s{a.base}] {ci + 1}/{len(sub)} clips {time.time() - t0:.0f}s", flush=True)
        Z, CI, J = np.concatenate(Zs), np.concatenate(CIs), np.concatenate(Js)
        np.savez(cache, Z=Z, CI=CI, J=J)
    Z = Z.astype(np.float64)
    labs = {}
    for ci in np.unique(CI):
        r = sub[int(ci)]
        sel = sh == r["sha12"]
        labs[int(ci)] = {int(k): float(g) for k, l, g in zip(kk[sel], ld[sel], gp[sel])
                         if l == 1 and np.isfinite(g) and FP.GAP_LO <= g <= FP.GAP_HI}
    res = {"base": a.base, "every": a.every, "n_subset_clips": len(sub), "shifts": {}}
    best = None
    for s in SHIFTS:
        rows = [(i, labs[int(c)][2 * int(j) + s]) for i, (c, j) in enumerate(zip(CI, J)) if 2 * int(j) + s in labs[int(c)]]
        idx = np.array([r[0] for r in rows]); Y = np.array([r[1] for r in rows])
        X, G = Z[idx], CI[idx]
        fold = np.searchsorted(np.unique(G), G) % 5
        cv = {}
        for lam in LAMS:
            pr = np.zeros_like(Y)
            for f in range(5):
                tr, te = fold != f, fold == f
                w, b = FP.ridge_fit(X[tr], Y[tr], lam)
                pr[te] = X[te] @ w + b
            cv[lam] = FP.r2(Y, pr)
        bl = max(LAMS, key=lambda l_: (round(cv[l_], 12), l_))
        res["shifts"][str(s)] = {"n_frames": int(len(Y)), "n_clips": int(len(np.unique(G))),
                                 "cv_r2": {str(k): round(v, 4) for k, v in cv.items()}, "best_lambda": bl}
        print(f"shift {s}: n {len(Y)} clips {len(np.unique(G))} best lam {bl} cv {cv[bl]:.4f}", flush=True)
        if best is None or cv[bl] > best[0]:
            best = (cv[bl], s, bl, X, Y)
    cvb, s, bl, X, Y = best
    w, b = FP.ridge_fit(X, Y, bl)
    E = np.load(f"{A1.EXT}/WUA_RH_s{a.base}.npz")
    Lb = np.load(A1.LAB)
    ye = Lb["Y"][:, list(Lb["names"]).index("lead_gap")]
    ok = np.isfinite(ye) & (ye >= 0) & (ye <= 60)
    Xe = E["L2"].astype(np.float64)[ok]
    we, be = FP.ridge_fit(Xe, ye[ok], bl)
    P0 = torch.load(FP.__dict__.get("PROBE0", f"F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s{a.base}.pt"), weights_only=False)
    w0 = P0["w"].double().numpy()
    cos = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))  # noqa: E731
    res["best"] = {"shift": s, "lambda": bl, "train_cv_r2": cvb, "n_frames": int(len(Y)),
                   "transfer_r2_eval141_base": FP.r2(ye[ok], Xe @ w + b),
                   "frozen_add157_transfer_r2_eval141_base": FP.r2(ye[ok], Xe @ w0 + float(P0["b"])),
                   "eval_insample_r2_same_lambda": FP.r2(ye[ok], Xe @ we + be),
                   "cos_new_vs_evalridge": cos(w, we), "cos_frozen_vs_evalridge": cos(w0, we), "cos_new_vs_frozen": cos(w, w0)}
    res["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(res["best"]), flush=True)
    json.dump(res, open(os.path.join(a.out, f"PROBE_DESIGN_DIAG_s{a.base}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
