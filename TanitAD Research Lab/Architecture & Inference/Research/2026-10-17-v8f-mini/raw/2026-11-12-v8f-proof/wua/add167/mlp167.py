"""mlp167.py -- card ADD167: card ADD166's temporal MLP (one hidden layer of 64, ReLU) with the temporal state reduced by a PER-FOLD PCA to 64
components, on [PCA64(state t-4..t), EGO] (97 inputs) against the same MLP on [EGO], on lead_gap in METRES inside ADD164's distance bins.
One arm x one seed per call; CPU, torch, 2 threads.

  python -I mlp167.py --arm EVAL-FAR --seed 0 [--smoke | --smoke-full]   -> C:/Users/Admin/wua_work/add167/<ARM>/MLP_s<k>.json

The PCA of each outer fold is fitted on all probe frames of that fold's TRAINING clips (the rows mlp166 scales on), after z-scoring each state
column on those rows; it reads no label. Everything else is mlp166's: train-only tuning (best epoch and weight decay by validation MSE on
wua_a1.inner_groups group 0 of the outer training fold), label-free input scaling, and the observed labels, 19 clip derangements (rng 100..118)
and the c1 derangement (rng 7) tuned as one batch. mlp166.py is imported unedited (fit_batch for the EGO MLP, pooled_dr2, stats, sha, seed_of,
constants). Beside, deciding nothing: ridge on the FULL [state t-4..t, EGO] (ADD166's linear temporal baseline) and ridge on the per-fold
[PCA64, EGO], each against ridge on [EGO], same rows and folds.
--smoke replaces every label by seeded Gaussian noise and cuts draws and epochs (reads no target); --smoke-full keeps full draws and epochs.
"""
import argparse, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add166")
import wua_a1 as A1          # noqa: E402  (unedited)
import wua_a1_perm as AP     # noqa: E402  (unedited)
import mlp166 as M           # noqa: E402  (unedited)

W = "C:/Users/Admin/wua_work"
D = f"{W}/add167"
NPC = 64
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


def pca_fold(S, trf, npc=NPC):
    """Label-free: z-score S's columns on the training-fold rows, eigen-decompose their covariance, project ALL rows on the top npc axes."""
    mu = S[trf].mean(0, dtype=np.float64); sd = S[trf].std(0, dtype=np.float64) + 1e-6
    Z = (S[trf] - mu) / sd
    C = (Z.T @ Z) / max(1, len(Z) - 1)
    ev, V = np.linalg.eigh(C)
    o = np.argsort(ev)[::-1][:npc]
    P = (((S - mu) / sd) @ V[:, o]).astype(np.float32)
    return P, float(ev[o].sum() / ev.sum())


def fit_batch2(Xof, Y, fo, ci, tag, emax=M.EMAX):
    """mlp166.fit_batch with the input built per outer fold: Xof(f) -> X [N, d] float32. Same tuning, same seeding rule."""
    K, N = Y.shape
    P = np.full((K, N), np.nan)
    info = []
    for f in range(5):
        X = Xof(f)
        trf = fo != f
        mu = X[trf].mean(0); sd = X[trf].std(0) + 1e-6
        Xn = torch.from_numpy(((X - mu) / sd).astype(np.float32))
        g = A1.inner_groups(ci[trf]); grp = np.full(N, -1); grp[trf] = [g[c] for c in ci[trf]]
        fin = np.isfinite(Y)
        tr_i = [np.where(fin[k] & trf & (grp != 0))[0] for k in range(K)]
        va_i = [np.where(fin[k] & trf & (grp == 0))[0] for k in range(K)]
        te_i = [np.where(fin[k] & (fo == f))[0] for k in range(K)]

        def pad(ix):
            n = max(1, max(len(i) for i in ix))
            I = np.zeros((K, n), np.int64); Mk = np.zeros((K, n), np.float32)
            for k, i in enumerate(ix):
                I[k, :len(i)] = i; Mk[k, :len(i)] = 1.0
            return torch.from_numpy(I), torch.from_numpy(Mk)
        Itr, Mtr = pad(tr_i); Iva, Mva = pad(va_i); Ite, Mte = pad(te_i)
        ym = np.array([Y[k, tr_i[k]].mean() if len(tr_i[k]) else 0.0 for k in range(K)])
        ys = np.array([Y[k, tr_i[k]].std() + 1e-8 if len(tr_i[k]) else 1.0 for k in range(K)])
        Yz = np.nan_to_num((Y - ym[:, None]) / ys[:, None]).astype(np.float32)
        Ytr = torch.gather(torch.from_numpy(Yz), 1, Itr); Yva = torch.gather(torch.from_numpy(Yz), 1, Iva)
        Xtr, Xva, Xte = Xn[Itr], Xn[Iva], Xn[Ite]
        ntr = Mtr.sum(1).clamp(min=1); nva = Mva.sum(1)
        best_val = np.full(K, np.inf); best_pred = np.zeros((K, Ite.shape[1]), np.float32); best_lam = np.zeros(K); best_ep = np.zeros(K, int)
        d = X.shape[1]
        for lam in M.LAMS:
            gen = torch.Generator().manual_seed(M.seed_of(tag, f, lam))
            W1 = ((torch.rand(K, d, M.HID, generator=gen) * 2 - 1) * d ** -0.5).requires_grad_()
            b1 = ((torch.rand(K, 1, M.HID, generator=gen) * 2 - 1) * d ** -0.5).requires_grad_()
            W2 = ((torch.rand(K, M.HID, 1, generator=gen) * 2 - 1) * M.HID ** -0.5).requires_grad_()
            b2 = ((torch.rand(K, 1, 1, generator=gen) * 2 - 1) * M.HID ** -0.5).requires_grad_()
            opt = torch.optim.AdamW([W1, b1, W2, b2], lr=M.LR, weight_decay=lam)
            fwd = lambda Z: (torch.relu(torch.bmm(Z, W1) + b1) @ W2 + b2).squeeze(-1)
            bv = np.full(K, np.inf); bp = np.zeros((K, Ite.shape[1]), np.float32); be = np.zeros(K, int); since = np.zeros(K, int)
            for ep in range(emax):
                loss = ((((fwd(Xtr) - Ytr) ** 2) * Mtr).sum(1) / ntr).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    vl = ((((fwd(Xva) - Yva) ** 2) * Mva).sum(1) / nva.clamp(min=1)).numpy()
                    vl = np.where(nva.numpy() > 0, vl, -ep)
                    imp = vl < bv
                    if imp.any():
                        pt = fwd(Xte).numpy()
                        bp[imp] = pt[imp]; bv[imp] = vl[imp]; be[imp] = ep
                    since = np.where(imp, 0, since + 1)
                if (since >= M.PAT).all():
                    break
            take = bv < best_val
            best_val[take] = bv[take]; best_pred[take] = bp[take]; best_lam[take] = lam; best_ep[take] = be[take]
        for k in range(K):
            P[k, te_i[k]] = best_pred[k, :len(te_i[k])] * ys[k] + ym[k]
        info.append({"fold": f, "lam": best_lam.tolist(), "epoch": best_ep.tolist(), "n_val_zero": int((nva.numpy() == 0).sum()),
                     "n_train_med": int(np.median([len(i) for i in tr_i]))})
    return P, info


def ridge_pca(Xof, y, ci, fo, m0):
    """Ridge on the per-fold [PCA64, EGO]: per outer fold, wua_a1.oof_ridge on that fold's X with only that fold scored."""
    pred = np.full(int(m0.sum()), np.nan)
    for f in range(5):
        X = Xof(f).astype(np.float64)
        p = A1.oof_ridge(X[m0], y[m0], ci[m0], fo[m0], only=f)
        sel = fo[m0] == f
        pred[sel] = p[sel]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(M.ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-full", action="store_true")
    a = ap.parse_args()
    full_timing = a.smoke_full
    a.smoke = a.smoke or a.smoke_full
    t0 = time.time()
    corp, role = M.ARMS[a.arm]
    ext = M.CORP[corp]
    lab = f"{W}/add167/labels164/{a.arm}/WUA_LABELS.npz"   # rebuilt by rebuild164.py; sha256 equals the banked ADD164 file
    E = np.load(f"{ext}/WUA_RH_s{a.seed}.npz"); L = np.load(lab, allow_pickle=True)
    assert (E["clips"] == L["clips"]).all() and (E["clip_idx"] == L["clip_idx"]).all() and (E["t"] == L["t"]).all(), "states and labels misaligned"
    names = [str(n) for n in L["names"]]
    gap = L["Y"][:, names.index("lead_gap")].astype(np.float64)
    ci_all, t_all = E["clip_idx"], E["t"].astype(int)
    clips = [str(c) for c in E["clips"]]; fclip = A1.fold_of(clips)
    v, acc, yr = E["v"], E["a"], E["yaw_rate"]
    H = A1.H
    keep = t_all >= H
    egoh = np.full((len(ci_all), 3 * (H + 1)), np.nan)
    for i in np.where(keep)[0]:
        egoh[i] = np.concatenate([v[i - H:i + 1], acc[i - H:i + 1], yr[i - H:i + 1]])
    keep &= np.isfinite(egoh).all(1)
    rows = np.where(keep)[0]
    assert (ci_all[rows - 4] == ci_all[rows]).all()
    ci, fo, EG = ci_all[rows], fclip[ci_all[rows]], egoh[rows].astype(np.float32)
    y0 = gap[rows]
    if a.smoke:
        y0 = np.where(np.isfinite(y0), np.random.default_rng(999).normal(size=len(y0)), np.nan)
    Wb = A1.boot_w(len(clips))
    out = {"card": "ADD167", "arm": a.arm, "role": role, "seed": a.seed, "smoke": a.smoke, "target": "lead_gap (m) inside the ADD164 bin",
           "labels": lab, "labels_sha256": M.sha(lab), "states_sha256": json.load(open(f"{ext}/WUA_RH_s{a.seed}.json"))["npz_sha256"],
           "n_probe_rows_in_bin": int(np.isfinite(y0).sum()),
           "hyper": {"hidden": M.HID, "lams": M.LAMS, "lr": M.LR, "emax": M.EMAX, "patience": M.PAT, "pca": NPC},
           "cells": {}, "controls": {}, "fit_info": {}, "pca_var_frac": {}}
    lookup = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(ci, t_all[rows]))}

    def moved(seed):
        p = AP.derange(len(clips), seed)
        src = np.array([lookup.get((int(p[c]), int(t)), -1) for c, t in zip(ci, t_all[rows])])
        y = np.full(y0.shape, np.nan); ok = src >= 0; y[ok] = y0[src[ok]]
        return y
    nd = 2 if (a.smoke and not full_timing) else M.R_DRAWS
    emax = 20 if (a.smoke and not full_timing) else M.EMAX
    if role == "test":
        dkeys = ["-1"] + [str(d) for d in range(nd)] + ["c1"]
        Y = np.stack([y0] + [moved(M.PERM_SEED0 + d) for d in range(nd)] + [moved(M.C1_SEED)])
    else:
        dkeys = ["-1"]; Y = y0[None]
    tag = f"{a.arm}|s{a.seed}"
    Pe, out["fit_info"]["EGO"] = M.fit_batch(EG, Y, fo, ci, tag + "|EGO", emax)   # ADD166's EGO MLP: same rows, same seeds
    m0 = np.isfinite(y0)
    EG64 = egoh[rows]
    lin_e = A1.oof_ridge(EG64[m0], y0[m0], ci[m0], fo[m0])
    out["controls"]["kR_lin_ego_r2"] = float(1 - ((y0[m0] - lin_e) ** 2).sum() / ((y0[m0] - y0[m0].mean()) ** 2).sum())
    Pse = None
    if role == "test":
        ysp = np.where(m0, v[rows], np.nan)[None]                    # kV2 target: ego speed at t (inside EGO), on the observed bin's rows
        if a.smoke:
            ysp = np.where(m0, np.random.default_rng(998).normal(size=len(y0)), np.nan)[None]
        Pse, _ = M.fit_batch(EG, ysp, fo, ci, tag + "|SPEED|EGO", emax)
        out["controls"]["kV2_speed"] = {}
    for r, key in M.REPS.items():
        full = E[key].astype(np.float32)
        S = np.concatenate([full[rows - s] for s in range(5)], 1)
        del full
        PC = {}
        out["pca_var_frac"][r] = []
        for f in range(5):
            PC[f], vf = pca_fold(S, fo != f)
            out["pca_var_frac"][r].append(vf)
        Xof = lambda f: np.concatenate([PC[f], EG], 1)
        Pf, out["fit_info"][r] = fit_batch2(Xof, Y, fo, ci, tag + "|PCA|" + r, emax)
        cell = {"mlp": M.stats(y0, Pf[0], Pe[0], ci, Wb), "input_dim": int(NPC + EG.shape[1]), "state_dim": int(S.shape[1])}
        lin_f = A1.oof_ridge(np.concatenate([S[m0].astype(np.float64), EG64[m0]], 1), y0[m0], ci[m0], fo[m0])
        cell["lin_temporal"] = M.stats(y0[m0], lin_f, lin_e, ci[m0], Wb)
        cell["lin_pca"] = M.stats(y0[m0], ridge_pca(Xof, y0, ci, fo, m0), lin_e, ci[m0], Wb)
        if role == "test":
            dr = {k: M.pooled_dr2(Y[i], Pf[i], Pe[i]) for i, k in enumerate(dkeys)}
            cell["perm_draws"] = {k: dr[k] for k in dkeys if k not in ("-1", "c1")}
            cell["perm_max"] = max(cell["perm_draws"].values())
            cell["exceeds_all"] = bool(dr["-1"] > cell["perm_max"])
            cell["kP_align"] = abs(dr["-1"] - cell["mlp"]["delta"])
            cell["c1"] = M.stats(Y[-1], Pf[-1], Pe[-1], ci, Wb)
            Psf, _ = fit_batch2(Xof, ysp, fo, ci, tag + "|SPEED|PCA|" + r, emax)
            out["controls"]["kV2_speed"][r] = M.stats(ysp[0], Psf[0], Pse[0], ci, Wb)
        out["cells"][r] = cell
        print(f"[{tag}] {r} mlp {cell['mlp']['delta']:+.4f} {np.round(cell['mlp']['ci'], 4).tolist()} lin_t {cell['lin_temporal']['delta']:+.4f} "
              f"lin_pca {cell['lin_pca']['delta']:+.4f} var {np.mean(out['pca_var_frac'][r]):.3f} "
              + (f"pmax {cell['perm_max']:+.4f} c1 {cell['c1']['delta']:+.4f} kV2 {out['controls']['kV2_speed'][r]['delta']:+.4f} " if role == "test" else "")
              + f"{time.time() - t0:.0f}s", flush=True)
        del S, PC
    out["seconds"] = round(time.time() - t0, 1)
    out["tool_sha256"] = M.sha(os.path.abspath(__file__))
    p = f"{D}{'/smoke' if a.smoke else ''}/{a.arm}/MLP_s{a.seed}.json"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print("WROTE", p, out["seconds"])


if __name__ == "__main__":
    main()
