"""mlp166.py -- card ADD166: plan A1's small temporal MLP (one hidden layer of 64, ReLU, on [state at t-4..t, EGO] against the same MLP on [EGO])
with train-only tuning, on lead_gap in METRES inside ADD164's distance bins. One arm x one seed per call; CPU, torch, 2 threads.

  python -I mlp166.py --arm EVAL-FAR --seed 0 [--smoke]   -> C:/Users/Admin/wua_work/add166/<ARM>/MLP_s<k>.json

Differences from wua_a1.py --mlp (ADD155 AM4 found that build INSTRUMENT-LIMITED: early stopping on a random FRAME split leaks within clips,
and no control): early stopping and the weight-decay choice use a held-out group of TRAINING CLIPS (wua_a1.inner_groups group 0 of the outer
training fold), never the test fold; input scaling is label-free (all probe frames of the outer training fold). Every model in a batch (the
observed labels, 19 clip derangements, the c1 derangement) is tuned the same way, so the permutation reference is tuned as the observed read is.
Linear baseline on the same folds: wua_a1.oof_ridge (unedited import) on the same [state t-4..t, EGO] against ridge on [EGO].
--smoke replaces every label by Gaussian noise (seeded) and cuts draws and epochs: a mechanics and timing check that reads no target.
--smoke-full is the same noise labels at the full draws and epochs (timing only).
"""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np
import torch
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1          # noqa: E402  (unedited: fold_of, inner_groups, oof_ridge, r2_stats, boot_w, H)
import wua_a1_perm as AP     # noqa: E402  (unedited: derange)

W = "C:/Users/Admin/wua_work"
D = f"{W}/add166"
CORP = {"pool400": f"{W}/pool400/ext", "eval141": f"{W}/ext"}
ARMS = {"POOL-NEAR": ("pool400", "near"), "EVAL-NEAR": ("eval141", "near"),
        "POOL-MID": ("pool400", "test"), "EVAL-MID": ("eval141", "test"), "EVAL-FAR": ("eval141", "test")}
REPS = {"L1": "L1", "L2": "L2", "L3": "L3", "TOK-MEAN": "tokmean"}
HID, LAMS, LR, EMAX, PAT = 64, (0.01, 0.3), 3e-3, 300, 30
R_DRAWS, PERM_SEED0, C1_SEED = 19, 100, 7
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def fit_batch(X, Y, fo, ci, tag, emax=EMAX):
    """X [N, d] float32 (all probe rows), Y [K, N] (NaN = no label). Returns OOF predictions P [K, N] (NaN where no label) and per-fold choices."""
    K, N = Y.shape
    P = np.full((K, N), np.nan)
    info = []
    for f in range(5):
        trf = fo != f
        mu = X[trf].mean(0); sd = X[trf].std(0) + 1e-6           # label-free scaling on the outer training fold
        Xn = torch.from_numpy(((X - mu) / sd).astype(np.float32))
        g = A1.inner_groups(ci[trf]); grp = np.full(N, -1); grp[trf] = [g[c] for c in ci[trf]]
        fin = np.isfinite(Y)
        tr_i = [np.where(fin[k] & trf & (grp != 0))[0] for k in range(K)]
        va_i = [np.where(fin[k] & trf & (grp == 0))[0] for k in range(K)]
        te_i = [np.where(fin[k] & (fo == f))[0] for k in range(K)]

        def pad(ix):
            n = max(1, max(len(i) for i in ix))
            I = np.zeros((K, n), np.int64); M = np.zeros((K, n), np.float32)
            for k, i in enumerate(ix):
                I[k, :len(i)] = i; M[k, :len(i)] = 1.0
            return torch.from_numpy(I), torch.from_numpy(M)
        Itr, Mtr = pad(tr_i); Iva, Mva = pad(va_i); Ite, Mte = pad(te_i)
        ym = np.array([Y[k, tr_i[k]].mean() if len(tr_i[k]) else 0.0 for k in range(K)])
        ys = np.array([Y[k, tr_i[k]].std() + 1e-8 if len(tr_i[k]) else 1.0 for k in range(K)])
        Yz = np.nan_to_num((Y - ym[:, None]) / ys[:, None]).astype(np.float32)
        Ytr = torch.gather(torch.from_numpy(Yz), 1, Itr); Yva = torch.gather(torch.from_numpy(Yz), 1, Iva)
        Xtr, Xva, Xte = Xn[Itr], Xn[Iva], Xn[Ite]                  # [K, n, d]
        ntr = Mtr.sum(1).clamp(min=1); nva = Mva.sum(1)
        best_val = np.full(K, np.inf); best_pred = np.zeros((K, Ite.shape[1]), np.float32); best_lam = np.zeros(K); best_ep = np.zeros(K, int)
        d = X.shape[1]
        for lam in LAMS:
            gen = torch.Generator().manual_seed(seed_of(tag, f, lam))
            W1 = ((torch.rand(K, d, HID, generator=gen) * 2 - 1) * d ** -0.5).requires_grad_()
            b1 = ((torch.rand(K, 1, HID, generator=gen) * 2 - 1) * d ** -0.5).requires_grad_()
            W2 = ((torch.rand(K, HID, 1, generator=gen) * 2 - 1) * HID ** -0.5).requires_grad_()
            b2 = ((torch.rand(K, 1, 1, generator=gen) * 2 - 1) * HID ** -0.5).requires_grad_()
            opt = torch.optim.AdamW([W1, b1, W2, b2], lr=LR, weight_decay=lam)
            fwd = lambda Z: (torch.relu(torch.bmm(Z, W1) + b1) @ W2 + b2).squeeze(-1)
            bv = np.full(K, np.inf); bp = np.zeros((K, Ite.shape[1]), np.float32); be = np.zeros(K, int); since = np.zeros(K, int)
            for ep in range(emax):
                loss = ((((fwd(Xtr) - Ytr) ** 2) * Mtr).sum(1) / ntr).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    vl = ((((fwd(Xva) - Yva) ** 2) * Mva).sum(1) / nva.clamp(min=1)).numpy()
                    vl = np.where(nva.numpy() > 0, vl, -ep)            # no validation rows: keep the last epoch (flagged in info)
                    imp = vl < bv
                    if imp.any():
                        pt = fwd(Xte).numpy()
                        bp[imp] = pt[imp]; bv[imp] = vl[imp]; be[imp] = ep
                    since = np.where(imp, 0, since + 1)
                if (since >= PAT).all():
                    break
            take = bv < best_val
            best_val[take] = bv[take]; best_pred[take] = bp[take]; best_lam[take] = lam; best_ep[take] = be[take]
        for k in range(K):
            P[k, te_i[k]] = best_pred[k, :len(te_i[k])] * ys[k] + ym[k]
        info.append({"fold": f, "lam": best_lam.tolist(), "epoch": best_ep.tolist(), "n_val_zero": int((nva.numpy() == 0).sum()),
                     "n_train_med": int(np.median([len(i) for i in tr_i]))})
    return P, info


def pooled_dr2(y, pf, pe):
    ok = np.isfinite(y) & np.isfinite(pf) & np.isfinite(pe)
    yy = y[ok]; sst = ((yy - yy.mean()) ** 2).sum()
    return float((1 - ((yy - pf[ok]) ** 2).sum() / sst) - (1 - ((yy - pe[ok]) ** 2).sum() / sst))


def stats(y, pf, pe, ci, Wb):
    ok = np.isfinite(y) & np.isfinite(pf) & np.isfinite(pe)
    st = A1.r2_stats(y[ok], pf[ok], pe[ok], ci[ok], Wb)
    st.update({"n": int(ok.sum()), "n_clips": int(len(np.unique(ci[ok])))})
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-full", action="store_true", help="noise labels at the full draws and epochs: timing only")
    a = ap.parse_args()
    full_timing = a.smoke_full
    a.smoke = a.smoke or a.smoke_full
    t0 = time.time()
    corp, role = ARMS[a.arm]
    ext = CORP[corp]
    lab = f"{W}/add164/{a.arm}/labels/WUA_LABELS.npz"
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
    out = {"card": "ADD166", "arm": a.arm, "role": role, "seed": a.seed, "smoke": a.smoke, "target": "lead_gap (m) inside the ADD164 bin",
           "labels": lab, "labels_sha256": sha(lab), "states_sha256": json.load(open(f"{ext}/WUA_RH_s{a.seed}.json"))["npz_sha256"],
           "n_probe_rows_in_bin": int(np.isfinite(y0).sum()), "hyper": {"hidden": HID, "lams": LAMS, "lr": LR, "emax": EMAX, "patience": PAT},
           "cells": {}, "controls": {}, "fit_info": {}}
    # draws: -1 observed, 0..18 permutation (clip derangements, rng 100..118, as wua_a1_perm), "c1" (rng 7, as wua_a1's c1)
    lookup = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(ci, t_all[rows]))}

    def moved(seed):
        p = AP.derange(len(clips), seed)
        src = np.array([lookup.get((int(p[c]), int(t)), -1) for c, t in zip(ci, t_all[rows])])
        y = np.full(y0.shape, np.nan); ok = src >= 0; y[ok] = y0[src[ok]]
        return y
    nd = 2 if (a.smoke and not full_timing) else R_DRAWS
    emax = 20 if (a.smoke and not full_timing) else EMAX
    if role == "test":
        dkeys = ["-1"] + [str(d) for d in range(nd)] + ["c1"]
        Y = np.stack([y0] + [moved(PERM_SEED0 + d) for d in range(nd)] + [moved(C1_SEED)])
    else:
        dkeys = ["-1"]; Y = y0[None]
    tag = f"{a.arm}|s{a.seed}"
    Pe, out["fit_info"]["EGO"] = fit_batch(EG, Y, fo, ci, tag + "|EGO", emax)
    m0 = np.isfinite(y0)
    EG64 = egoh[rows]                                              # float64, exactly as wua_a1 builds EGO (kR reproduces ADD164's ego r2)
    lin_e = A1.oof_ridge(EG64[m0], y0[m0], ci[m0], fo[m0])
    out["controls"]["kR_lin_ego_r2"] = float(1 - ((y0[m0] - lin_e) ** 2).sum() / ((y0[m0] - y0[m0].mean()) ** 2).sum())
    for r, key in REPS.items():
        full = E[key].astype(np.float32)
        Xr = np.concatenate([np.concatenate([full[rows - s] for s in range(5)], 1), EG], 1)
        Pf, out["fit_info"][r] = fit_batch(Xr, Y, fo, ci, tag + "|" + r, emax)
        cell = {"mlp": stats(y0, Pf[0], Pe[0], ci, Wb), "input_dim": int(Xr.shape[1])}
        lin_f = A1.oof_ridge(np.concatenate([Xr[m0, :-EG.shape[1]].astype(np.float64), EG64[m0]], 1), y0[m0], ci[m0], fo[m0])
        cell["lin_temporal"] = stats(y0[m0], lin_f, lin_e, ci[m0], Wb)
        if role == "test":
            dr = {k: pooled_dr2(Y[i], Pf[i], Pe[i]) for i, k in enumerate(dkeys)}
            cell["perm_draws"] = {k: dr[k] for k in dkeys if k not in ("-1", "c1")}
            cell["perm_max"] = max(cell["perm_draws"].values())
            cell["exceeds_all"] = bool(dr["-1"] > cell["perm_max"])
            cell["kP_align"] = abs(dr["-1"] - cell["mlp"]["delta"])
            cell["c1"] = stats(Y[-1], Pf[-1], Pe[-1], ci, Wb)
        out["cells"][r] = cell
        print(f"[{tag}] {r} mlp {cell['mlp']['delta']:+.4f} {np.round(cell['mlp']['ci'], 4).tolist()} lin_t {cell['lin_temporal']['delta']:+.4f} "
              f"{'pmax %+.4f c1 %+.4f' % (cell['perm_max'], cell['c1']['delta']) if role == 'test' else ''} {time.time() - t0:.0f}s", flush=True)
        del Xr, full
    if role == "test":
        # kV2: ego speed at t (inside EGO), same rows as the observed bin; the full MLP must not fall below the EGO MLP by more than 0.02
        ysp = np.where(m0, v[rows], np.nan)[None]
        if a.smoke:
            ysp = np.where(m0, np.random.default_rng(998).normal(size=len(y0)), np.nan)[None]
        Pse, _ = fit_batch(EG, ysp, fo, ci, tag + "|SPEED|EGO", emax)
        out["controls"]["kV2_speed"] = {}
        for r, key in REPS.items():
            full = E[key].astype(np.float32)
            Xr = np.concatenate([np.concatenate([full[rows - s] for s in range(5)], 1), EG], 1)
            Psf, _ = fit_batch(Xr, ysp, fo, ci, tag + "|SPEED|" + r, emax)
            out["controls"]["kV2_speed"][r] = stats(ysp[0], Psf[0], Pse[0], ci, Wb)
            del Xr, full
    out["seconds"] = round(time.time() - t0, 1)
    out["tool_sha256"] = sha(os.path.abspath(__file__))
    p = f"{D}{'/smoke' if a.smoke else ''}/{a.arm}/MLP_s{a.seed}.json"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    print("WROTE", p, out["seconds"])


if __name__ == "__main__":
    main()
