"""V0-E: cross-fitted scalar-only progress residual (H2cn recipe, `l1_fit_score.h2n_fit` unchanged, zero-width z), episode-grouped 5 folds. Diagnostic only."""
import sys, json, time, types
sys.path.insert(0, 'C:/Users/Admin/pres_work/v0')
import v0_lib as L
L.seal_check()
import numpy as np
for nm in ("along_track_localise", "progress_headroom"):          # l1_fit_score imports them at module level for functions V0-E never calls
    m = types.ModuleType(nm); m.RT = object(); sys.modules[nm] = m
import l1_fit_score as F
import torch
torch.set_num_threads(2)

def feats(S):
    v0, a0, om = S["ego_t0"][:, 0], S["ego_t0"][:, 1], S["ego_t0"][:, 2]
    vl = np.full_like(v0, 40.0); valid = np.zeros_like(v0)        # fed ceiling absent from the dumps (A4): the module's own absent values
    return np.stack([np.ones_like(v0), v0, a0, om, v0 * om, v0 ** 2, a0 * v0, vl, vl - v0, valid], 1)

out = {}
for surf, dumps in (("S2", L.S2_DUMP), ("S6", L.S6_DUMP)):
    t0 = time.time()
    Ss = {s: L.load_surface(dumps[s], surf) for s in (0, 1)}
    kn = list(Ss[0]["knots"])
    Xs, Hs = {}, {}
    for s in (0, 1):
        S = Ss[s]
        Xs[s] = feats(S)
        Hs[s] = (L.arc(L.gt8(S)) - L.arc(L.prior8_provider(S)))[:, kn]
    if not (np.array_equal(Xs[0], Xs[1]) and np.array_equal(Hs[0], Hs[1]) and np.array_equal(Ss[0]["clip"], Ss[1]["clip"])):
        raise SystemExit("[v0-E] REFUSED: features / targets / windows differ between inference seeds 0 and 1")
    X, H, eid = Xs[0], Hs[0], Ss[0]["clip"]
    Zl = np.zeros((len(X), 0))
    f = F.folds_of(eid, 0)
    pred = np.zeros_like(H); info = []
    for j in range(F.NFOLD):
        tr, te = f != j, f == j
        pf, inf = F.h2n_fit(X[tr], Zl[tr], H[tr], eid[tr], 0)
        pred[te] = pf(X[te], Zl[te])
        info.append({"fold": j, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_test_episodes": int(len(set(eid[te]))), **inf})
        print(surf, "fold", j, inf, round(time.time() - t0), "s", flush=True)
    # disjointness: no episode is in both a fold's train and test
    for j in range(F.NFOLD):
        assert not (set(eid[f == j]) & set(eid[f != j]))
    np.savez(f"raw/crossfit_{surf}.npz", pred=pred, H=H, fold=f)
    base_l1 = float(np.abs(H).mean()); cf_l1 = float(np.abs(pred - H).mean())
    out[surf] = {"knots": kn, "n": int(len(X)), "folds": info, "l1_prior_dS0": base_l1, "l1_crossfit": cf_l1, "per_knot_l1_prior": np.abs(H).mean(0).tolist(), "per_knot_l1_crossfit": np.abs(pred - H).mean(0).tolist(),
                 "r2_per_knot": [float(1 - ((pred[:, k] - H[:, k]) ** 2).sum() / ((H[:, k] - H[:, k].mean()) ** 2).sum()) for k in range(H.shape[1])]}
    json.dump(out, open("raw/crossfit_info.json", "w"), indent=1)
print("DONE")
