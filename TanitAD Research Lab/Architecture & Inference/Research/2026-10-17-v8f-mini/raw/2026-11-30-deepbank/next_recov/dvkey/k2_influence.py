"""k2_influence.py -- which episodes make the registered K2 shuffle (rng 0) read -0.12 / -0.23 / -0.15 on seed 0?  Post-hoc diagnosis, changes no name.
Per seed-0 arm: each receiver episode's share of the shuffled covariance, the value with the top 1, 2, 3 receiver episodes left out, and the rank (Spearman) form."""
import json
import numpy as np
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/dvkey"
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
out = {"what": __doc__, "arms": {}}
for a in ("BS_s0", "BHD_s0", "BS4_s0"):
    k = np.load(f"{D}/out/{a}_key.npz"); ci, y, h = k["k_ci"], -k["k_dv"], k["k_dv_hat"]
    eps = np.unique(ci); row = {e: np.flatnonzero(ci == e) for e in eps}; per = np.random.default_rng(0).permutation(eps)
    ps = np.concatenate([np.resize(y[row[q]], row[e].size) for e, q in zip(eps, per)]); ho = np.concatenate([h[row[e]] for e in eps]); ep = np.concatenate([np.full(row[e].size, e) for e in eps])
    c = (ho - ho.mean()) * (ps - ps.mean()); tot = c.sum(); sh = sorted(((float(c[ep == e].sum() / tot), int(e), int(q)) for e, q in zip(eps, per)), reverse=True)
    r = {"pearson": float(np.corrcoef(ho, ps)[0, 1]), "spearman": float(np.corrcoef(rk(ho), rk(ps))[0, 1]), "fixed_points": int((per == eps).sum()),
         "dv_hat_abs_p50_p99_max": [float(np.percentile(np.abs(h), q)) for q in (50, 99, 100)], "top_receivers_share_ep_donor": sh[:4]}
    for n in (1, 2, 3):
        m = ~np.isin(ep, [e for _s, e, _q in sh[:n]]); r[f"pearson_without_top{n}"] = float(np.corrcoef(ho[m], ps[m])[0, 1])
    out["arms"][a] = r; print(a, json.dumps(r))
json.dump(out, open(D + "/K2_INFLUENCE.json", "w", newline="\n"), indent=1)
