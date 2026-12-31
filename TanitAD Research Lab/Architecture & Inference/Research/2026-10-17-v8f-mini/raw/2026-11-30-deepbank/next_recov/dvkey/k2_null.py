"""k2_null.py -- diagnosis of PREREG_DVKEY's control K2 (post-hoc, changes no registered name).
K2 takes ONE permutation of the episodes (rng 0) and asks |Pearson| < 0.10. This reads the distribution of that same statistic over 5,000 permutations (rng 1),
per arm: its mean (a leak or a pairing error would move it off 0), its spread, the share of single permutations that miss 0.10, and where the observed Pearson stands.
Permutation = the reader's own (np.resize of the donor episode's targets onto the receiver's rows)."""
import json
import numpy as np
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/dvkey"
out = {"what": __doc__, "n_perm": 5000, "arms": {}}
for a in ("BS_s0", "BS_s1", "BHD_s0", "BHD_s1", "BS4_s0", "BS4_s1"):
    k = np.load(f"{D}/out/{a}_key.npz")
    ci, y, h = k["k_ci"], -k["k_dv"], k["k_dv_hat"]
    eps = np.unique(ci); row = {e: np.flatnonzero(ci == e) for e in eps}
    ho = np.concatenate([h[row[e]] for e in eps]); yo = np.concatenate([y[row[e]] for e in eps])

    def one(rng):
        per = rng.permutation(eps)
        return float(np.corrcoef(ho, np.concatenate([np.resize(y[row[q]], row[e].size) for e, q in zip(eps, per)]))[0, 1])
    reg = one(np.random.default_rng(0))
    rng = np.random.default_rng(1); v = np.array([one(rng) for _ in range(5000)])
    obs = float(np.corrcoef(ho, yo)[0, 1])
    # share of the target's variance that is between episodes: the reason the spread is wide
    m = np.array([y[row[e]].mean() for e in eps]); w = np.array([row[e].size for e in eps])
    icc = float((w * (m - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    out["arms"][a] = {"registered_K2_value": reg, "null_mean": float(v.mean()), "null_sd": float(v.std()), "null_p2.5_p97.5": np.percentile(v, [2.5, 97.5]).tolist(),
                      "share_single_shuffles_missing_0.10": float((np.abs(v) >= 0.10).mean()), "two_sided_share_at_least_as_far_as_registered": float((np.abs(v) >= abs(reg)).mean()),
                      "observed_pearson": obs, "one_sided_p_observed": float((1 + (v >= obs).sum()) / 5001), "between_episode_share_of_target_variance": icc, "episodes": int(eps.size)}
json.dump(out, open(D + "/K2_NULL.json", "w", newline="\n"), indent=1)
for a, r in out["arms"].items():
    print(a, {k: (round(x, 4) if isinstance(x, float) else [round(q, 3) for q in x] if isinstance(x, list) else x) for k, x in r.items()})
