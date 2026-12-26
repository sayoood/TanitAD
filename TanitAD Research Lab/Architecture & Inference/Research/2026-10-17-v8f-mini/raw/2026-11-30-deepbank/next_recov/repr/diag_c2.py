#!/usr/bin/env python3
"""diag_c2.py -- POST-HOC diagnosis of the failed control C2 of H-ST-OFFSETREPR-1 on T6 (RESULT_REPR_PROBE_T6.json: C2 0.821 < 0.90).
MM 2026-12-04, written AFTER the T6 result was seen. It names nothing and moves no name: under the card T6 stays BLOCKED.
Question: is C2's shortfall the PCA-64 reduction (a single planted column is only partly inside the top-64 variance subspace), or the
control's form (the planted z is added to a live column, so recovering z needs the column's own content predicted from the others)?
Per network it reports: the PCA-64 explained-variance share; the share of the planted column's variance inside the PCA-64 subspace;
and C2 under four post-hoc variants, each with the card's HGB and folds:
  v1      planted (added) in the largest-sd column, PCA-64            (the card; reproduces 0.821 pooled)
  add_raw planted (added), no PCA (HGB on all 1024 columns)
  rep_pca the largest-sd column REPLACED by z, PCA-64
  rep_raw the largest-sd column REPLACED by z, no PCA
CPU only, minutes. Output: diag_c2.json beside this file."""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repr_probe as RP  # noqa: E402


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    out = {"note": "POST-HOC diagnosis of failed control C2 (T6). Names nothing; the card's name for T6 stays BLOCKED.", "per_network": {}}
    pooled = {k: ([], []) for k in ("v1", "add_raw", "rep_pca", "rep_raw")}
    for s in (0, 1):
        z = np.load(os.path.join(HERE, f"REPR_T6_s{s}.npz"), allow_pickle=True)
        X = z["feat"].astype(np.float64)
        ci = z["ci"]
        e = z["e_psi"]
        zz = (e - e.mean()) / e.std()
        col = int(np.argmax(X.std(0)))
        pca = PCA(n_components=64, svd_solver="full", random_state=0).fit(X)
        evr = float(pca.explained_variance_ratio_.sum())
        Xp = X.copy()
        Xp[:, col] += zz
        pp = PCA(n_components=64, svd_solver="full", random_state=0).fit(Xp)
        # share of the planted column's (centred) variance that the PCA-64 subspace keeps
        c = Xp[:, col] - Xp[:, col].mean()
        Xc = Xp - Xp.mean(0)
        proj = Xc @ pp.components_.T @ pp.components_
        keep_col = float(((proj[:, col]) ** 2).sum() / (c ** 2).sum())
        # the column's own content predicted from the other columns (linear, in-sample): how much of it a model could subtract
        others = np.delete(X, col, axis=1)
        A = np.c_[others - others.mean(0), np.ones(len(X))]
        coef, *_ = np.linalg.lstsq(A, X[:, col], rcond=None)
        col_from_others_r2 = r2(X[:, col], A @ coef)
        rec = {"column": col, "column_sd": float(X[:, col].std()), "n_windows": int(len(X)), "pca64_explained_share": round(evr, 4),
               "planted_column_variance_kept_by_pca64": round(keep_col, 4), "column_from_other_columns_r2_insample_linear": round(col_from_others_r2, 4),
               "total_feature_variance": float(X.var(0).sum()), "planted_column_variance": float(Xp[:, col].var())}
        variants = {
            "v1": dict(Xv=X, plant=(col, zz), pca=True),
            "add_raw": dict(Xv=X, plant=(col, zz), pca=False),
            "rep_pca": dict(Xv=np.where(np.arange(X.shape[1]) == col, 0.0, X), plant=(col, zz), pca=True),
            "rep_raw": dict(Xv=np.where(np.arange(X.shape[1]) == col, 0.0, X), plant=(col, zz), pca=False),
        }
        for k, v in variants.items():
            p = RP.oof(RP.hgb, v["Xv"].copy(), zz, ci, plant=v["plant"], pca=v["pca"])
            rec[f"C2_{k}"] = round(r2(zz, p), 4)
            pooled[k][0].append(zz)
            pooled[k][1].append(p)
            print(s, k, rec[f"C2_{k}"], flush=True)
        out["per_network"][str(s)] = rec
        print(s, json.dumps({k: v for k, v in rec.items() if not k.startswith("C2_")}), flush=True)
    out["pooled_C2"] = {k: round(r2(np.concatenate(a), np.concatenate(b)), 4) for k, (a, b) in pooled.items()}
    print("pooled", out["pooled_C2"], flush=True)
    json.dump(out, open(os.path.join(HERE, "diag_c2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
