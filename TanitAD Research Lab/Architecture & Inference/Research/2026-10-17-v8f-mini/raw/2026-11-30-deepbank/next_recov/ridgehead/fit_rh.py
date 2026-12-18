"""fit_rh.py K -- PREREG_RIDGEHEAD, section Fit.  numpy only, CPU, no eval row anywhere.
usage: python -I fit_rh.py K [--rec-dir DIR] [--out-dir DIR] [--tag BS_s{K}]
Rows: the recorded first scored call of each aged window of the 141 TRAINING clips (`<rec-dir>/BS_s{K}_h.npz`: h_own [n,1024], ci, t0, dv, own_v; `_code.npz`: logged_v).
Target y = -dv  (= logged speed minus own speed at NOW; sign checked against the record, control C3).
Ridge on h standardised by the training rows' own mean and sd (sd floor 1e-6), intercept unpenalised (y centred):  w = (Z'Z + lam I)^-1 Z'(y - ybar),  b = ybar - 0 (Z is centred),
prediction in the standardised space  r(h) = ((h - mu) / sd) . w + b   (m/s).
lam from 10^-2 ... 10^4 (7 values), chosen by out-of-fold smooth-L1 skill over 5 folds by EPISODE (ci) inside the training rows, fold assignment rng 0
(unique episodes permuted by numpy default_rng(0), split into 5 near-equal parts).  skill = 1 - sum smoothL1(y - pred) / sum smoothL1(y)  (the zero predictor; the `st` of codecarry/hprobe.py, so it is comparable with the HPROBE skills), beta 1,
pooled over the out-of-fold rows; per-fold skills are written too.  The best lam is the largest pooled skill (first on a tie, i.e. the smaller lam).  Refit on ALL training rows at that lam.
Writes <out-dir>/readout_s{K}.npz (mu, sd, w, b, lam, fold_skills, oof_skill_by_lam, sha256 of the h file) and fit_s{K}.json (the C3 numbers)."""
import hashlib
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
LAMBDAS = tuple(10.0 ** e for e in range(-2, 5))
SD_FLOOR = 1e-6
N_FOLDS = 5
SELECTION = NR + "/trainclip/SELECTION.json"
EVAL_GRID_AGED = "F:/TanitAD-scratch/rollhist/lever3/read_inputs/grid_p30.json"
EVAL_GRID_FRESH = "F:/TanitAD-scratch/strat1/read/inputs/eval_grid_windows.json"
SIGN_TOL = 1e-5


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def smooth_l1(e, beta=1.0):
    a = np.abs(e)
    return np.where(a < beta, 0.5 * a * a / beta, a - 0.5 * beta)


def standardise(h, mu=None, sd=None):
    h = np.asarray(h, np.float64)
    if mu is None:
        mu = h.mean(0)
        sd = np.maximum(h.std(0), SD_FLOOR)
    return (h - mu) / sd, mu, sd


def ridge_paths(Z, yc, lams):
    """w for every lam from one eigendecomposition of Z'Z (Z centred, yc centred).  -> [len(lams), d]"""
    G = Z.T @ Z
    ev, V = np.linalg.eigh(G)
    ev = np.maximum(ev, 0.0)
    q = V.T @ (Z.T @ yc)
    return np.stack([V @ (q / (ev + lam)) for lam in lams])


def fold_ids(groups, n_folds=N_FOLDS, seed=0):
    """fold of every row, by episode: unique episodes permuted by default_rng(seed), split into n_folds near-equal parts"""
    u = np.unique(groups)
    perm = np.random.default_rng(seed).permutation(u)
    part = {}
    for f, chunk in enumerate(np.array_split(perm, n_folds)):
        for c in chunk:
            part[c] = f
    return np.array([part[g] for g in groups], dtype=np.int64)


def fit(h, y, groups, lams=LAMBDAS, n_folds=N_FOLDS, seed=0):
    """-> dict(mu, sd, w, b, lam, fold_skills [n_lam, n_folds], oof_skill_by_lam, n_rows, n_episodes).  Nothing outside (h, y, groups) is read."""
    h, y = np.asarray(h, np.float64), np.asarray(y, np.float64).reshape(-1)
    groups = np.asarray(groups)
    assert h.ndim == 2 and len(h) == len(y) == len(groups) and np.isfinite(h).all() and np.isfinite(y).all()
    fo = fold_ids(groups, n_folds, seed)
    num = np.zeros(len(lams))
    den = np.zeros(len(lams))
    fs = np.full((len(lams), n_folds), np.nan)
    for f in range(n_folds):
        tr, te = fo != f, fo == f
        if not te.any() or not tr.any():
            continue
        Z, mu, sd = standardise(h[tr])
        ym = y[tr].mean()
        W = ridge_paths(Z, y[tr] - ym, lams)
        Zt = (h[te] - mu) / sd
        base = smooth_l1(y[te]).sum()
        for i in range(len(lams)):
            lm = smooth_l1(y[te] - (Zt @ W[i] + ym)).sum()
            num[i] += lm
            den[i] += base
            fs[i, f] = 1.0 - lm / base if base > 0 else np.nan
    oof = 1.0 - num / np.where(den > 0, den, np.nan)
    best = int(np.nanargmax(oof))
    Z, mu, sd = standardise(h)
    ym = float(y.mean())
    w = ridge_paths(Z, y - ym, [lams[best]])[0]
    return {"mu": mu, "sd": sd, "w": w, "b": ym, "lam": float(lams[best]), "fold_skills": fs, "oof_skill_by_lam": oof, "lams": np.asarray(lams), "n_rows": int(len(y)), "n_episodes": int(len(np.unique(groups)))}


def predict(R, h):
    """the readout r(h) = ((h - mu) / sd) . w + b, float64 -> [n]"""
    return ((np.asarray(h, np.float64) - R["mu"]) / R["sd"]) @ R["w"] + R["b"]


def load_rows(rec_dir, tag):
    """the recorded training rows of one arm, in record order.  -> dict(h, y, ci, t0, own_v, logged_v, files)"""
    fh, fc = f"{rec_dir}/{tag}_h.npz", f"{rec_dir}/{tag}_code.npz"
    zh, zc = np.load(fh), np.load(fc)
    assert (zh["ci"] == zc["ci"]).all() and (zh["t0"] == zc["t0"]).all(), "h file and code file are not row-aligned"
    h = zh["h_own"].astype(np.float64)
    assert h.shape[0] == zh["dv"].shape[0], (h.shape, zh["dv"].shape)
    return {"h": h, "y": -zh["dv"].astype(np.float64), "ci": zh["ci"].astype(np.int64), "t0": zh["t0"].astype(np.int64), "own_v": zc["own_v"].astype(np.float64),
            "logged_v": zc["logged_v"].astype(np.float64), "files": {"h": fh, "code": fc}}


def clip_ids(grid_file):
    return set(json.load(open(grid_file, encoding="utf-8"))["order"])


def c3_numbers(rows, selection=SELECTION, eval_grids=(EVAL_GRID_AGED, EVAL_GRID_FRESH), train_grid=None):
    """C3 numbers of the fit: disjointness of the training and eval clip sets (clip ids = the grids' `order`), the sign check max |y - (logged_v - own_v)|."""
    sel = json.load(open(selection, encoding="utf-8"))
    train_ids = set(sel["clips"])
    if train_grid:
        train_ids |= clip_ids(train_grid)
    shared = {f"eval_grid_{i}": sorted(train_ids & clip_ids(g)) for i, g in enumerate(eval_grids)}
    sign = float(np.abs(rows["y"] - (rows["logged_v"] - rows["own_v"])).max())
    return {"n_train_clips_selection": len(train_ids), "shared_clip_ids_with_eval": {g: len(v) for g, v in shared.items()}, "disjoint": all(len(v) == 0 for v in shared.values()),
            "sign_max_abs_y_minus_logged_minus_own": sign, "sign_ok": bool(sign <= SIGN_TOL), "sign_tol": SIGN_TOL}


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    K = int(a[0])
    rec_dir = a[a.index("--rec-dir") + 1] if "--rec-dir" in a else HERE + "/out/rec"
    out_dir = a[a.index("--out-dir") + 1] if "--out-dir" in a else HERE + "/out"
    tag = a[a.index("--tag") + 1] if "--tag" in a else f"BS_s{K}"
    os.makedirs(out_dir, exist_ok=True)
    rows = load_rows(rec_dir, tag)
    ok = np.isfinite(rows["h"]).all(1) & np.isfinite(rows["y"])
    R = fit(rows["h"][ok], rows["y"][ok], rows["ci"][ok])
    pred = predict(R, rows["h"][ok])
    yy = rows["y"][ok]
    in_skill = 1.0 - smooth_l1(yy - pred).sum() / smooth_l1(yy).sum()
    c3 = c3_numbers(rows)
    sha_h = sha256_file(rows["files"]["h"])
    out = f"{out_dir}/readout_s{K}.npz"
    np.savez(out + ".tmp.npz", mu=R["mu"].astype(np.float64), sd=R["sd"].astype(np.float64), w=R["w"].astype(np.float64), b=np.float64(R["b"]), lam=np.float64(R["lam"]),
             fold_skills=R["fold_skills"], oof_skill_by_lam=R["oof_skill_by_lam"], lams=R["lams"], sha256_h=np.asarray(sha_h))
    os.replace(out + ".tmp.npz", out)
    js = {"prereg": "PREREG_RIDGEHEAD.md (Fit)", "seed_K": K, "lambda": R["lam"], "lambdas": list(map(float, R["lams"])), "oof_skill_by_lambda": list(map(float, R["oof_skill_by_lam"])),
          "fold_skills_at_chosen_lambda": [float(x) for x in R["fold_skills"][int(np.argmax(R["lams"] == R["lam"]))]], "oof_skill_chosen": float(np.nanmax(R["oof_skill_by_lam"])),
          "in_sample_skill": float(in_skill), "n_rows": R["n_rows"], "n_rows_dropped_nonfinite": int((~ok).sum()), "n_episodes": R["n_episodes"], "n_folds": N_FOLDS, "fold_rng": 0,
          "inputs": {"h_file": rows["files"]["h"], "code_file": rows["files"]["code"], "sha256_h_file": sha_h, "sha256_code_file": sha256_file(rows["files"]["code"]), "selection_json": SELECTION},
          "eval_files_read_by_the_fit": [], "C3": c3, "out": out, "readout_sha256": sha256_file(out),
          "note": "eval grids are read ONLY for the clip-id disjointness count of C3 (ids, no window, no h); the fit itself reads only the training record"}
    json.dump(js, open(f"{out_dir}/fit_s{K}.json", "w", encoding="utf-8"), indent=1)
    print(f"FIT s{K}: lam {R['lam']} oof skill {js['oof_skill_chosen']:.4f} in-sample {in_skill:.4f} rows {R['n_rows']} eps {R['n_episodes']} C3 disjoint {c3['disjoint']} sign_ok {c3['sign_ok']}", flush=True)
    return 0 if (c3["disjoint"] and c3["sign_ok"]) else 2


if __name__ == "__main__":
    sys.exit(main())
