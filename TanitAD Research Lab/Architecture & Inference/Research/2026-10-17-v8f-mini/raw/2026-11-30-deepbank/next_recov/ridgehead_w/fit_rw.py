"""fit_rw.py K -- PREREG_RIDGEHEAD_W, section Fit.  numpy only, CPU, no eval row anywhere.
usage: python -I -X utf8 fit_rw.py K [--aged-dir DIR] [--fresh-file FILE] [--out-dir DIR] [--fit-rows FILE] [--tag BS_s{K}]
Rows (all from the 141 TRAINING clips, both from BS_sK's own along_head driving):
  aged : ridgehead/out/rec/BS_s{K}_h.npz (h_own, ci, t0, dv, own_v) + _code.npz (logged_v), the 1,271 rows H-ST-RH-1 used, UNCHANGED (imported, never copied);
  fresh: out/t1/I10RGW_RR50E1TR_s{K}/rw_first_call.npz (h, ci, t0, dv, own_v, dv_hat; recorded by rw_roll.py fresh_train --identity), the first scored call of every fresh window; logged_v = own_v - dv as recorded.
Target y = logged_v - own_v as recorded (= -dv); NOT assumed zero on fresh rows.  The fit itself is fit_rh.fit (imported: standardise by the training rows' own mean / sd, sd floor 1e-6, intercept,
lambda 10^-2 .. 10^4 by out-of-fold smooth-L1 skill, 5 folds BY EPISODE (group = ci, so the aged and the fresh rows of one clip are ALWAYS in the same fold), rng 0, refit on all rows).
Writes FIT_ROWS.json (the keys that ran, per seed and form; BEFORE the fit), <out-dir>/readout_s{K}.npz and fit_s{K}.json (lambda, fold skills, row counts per form, b, sha256 of inputs, C3 numbers)."""
import hashlib
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
sys.path.insert(0, NR + "/ridgehead")
import fit_rh as FIT  # noqa: E402  (ridgehead/fit_rh.py: imported, not edited)

AGED_DIR = NR + "/ridgehead/out/rec"
FRESH_FILE = HERE + "/out/t1/I10RGW_RR50E1TR_s{k}/rw_first_call.npz"
N_AGED, N_FRESH = 1271, 2399
SIGN_TOL = FIT.SIGN_TOL
EVAL_NAMES = ("grid_p30", "eval_grid_windows", "read_inputs", "strat1")


def sha256_file(p):
    return FIT.sha256_file(p)


def load_fresh(path):
    """the recorded fresh first-call rows -> dict like fit_rh.load_rows (h float64, y = logged_v - own_v, ci, t0, own_v, logged_v)"""
    z = np.load(path)
    own, dv = z["own_v"].astype(np.float64), z["dv"].astype(np.float64)
    return {"h": z["h"].astype(np.float64), "y": -dv, "ci": z["ci"].astype(np.int64), "t0": z["t0"].astype(np.int64), "own_v": own, "logged_v": own - dv, "mode": str(z["mode"]), "n_bad": int(z["n_bad"]),
            "files": {"h": path}}


def stack_rows(aged, fresh):
    """both forms in one row set; form 0 = aged, 1 = fresh.  Groups for the folds = ci (one clip = one episode, in BOTH forms)"""
    return {"h": np.concatenate([aged["h"], fresh["h"]]), "y": np.concatenate([aged["y"], fresh["y"]]), "ci": np.concatenate([aged["ci"], fresh["ci"]]), "t0": np.concatenate([aged["t0"], fresh["t0"]]),
            "own_v": np.concatenate([aged["own_v"], fresh["own_v"]]), "logged_v": np.concatenate([aged["logged_v"], fresh["logged_v"]]),
            "form": np.concatenate([np.zeros(len(aged["y"]), np.int64), np.ones(len(fresh["y"]), np.int64)])}


def keys_of(rows):
    return {"n": int(len(rows["ci"])), "keys": [[int(c), int(t)] for c, t in zip(rows["ci"], rows["t0"])]}


def write_fit_rows(path, k, aged, fresh, files):
    """FIT_ROWS.json: the keys that ran (before any fit).  Read-modify-write per seed."""
    cur = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    cur[f"s{k}"] = {"aged": dict(keys_of(aged), file=files["aged"], sha256=sha256_file(files["aged"])), "fresh": dict(keys_of(fresh), file=files["fresh"], sha256=sha256_file(files["fresh"]))}
    json.dump(cur, open(path, "w", encoding="utf-8"))
    return cur


def fold_of_rows(rows, n_folds=FIT.N_FOLDS, seed=0):
    return FIT.fold_ids(rows["ci"], n_folds, seed)


def skill_by_form(R, rows):
    out = {}
    for f, nm in ((0, "aged"), (1, "fresh")):
        m = rows["form"] == f
        pr = FIT.predict(R, rows["h"][m])
        yy = rows["y"][m]
        den = FIT.smooth_l1(yy).sum()
        out[nm] = {"n": int(m.sum()), "in_sample_skill": float(1.0 - FIT.smooth_l1(yy - pr).sum() / den) if den > 0 else None, "mean_y": float(yy.mean()), "mean_pred": float(pr.mean())}
    return out


def c3_numbers(rows, fresh, selection=FIT.SELECTION, eval_grids=(FIT.EVAL_GRID_AGED, FIT.EVAL_GRID_FRESH)):
    """C3: disjoint clip sets (train ids = SELECTION.json; the eval grids' ids), the sign check on BOTH forms, and the fresh recording mode (BS's own along_head = identity)"""
    base = FIT.c3_numbers({"y": rows["y"], "logged_v": rows["logged_v"], "own_v": rows["own_v"]}, selection, eval_grids)
    base["fresh_recording_mode"] = fresh["mode"]
    base["fresh_recording_n_bad"] = fresh["n_bad"]
    base["fresh_recording_used_BS_own_head"] = bool(fresh["mode"] == "identity" and fresh["n_bad"] == 0)
    return base


def fit_seed(K, aged_dir=AGED_DIR, fresh_file=None, out_dir=HERE + "/out", fit_rows=HERE + "/FIT_ROWS.json", tag=None, n_aged=N_AGED, n_fresh=N_FRESH, selection=FIT.SELECTION, eval_grids=None):
    tag = tag or f"BS_s{K}"
    fresh_file = fresh_file or FRESH_FILE.format(k=K)
    os.makedirs(out_dir, exist_ok=True)
    aged = FIT.load_rows(aged_dir, tag)
    fresh = load_fresh(fresh_file)
    files = {"aged": aged["files"]["h"], "fresh": fresh_file}
    write_fit_rows(fit_rows, K, aged, fresh, files)                                   # the keys that ran, before any fit
    rows = stack_rows(aged, fresh)
    ok = np.isfinite(rows["h"]).all(1) & np.isfinite(rows["y"])
    rk = {kk: v[ok] for kk, v in rows.items()}
    R = FIT.fit(rk["h"], rk["y"], rk["ci"])
    # the fold of every clip is one number; both forms of a clip share it (checked from the fold ids, written)
    fo = fold_of_rows(rk)
    shared = all(len(set(fo[(rk["ci"] == c)])) == 1 for c in np.unique(rk["ci"]))
    c3 = c3_numbers(rk, fresh, selection, **({"eval_grids": eval_grids} if eval_grids else {}))
    c3["both_forms_of_a_clip_share_a_fold"] = bool(shared)
    by_form = skill_by_form(R, rk)
    sha = {"h_aged": sha256_file(files["aged"]), "code_aged": sha256_file(aged["files"]["code"]), "h_fresh": sha256_file(fresh_file)}
    out = f"{out_dir}/readout_s{K}.npz"
    np.savez(out + ".tmp.npz", mu=R["mu"], sd=R["sd"], w=R["w"], b=np.float64(R["b"]), lam=np.float64(R["lam"]), fold_skills=R["fold_skills"], oof_skill_by_lam=R["oof_skill_by_lam"], lams=R["lams"],
             n_rows_aged=np.int64(int((rk["form"] == 0).sum())), n_rows_fresh=np.int64(int((rk["form"] == 1).sum())), sha256_h_aged=np.asarray(sha["h_aged"]), sha256_h_fresh=np.asarray(sha["h_fresh"]))
    os.replace(out + ".tmp.npz", out)
    li = int(np.argmax(R["lams"] == R["lam"]))
    js = {"prereg": "PREREG_RIDGEHEAD_W.md (Fit)", "seed_K": K, "lambda": R["lam"], "lambdas": list(map(float, R["lams"])), "oof_skill_by_lambda": list(map(float, R["oof_skill_by_lam"])),
          "fold_skills_at_chosen_lambda": [float(x) for x in R["fold_skills"][li]], "oof_skill_chosen": float(np.nanmax(R["oof_skill_by_lam"])), "b": float(R["b"]),
          "n_rows": R["n_rows"], "n_rows_by_form": {"aged": by_form["aged"]["n"], "fresh": by_form["fresh"]["n"]}, "n_rows_expected": {"aged": n_aged, "fresh": n_fresh}, "n_rows_dropped_nonfinite": int((~ok).sum()),
          "n_episodes": R["n_episodes"], "n_folds": FIT.N_FOLDS, "fold_rng": 0, "in_sample_by_form": by_form,
          "inputs": {"h_file_aged": files["aged"], "h_file_fresh": fresh_file, "code_file_aged": aged["files"]["code"], "sha256": sha, "selection_json": selection, "fit_rows_json": fit_rows},
          "eval_files_read_by_the_fit": [], "C3": c3, "out": out, "readout_sha256": sha256_file(out),
          "note": "eval grids are read ONLY for the clip-id disjointness count of C3 (ids, no window, no h); the fit reads only the two training records"}
    json.dump(js, open(f"{out_dir}/fit_s{K}.json", "w", encoding="utf-8"), indent=1)
    print(f"FIT s{K}: lam {R['lam']} b {R['b']:.4f} oof skill {js['oof_skill_chosen']:.4f} rows {js['n_rows_by_form']} eps {R['n_episodes']} C3 disjoint {c3['disjoint']} sign_ok {c3['sign_ok']} shared_fold {shared}", flush=True)
    return js


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    K = int(a[0])
    g = lambda f, d=None: a[a.index(f) + 1] if f in a else d  # noqa: E731
    js = fit_seed(K, g("--aged-dir", AGED_DIR), g("--fresh-file"), g("--out-dir", HERE + "/out"), g("--fit-rows", HERE + "/FIT_ROWS.json"), g("--tag"))
    c3 = js["C3"]
    good = c3["disjoint"] and c3["sign_ok"] and c3["fresh_recording_used_BS_own_head"] and c3["both_forms_of_a_clip_share_a_fold"] and js["n_rows_by_form"] == js["n_rows_expected"]
    return 0 if good else 2


if __name__ == "__main__":
    sys.exit(main())
