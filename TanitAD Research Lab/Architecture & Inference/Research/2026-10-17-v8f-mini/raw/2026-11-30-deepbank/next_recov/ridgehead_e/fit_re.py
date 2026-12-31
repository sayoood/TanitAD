"""fit_re.py K -- PREREG_RIDGEHEAD_E, section Fit.  numpy only, CPU, no eval row anywhere.
usage: python -I -X utf8 fit_re.py K [--aged-file F] [--fresh-file F] [--out-dir DIR] [--fit-rows FILE]
Rows: EVERY scored call (re_roll.py: every forward_infer call of the model planner inside the main rollout, 3 ticks per window) of every window of the 141 TRAINING clips, aged (1,271 windows -> 3,813 rows) and fresh
(2,399 windows -> 7,197 rows), both from BS_sK's own along_head driving (identity recording):
  aged : out/t1/I10RGE_RR50E1P30TR_s{K}/re_calls.npz     fresh: out/t1/I10RGE_RR50E1TR_s{K}/re_calls.npz     (h float32 [n,1024], ci, t0, tick, own_v, logged_v, dv = own - logged, dv_hat)
Target y = logged_v - own_v at that call, as recorded (= -dv).  Ridge as RW (fit_rh.fit, imported: h standardised by the training rows' own mean / sd, sd floor 1e-6, intercept, refit on all rows at the chosen lambda) with
lambda 10^-2 ... 10^6 (9 values) chosen by out-of-fold smooth-L1 skill over 5 folds BY CLIP (group = ci: all rows of a clip, both forms, all ticks, in one fold), rng 0.
Writes FIT_ROWS.json (row counts per form and the keys that ran, BEFORE the fit), <out-dir>/readout_s{K}.npz and fit_s{K}.json (lambda, out-of-fold skill by lambda, b, row counts per form, sha256 of inputs, C3 numbers)."""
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

LAMBDAS = tuple(10.0 ** e for e in range(-2, 7))          # 10^-2 ... 10^6, 9 values
N_TICKS = 3
N_WIN_AGED, N_WIN_FRESH = 1271, 2399
N_AGED, N_FRESH = N_WIN_AGED * N_TICKS, N_WIN_FRESH * N_TICKS
AGED_FILE = HERE + "/out/t1/I10RGE_RR50E1P30TR_s{k}/re_calls.npz"
FRESH_FILE = HERE + "/out/t1/I10RGE_RR50E1TR_s{k}/re_calls.npz"
RW_FIT_ROWS = NR + "/ridgehead_w/FIT_ROWS.json"           # RW's first-call keys (read only): the tick-0 keys of RE must equal them
SIGN_TOL = FIT.SIGN_TOL
EVAL_NAMES = ("grid_p30", "eval_grid_windows", "read_inputs", "strat1")


def sha256_file(p):
    return FIT.sha256_file(p)


def load_calls(path):
    """the recorded every-call rows -> dict like fit_rh.load_rows (h float64, y = logged_v - own_v, ci, t0, tick, own_v, logged_v) + the record's own mode / n_bad / n_ticks"""
    z = np.load(path)
    own, lg, dv = z["own_v"].astype(np.float64), z["logged_v"].astype(np.float64), z["dv"].astype(np.float64)
    return {"h": z["h"].astype(np.float64), "y": lg - own, "dv": dv, "ci": z["ci"].astype(np.int64), "t0": z["t0"].astype(np.int64), "tick": z["tick"].astype(np.int64), "own_v": own, "logged_v": lg,
            "mode": str(z["mode"]), "n_bad": int(z["n_bad"]), "n_ticks": int(z["n_ticks"]), "file": path}


def stack_rows(aged, fresh):
    """both forms in one row set; form 0 = aged, 1 = fresh.  Groups for the folds = ci (one clip = one episode, in BOTH forms and at every tick)"""
    cat = lambda k: np.concatenate([aged[k], fresh[k]])  # noqa: E731
    return {**{k: cat(k) for k in ("h", "y", "dv", "ci", "t0", "tick", "own_v", "logged_v")}, "form": np.concatenate([np.zeros(len(aged["y"]), np.int64), np.ones(len(fresh["y"]), np.int64)])}


def keys_of(rows):
    return {"n": int(len(rows["ci"])), "n_windows": int(len({(int(c), int(t)) for c, t in zip(rows["ci"], rows["t0"])})), "keys": [[int(c), int(t), int(k)] for c, t, k in zip(rows["ci"], rows["t0"], rows["tick"])]}


def write_fit_rows(path, k, aged, fresh):
    """FIT_ROWS.json: the row counts per form and the keys that ran (ci, t0, tick), before any fit.  Read-modify-write per seed."""
    cur = json.load(open(path, encoding="utf-8")) if os.path.isfile(path) else {}
    cur[f"s{k}"] = {"aged": dict(keys_of(aged), file=aged["file"], sha256=sha256_file(aged["file"])), "fresh": dict(keys_of(fresh), file=fresh["file"], sha256=sha256_file(fresh["file"])),
                    "rows_per_window": "every scored call: ticks 0..n_ticks-1 of the main rollout", "n_ticks": aged["n_ticks"]}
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


def coverage(rows, n_ticks=N_TICKS):
    """every window has all its ticks (a window = (ci, t0)); -> (n_windows, windows with every tick 0..n-1 exactly once)"""
    seen = {}
    for c, t, k in zip(rows["ci"], rows["t0"], rows["tick"]):
        seen.setdefault((int(c), int(t)), []).append(int(k))
    full = sum(1 for v in seen.values() if sorted(v) == list(range(n_ticks)))
    return len(seen), full


def tick0_keys(rows):
    return {(int(c), int(t)) for c, t, k in zip(rows["ci"], rows["t0"], rows["tick"]) if int(k) == 0}


def c3_numbers(rows, aged, fresh, n_win=(N_WIN_AGED, N_WIN_FRESH), selection=FIT.SELECTION, eval_grids=(FIT.EVAL_GRID_AGED, FIT.EVAL_GRID_FRESH), rw_fit_rows=RW_FIT_ROWS, k=0):
    """C3: disjoint clip sets (train ids = SELECTION.json; the eval grids' ids), every target equals logged_v - own_v from the record (<= 1e-5) and the record's own dv (own - logged) is its negative, both recordings made with BS's own
    along_head (identity, n_bad 0), at least one training row per window of both grids (every window has all its ticks; the tick-0 keys equal RW's FIT_ROWS keys of the same seed when that file is present)"""
    base = FIT.c3_numbers({"y": rows["y"], "logged_v": rows["logged_v"], "own_v": rows["own_v"]}, selection, eval_grids)
    base["sign_vs_recorded_dv"] = float(np.abs(rows["y"] + rows["dv"]).max())
    base["recording_mode"] = {"aged": aged["mode"], "fresh": fresh["mode"]}
    base["recording_n_bad"] = {"aged": aged["n_bad"], "fresh": fresh["n_bad"]}
    base["recordings_used_BS_own_head"] = bool(aged["mode"] == "identity" and fresh["mode"] == "identity" and aged["n_bad"] == 0 and fresh["n_bad"] == 0)
    cov = {}
    for nm, d, nw in (("aged", aged, n_win[0]), ("fresh", fresh, n_win[1])):
        nwin, full = coverage(d, d["n_ticks"])
        cov[nm] = {"windows": nwin, "windows_with_all_ticks": full, "expected_windows": nw}
    base["coverage"] = cov
    base["every_window_has_a_row"] = bool(all(c["windows"] == c["expected_windows"] == c["windows_with_all_ticks"] for c in cov.values()))
    try:
        fr = json.load(open(rw_fit_rows, encoding="utf-8"))[f"s{k}"]
        base["tick0_keys_equal_RW_fit_rows"] = bool(tick0_keys(aged) == {(c, t) for c, t in fr["aged"]["keys"]} and tick0_keys(fresh) == {(c, t) for c, t in fr["fresh"]["keys"]})
    except (OSError, KeyError, ValueError):
        base["tick0_keys_equal_RW_fit_rows"] = None
    return base


def fit_seed(K, aged_file=None, fresh_file=None, out_dir=HERE + "/out", fit_rows=HERE + "/FIT_ROWS.json", n_win=(N_WIN_AGED, N_WIN_FRESH), selection=FIT.SELECTION, eval_grids=None, lams=LAMBDAS, rw_fit_rows=RW_FIT_ROWS):
    aged_file, fresh_file = aged_file or AGED_FILE.format(k=K), fresh_file or FRESH_FILE.format(k=K)
    os.makedirs(out_dir, exist_ok=True)
    aged, fresh = load_calls(aged_file), load_calls(fresh_file)
    write_fit_rows(fit_rows, K, aged, fresh)                                          # the rows that ran, before any fit
    rows = stack_rows(aged, fresh)
    ok = np.isfinite(rows["h"]).all(1) & np.isfinite(rows["y"])
    rk = {kk: v[ok] for kk, v in rows.items()}
    R = FIT.fit(rk["h"], rk["y"], rk["ci"], lams=lams)
    fo = fold_of_rows(rk)
    shared = all(len(set(fo[(rk["ci"] == c)])) == 1 for c in np.unique(rk["ci"]))
    c3 = c3_numbers(rk, aged, fresh, n_win, selection, **({"eval_grids": eval_grids} if eval_grids else {}), rw_fit_rows=rw_fit_rows, k=K)
    c3["a_clip_is_never_split_across_folds"] = bool(shared)
    by_form = skill_by_form(R, rk)
    sha = {"calls_aged": sha256_file(aged_file), "calls_fresh": sha256_file(fresh_file)}
    out = f"{out_dir}/readout_s{K}.npz"
    np.savez(out + ".tmp.npz", mu=R["mu"], sd=R["sd"], w=R["w"], b=np.float64(R["b"]), lam=np.float64(R["lam"]), fold_skills=R["fold_skills"], oof_skill_by_lam=R["oof_skill_by_lam"], lams=R["lams"],
             n_rows_aged=np.int64(int((rk["form"] == 0).sum())), n_rows_fresh=np.int64(int((rk["form"] == 1).sum())), sha256_calls_aged=np.asarray(sha["calls_aged"]), sha256_calls_fresh=np.asarray(sha["calls_fresh"]))
    os.replace(out + ".tmp.npz", out)
    li = int(np.argmax(R["lams"] == R["lam"]))
    js = {"prereg": "PREREG_RIDGEHEAD_E.md (Fit)", "seed_K": K, "lambda": R["lam"], "lambdas": list(map(float, R["lams"])), "oof_skill_by_lambda": list(map(float, R["oof_skill_by_lam"])),
          "fold_skills_at_chosen_lambda": [float(x) for x in R["fold_skills"][li]], "oof_skill_chosen": float(np.nanmax(R["oof_skill_by_lam"])), "b": float(R["b"]), "n_rows": R["n_rows"],
          "n_rows_by_form": {"aged": by_form["aged"]["n"], "fresh": by_form["fresh"]["n"]}, "n_rows_expected": {"aged": n_win[0] * aged["n_ticks"], "fresh": n_win[1] * fresh["n_ticks"]},
          "n_rows_dropped_nonfinite": int((~ok).sum()), "n_episodes": R["n_episodes"], "n_folds": FIT.N_FOLDS, "fold_rng": 0, "in_sample_by_form": by_form,
          "inputs": {"calls_file_aged": aged_file, "calls_file_fresh": fresh_file, "sha256": sha, "selection_json": selection, "fit_rows_json": fit_rows}, "eval_files_read_by_the_fit": [], "C3": c3, "out": out,
          "readout_sha256": sha256_file(out), "note": "eval grids are read ONLY for the clip-id disjointness count of C3 (ids, no window, no h); the fit reads only the two training records"}
    json.dump(js, open(f"{out_dir}/fit_s{K}.json", "w", encoding="utf-8"), indent=1)
    print(f"FIT s{K}: lam {R['lam']} b {R['b']:.4f} oof skill {js['oof_skill_chosen']:.4f} rows {js['n_rows_by_form']} eps {R['n_episodes']} C3 disjoint {c3['disjoint']} sign_ok {c3['sign_ok']} shared_fold {shared}", flush=True)
    return js


def fit_good(js):
    c3 = js["C3"]
    return bool(c3["disjoint"] and c3["sign_ok"] and c3["sign_vs_recorded_dv"] <= SIGN_TOL and c3["recordings_used_BS_own_head"] and c3["a_clip_is_never_split_across_folds"] and c3["every_window_has_a_row"] and js["n_rows_by_form"] == js["n_rows_expected"]
                and c3["tick0_keys_equal_RW_fit_rows"] is not False)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    K = int(a[0])
    g = lambda f, d=None: a[a.index(f) + 1] if f in a else d  # noqa: E731
    js = fit_seed(K, g("--aged-file"), g("--fresh-file"), g("--out-dir", HERE + "/out"), g("--fit-rows", HERE + "/FIT_ROWS.json"))
    return 0 if fit_good(js) else 2


if __name__ == "__main__":
    sys.exit(main())
