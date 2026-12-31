"""make_fs1.py -- PREREG_RE_FITSEED.md, FIT-MOVES branch (MM, 2026-12-20): seed 0's readout at fold rng 1, written to out/fs1.

fit_re.fit_seed(0) unchanged except the fold rng: fit_rh.fit is called with seed=1 (it chooses lambda; the readout is refit on ALL rows at the
chosen lambda) and fit_re.fold_of_rows (the clip-split check of C3) uses rng 1 too.  The calls files are RE's own (sha256 checked against
out/fit_s0.json).  Writes out/fs1/readout_s0.npz, out/fs1/fit_s0.json (fold_rng 1) and out/fs1/FIT_ROWS.json.  Reads no eval row."""
import functools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import fit_re as FR  # noqa: E402  (imported, not edited)

FIT = FR.FIT
FS1 = HERE + "/out/fs1"
RNG = 1


def main():
    re_js = json.load(open(HERE + "/out/fit_s0.json", encoding="utf-8"))
    fs = json.load(open(HERE + "/RESULT_RE_FITSEED.json", encoding="utf-8"))
    assert fs["name"] == "FIT-MOVES" and fs["seeds_moved_at_rng1"] == [0], (fs["name"], fs["seeds_moved_at_rng1"])
    want_lam = fs["seeds"]["s0"]["by_rng"]["1"]["lambda"]
    orig = FIT.fit
    FIT.fit = functools.partial(orig, seed=RNG)
    FR.fold_of_rows = lambda rows, n_folds=FIT.N_FOLDS, seed=RNG: FIT.fold_ids(rows["ci"], n_folds, RNG)
    try:
        os.makedirs(FS1, exist_ok=True)
        js = FR.fit_seed(0, out_dir=FS1, fit_rows=FS1 + "/FIT_ROWS.json")
    finally:
        FIT.fit = orig
    problems = []
    if js["inputs"]["sha256"] != re_js["inputs"]["sha256"]:
        problems.append("calls files differ from RE's")
    if js["lambda"] != want_lam:
        problems.append(f"lambda {js['lambda']} != the replicate's {want_lam}")
    if js["lambda"] == re_js["lambda"]:
        problems.append("lambda equals RE's: no FIT-MOVES branch")
    if not FR.fit_good(js):
        problems.append("fit_good False (C3)")
    z_new, z_re = np.load(FS1 + "/readout_s0.npz"), np.load(HERE + "/out/readout_s0.npz")
    diff = float(np.max(np.abs(z_new["w"] - z_re["w"])))
    same_mu_sd_b = bool(np.array_equal(z_new["mu"], z_re["mu"]) and np.array_equal(z_new["sd"], z_re["sd"]) and float(z_new["b"]) == float(z_re["b"]))
    js["fold_rng"] = RNG
    js["prereg"] = "PREREG_RE_FITSEED.md (FIT-MOVES: seed 0 at fold rng 1), the fit of PREREG_RIDGEHEAD_E.md otherwise unchanged"
    js["vs_RE_readout"] = {"max_abs_w_diff": diff, "mu_sd_b_equal": same_mu_sd_b, "re_lambda": re_js["lambda"]}
    js["problems"] = problems
    json.dump(js, open(FS1 + "/fit_s0.json", "w", encoding="utf-8"), indent=1)
    print(f"ZZ FS1 FIT lam {js['lambda']} (RE {re_js['lambda']}) w diff {diff:.3e} mu/sd/b equal {same_mu_sd_b} problems {problems}", flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
