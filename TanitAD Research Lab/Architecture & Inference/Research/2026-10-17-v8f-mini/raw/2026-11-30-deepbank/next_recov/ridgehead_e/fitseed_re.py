"""fitseed_re.py -- PREREG_RE_FITSEED.md (MM, 2026-12-20): RE's fit at fold rng 1 (the replicate) and 2..4 (beside), training rows only.

Reads RE's two calls files per seed (sha256 must equal out/fit_s{K}.json), stacks and filters them exactly as fit_re.fit_seed, and calls
ridgehead/fit_rh.fit with seed = rng.  Control: rng 0 must reproduce RE's lambda and readout_s{K}.npz to 1e-12 (else BLOCKED).
Writes RESULT_RE_FITSEED.json beside this file.  Writes no readout, rolls nothing out, reads no eval row."""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import fit_re as FR  # noqa: E402  (imported, not edited)

FIT = FR.FIT
PREREG = HERE + "/PREREG_RE_FITSEED.md"
PREREG_SHA = "cc7c3373976c7650ec01724c84b9d30fd751f516fa94a162f45792d49da42ecc"
RNGS = (0, 1, 2, 3, 4)
TOL = 1e-12


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rows_of(K):
    js = json.load(open(f"{HERE}/out/fit_s{K}.json", encoding="utf-8"))
    fa, ff = js["inputs"]["calls_file_aged"], js["inputs"]["calls_file_fresh"]
    sha_ok = sha(fa) == js["inputs"]["sha256"]["calls_aged"] and sha(ff) == js["inputs"]["sha256"]["calls_fresh"]
    rows = FR.stack_rows(FR.load_calls(fa), FR.load_calls(ff))
    ok = np.isfinite(rows["h"]).all(1) & np.isfinite(rows["y"])
    rk = {k: v[ok] for k, v in rows.items()}
    return js, rk, sha_ok, {"calls_aged": fa, "calls_fresh": ff}


def readout_diff(R, npz):
    z = np.load(npz)
    return max(float(np.max(np.abs(np.asarray(R[k], np.float64) - np.asarray(z[k], np.float64)))) for k in ("mu", "sd", "w", "b"))


def main():
    out = {"prereg": PREREG, "prereg_sha256_ok": sha(PREREG) == PREREG_SHA, "estimator": "none (a fit-split check on training rows)",
           "evidence_class": "MEASURED, fitseed_re.py", "tol": TOL, "seeds": {}}
    blocked = [] if out["prereg_sha256_ok"] else ["P0 prereg sha256"]
    moved = []
    for K in (0, 1):
        js, rk, sha_ok, files = rows_of(K)
        s = {"calls_files": files, "calls_sha256_equal_fit_record": sha_ok, "n_rows": int(len(rk["y"])), "n_rows_fit_record": js["n_rows"],
             "re_lambda": js["lambda"], "by_rng": {}}
        if not sha_ok or s["n_rows"] != js["n_rows"]:
            blocked.append(f"s{K} rows or sha256 differ from RE's")
        for r in RNGS:
            t0 = time.time()
            R = FIT.fit(rk["h"], rk["y"], rk["ci"], lams=FR.LAMBDAS, seed=r)
            e = {"lambda": R["lam"], "oof_skill_by_lambda": [float(x) for x in R["oof_skill_by_lam"]], "oof_skill_chosen": float(np.nanmax(R["oof_skill_by_lam"])),
                 "same_lambda_as_re": R["lam"] == js["lambda"], "secs": round(time.time() - t0, 1)}
            if R["lam"] == js["lambda"]:
                e["readout_max_abs_diff_vs_re"] = readout_diff(R, f"{HERE}/out/readout_s{K}.npz")
            s["by_rng"][str(r)] = e
            print(f"s{K} rng {r}: lam {R['lam']} skill {e['oof_skill_chosen']:.4f} same {e['same_lambda_as_re']} diff {e.get('readout_max_abs_diff_vs_re')}", flush=True)
        r0, r1 = s["by_rng"]["0"], s["by_rng"]["1"]
        if not r0["same_lambda_as_re"] or r0["readout_max_abs_diff_vs_re"] > TOL:
            blocked.append(f"s{K} rng 0 does not reproduce RE's readout")
        if not r1["same_lambda_as_re"]:
            moved.append(K)
        elif r1["readout_max_abs_diff_vs_re"] > TOL:
            blocked.append(f"s{K} rng 1 at RE's lambda does not equal RE's readout")
        lams = [s["by_rng"][str(r)]["lambda"] for r in RNGS]
        s["lambda_over_rng_0_to_4"] = lams
        s["n_distinct_lambda"] = len(set(lams))
        out["seeds"][f"s{K}"] = s
    out["blocked"] = blocked
    out["seeds_moved_at_rng1"] = moved
    out["name"] = "BLOCKED" if blocked else ("FIT-MOVES" if moved else "FIT-STABLE")
    out["note"] = ("the prereg names RE's calls files as out/rec; the fit reads them from out/t1/I10RGE_*TR_s{K}/re_calls.npz, the paths in "
                   "out/fit_s{K}.json, and the binding check is their sha256 against that record")
    json.dump(out, open(HERE + "/RESULT_RE_FITSEED.json", "w", encoding="utf-8"), indent=1)
    print("ZZ RE FITSEED", out["name"], "moved", moved, "blocked", blocked, flush=True)
    return 0 if not blocked else 1


if __name__ == "__main__":
    sys.exit(main())
