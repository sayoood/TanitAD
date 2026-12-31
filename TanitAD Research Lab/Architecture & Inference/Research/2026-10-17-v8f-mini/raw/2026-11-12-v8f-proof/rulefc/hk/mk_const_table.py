"""mk_const_table.py -- card PREREG_V8F_PROOF_ADD154 (HEADCONST10K) section 2: the constant K and CONST_TABLE.npz. Dev box, CPU, numpy only.
  python -I mk_const_table.py --logs LOGDIR --head HEAD_TABLE.npz --out OUTDIR
K = the mean of the fed closing c_src over every main-phase look (tick and later-look logs) with present and est_ok True of the six ADD152 runs, equal weight per
look, rounded to 0.001 m/s; K = -2.000 if the logs are not whole (a run or key missing, fewer than 10,000 looks). The table: the head table's rows, est = K where the
head table is finite and NaN elsewhere."""
import argparse
import hashlib
import json
import os

import numpy as np

RUNS = ("H_RQ50KV1_s0", "H_RQ50KV1_s1", "H_RQ50KV1_s2", "H_RQ50KV1_P30_s0", "H_RQ50KV1_P30_s1", "H_RQ50KV1_P30_s2")
FALLBACK, MIN_LOOKS = -2.0, 10000


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def constant(logdir, runs=RUNS):
    """-> (K, info). Pure function of the log files."""
    vals, per, whole = [], {}, True
    for r in runs:
        for kind in ("rule_log_%s.npz", "rule_log_mid_%s.npz"):
            p = os.path.join(logdir, kind % r)
            if not os.path.isfile(p):
                whole = False
                per[kind % r] = "missing"
                continue
            with np.load(p, allow_pickle=True) as z:
                if not all(k in z.files for k in ("c_src", "present", "est_ok")):
                    whole = False
                    per[kind % r] = "keys missing"
                    continue
                m = z["present"].astype(bool) & z["est_ok"].astype(bool)
                v = z["c_src"].astype(np.float64)[m]
            if not np.isfinite(v).all():
                whole = False
            vals.append(v)
            per[kind % r] = {"looks": int(len(v)), "mean": float(v.mean()) if len(v) else None}
    allv = np.concatenate(vals) if vals else np.zeros(0)
    n = int(len(allv))
    if not whole or n < MIN_LOOKS:
        return FALLBACK, {"rule": "fallback", "looks": n, "per_log": per}
    return round(float(allv.mean()), 3), {"rule": "mean of fed c_src on present looks with est_ok", "looks": n, "raw_mean": float(allv.mean()),
                                          "sd": float(allv.std()), "per_log": per}


def const_table(head_path, K):
    with np.load(head_path, allow_pickle=False) as z:
        ci, fr, est = z["clip_index"].copy(), z["frame"].copy(), z["est"].astype(np.float64)
    return {"clip_index": ci, "frame": fr, "est": np.where(np.isfinite(est), float(K), np.nan)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    K, info = constant(a.logs)
    t = const_table(a.head, K)
    p = os.path.join(a.out, "CONST_TABLE.npz")
    with open(p, "wb") as fh:
        np.savez(fh, **t)
    res = {"card": "PREREG_V8F_PROOF_ADD154", "K_mps": K, "info": info, "head_table_sha256": sha(a.head), "const_table_sha256": sha(p),
           "rows": int(len(t["est"])), "rows_with_K": int(np.isfinite(t["est"]).sum())}
    json.dump(res, open(os.path.join(a.out, "CONST.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print("K", K, "looks", info["looks"], "table", res["const_table_sha256"][:16])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
