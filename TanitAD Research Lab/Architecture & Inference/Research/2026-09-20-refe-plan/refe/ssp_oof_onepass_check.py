#!/usr/bin/env python3
"""REFe-BCE one-pass OOF check (PREREG_REFE_BCE.md section 2: "scoring several saved steps in one OOF pass is allowed if it gives the same logits as one pass per step, checked on 64 tokens, bit-equal").

`ssp_train.py oof --oof-steps 0,250,500,1000,2000` already scores every listed step in ONE trunk pass (l2_train.oof_arrays: the trunk context of a batch is computed once and every
(arm, step, fold) scorer reads it).  The chain called it once per step (5 trunk passes of ~2.3 h).  This script is the gate on switching the chain to one pass (OOF_ONEPASS=1):
it takes the first-by-stride 64 tokens of the JUDGE index, scores them (a) once per step into per_step/ (exactly the chain's per-step form: one dir, five invocations) and (b) all steps in one call into
one_pass/, and demands every oof_<arm>_step<S>.npy to be BIT-EQUAL (raw bytes), the token sha / n to agree, and the comparison to be non-vacuous (finite, non-zero logits; steps differ from each other).
Controls: a mutation that moves one logit by one ulp in the one-pass output must make `compare_dirs` fail (tests); a comparison of a file with itself must pass.

  python ssp_oof_onepass_check.py --runs <run_ssp-style run dir> --index <judge pod index> --ckpt <C1> --ckpt-sha256 <sha> --calib-table <json> --calib table --trunk-precision fp32 --scorer-precision fp32 \
      --tf32 on --oof-batch 4 --io-threads 6 --device cuda --out <new dir> [--n-tokens 64] [--steps 0,250,500,1000,2000] [--marker <run>/markers/OOF_ONEPASS.OK]
rc 0 + ZZSSP_ONEPASS_PASS = bit-equal (and the marker is written, if asked); rc 3 + ZZSSP_ONEPASS_FAIL = not equal.  GPU use: the two scorings of 64 tokens (minutes); take the gpu lock as every GPU job does.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402

import l2_common as C  # noqa: E402
import ssp_common as S  # noqa: E402

DEFAULT_STEPS = "0,250,500,1000,2000"


def subset_index(index, out_csv, n_tokens: int) -> list:
    """n_tokens rows spread by stride over the pool's canonical (log, token) order (so several folds and logs are exercised), written as an index of the same columns.  -> the rows."""
    rows = S.read_index(index)
    S.assert_real_only(rows, "ssp_oof_onepass_check.py")
    rows = sorted(rows, key=lambda r: (r["log"], r["token"]))
    if n_tokens < 1 or n_tokens > len(rows):
        raise SystemExit(f"REFUSED: --n-tokens {n_tokens} is not in 1..{len(rows)}")
    pick = sorted({int(i) for i in np.linspace(0, len(rows) - 1, n_tokens).round()})
    sub = [rows[i] for i in pick]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(sub)
    return sub


def compare_dirs(per_step: Path, one_pass: Path, steps: list) -> dict:
    """PURE (files only): every oof_<arm>_step<S>.npy of the one-pass dir against the per-step dir, raw bytes.  Non-vacuous: >= 1 file, all finite, >= 1 non-zero value per file, and at least two steps differ."""
    per_step, one_pass = Path(per_step), Path(one_pass)
    reasons, files, digests = [], {}, {}
    want = sorted(f.name for f in one_pass.glob("oof_*_step*.npy"))
    have = sorted(f.name for f in per_step.glob("oof_*_step*.npy"))
    if not want:
        reasons.append("the one-pass dir holds no oof_*_step*.npy")
    if want != have:
        reasons.append(f"file sets differ: one-pass {want} vs per-step {have}")
    for step in steps:
        if not any(f"_step{int(step):05d}.npy" in n for n in want):
            reasons.append(f"the one-pass dir has no file for step {step}")
    for n in sorted(set(want) & set(have)):
        a, b = np.load(per_step / n), np.load(one_pass / n)
        eq = a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        files[n] = {"shape": list(a.shape), "bit_equal": bool(eq), "max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.shape == b.shape else None,
                    "n_nonzero": int(np.count_nonzero(a)), "finite": bool(np.isfinite(a).all() and np.isfinite(b).all())}
        digests[n] = a.tobytes()
        if not eq:
            reasons.append(f"{n}: NOT bit-equal (max abs diff {files[n]['max_abs_diff']})")
        if not files[n]["finite"]:
            reasons.append(f"{n}: non-finite logits (a vacuous or broken comparison)")
        if files[n]["n_nonzero"] == 0:
            reasons.append(f"{n}: all zero (a vacuous comparison)")
    by_arm: dict = {}
    for n, d in digests.items():
        by_arm.setdefault(n.split("_step")[0], set()).add(d)
    if want and not any(len(v) > 1 for v in by_arm.values()):
        reasons.append("no two saved steps differ in any arm: the comparison cannot tell a per-step score from a copy")
    ma, mb = _meta(per_step), _meta(one_pass)
    for k in ("tokens_sha256", "n", "arms"):
        if ma.get(k) != mb.get(k):
            reasons.append(f"oof_meta {k}: per-step {ma.get(k)!r} != one-pass {mb.get(k)!r}")
    return {"pass": not reasons, "reasons": reasons, "files": files, "n_files": len(files)}


def _meta(d: Path) -> dict:
    p = Path(d) / "oof_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--runs", "--index", "--ckpt", "--ckpt-sha256", "--calib-table", "--out", "--trunk-precision", "--scorer-precision", "--device", "--calib", "--tf32", "--oof-batch", "--io-threads"):
        ap.add_argument(f, required=True)
    ap.add_argument("--n-tokens", type=int, default=64)
    ap.add_argument("--steps", default=DEFAULT_STEPS)
    ap.add_argument("--marker", default=None, help="written (with the report sha) ONLY when the check passes: the chain's OOF_ONEPASS=1 requires it")
    a = ap.parse_args(argv)
    import ssp_train as T
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"REFUSED: --out {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    steps = [int(x) for x in a.steps.split(",") if x != ""]
    idx = out / "idx_subset.csv"
    sub = subset_index(a.index, idx, a.n_tokens)
    base = ["--runs", a.runs, "--index", str(idx), "--ckpt", a.ckpt, "--ckpt-sha256", a.ckpt_sha256, "--calib-table", a.calib_table, "--calib", a.calib, "--oof-batch", a.oof_batch,
            "--trunk-precision", a.trunk_precision, "--scorer-precision", a.scorer_precision, "--tf32", a.tf32, "--io-threads", a.io_threads, "--device", a.device]
    for s in steps:                                                                     # the chain's per-step form: ONE dir, one invocation per step (meta ends as the last step's)
        rc = T.main(["oof", *base, "--oof-steps", str(s), "--out", str(out / "per_step")])
        if rc != 0:
            raise SystemExit(f"per-step OOF for step {s} returned rc {rc}")
    rc = T.main(["oof", *base, "--oof-steps", ",".join(str(s) for s in steps), "--out", str(out / "one_pass")])
    if rc != 0:
        raise SystemExit(f"one-pass OOF returned rc {rc}")
    # the per-step dir's meta lists only its last step: compare the fields that must agree (token sha, n, arms)
    r = compare_dirs(out / "per_step", out / "one_pass", steps)
    r.update({"n_tokens": len(sub), "steps": steps, "device": a.device, "trunk_precision": a.trunk_precision, "scorer_precision": a.scorer_precision, "tf32": a.tf32})
    rep = out / "onepass_check.json"
    rep.write_text(json.dumps(r, indent=1), encoding="utf-8")
    if r["pass"]:
        if a.marker:
            Path(a.marker).write_text(f"{C.sha256_file(rep)} {len(sub)} tokens {a.steps}\n", encoding="utf-8")
        print("ZZSSP_ONEPASS_PASS", json.dumps({"n_files": r["n_files"], "n_tokens": len(sub)}), flush=True)
        return 0
    print("ZZSSP_ONEPASS_FAIL", json.dumps(r["reasons"][:6]), flush=True)
    return 3


if __name__ == "__main__":
    sys.exit(main())
