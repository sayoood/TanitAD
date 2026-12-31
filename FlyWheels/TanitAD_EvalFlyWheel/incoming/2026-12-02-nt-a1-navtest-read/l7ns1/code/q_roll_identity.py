#!/usr/bin/env python3
"""q_roll_identity -- L7-NS-1 control Q2 (PREREG_L7NS1_QRERANK.md sec. 4): the q-tapping roll reproduces the E-NS-HEAD fan bit for bit.

  python q_roll_identity.py --new-s0 fan_R8_LEGAL.npz --new-s1 fan_R8_LEGAL_s1.npz --banked-s0 B/fan_R8_LEGAL.npz --banked-s1 B/fan_R8_LEGAL_s1.npz --out Q2.json
         [--expect-n 2089] [--subset-ok]

``sel_idx``, ``anchor_traj``, ``refined_logits``, ``sel_score`` must be EQUAL (np.array_equal, bit-exact) on every token.  Full read: the new token set must equal the banked
one (2,089).  ``--subset-ok`` (smoke): the new tokens must be a subset of the banked ones and are compared on those.  Also reported (never gating): ``reach_keep``,
``anchor_logits``, ``traj``, ``seed`` equality, the largest abs differences, and the sha256 of both files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

GATING = ("sel_idx", "anchor_traj", "refined_logits", "sel_score")
BESIDE = ("reach_keep", "anchor_logits", "traj", "seed")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def compare_fans(new: dict, banked: dict, *, expect_n=None, subset_ok=False) -> dict:
    nt = [str(t) for t in new["token"]]
    bt = [str(t) for t in banked["token"]]
    if len(set(nt)) != len(nt):
        return {"pass": False, "reason": "duplicate tokens in the new fan"}
    bpos = {t: i for i, t in enumerate(bt)}
    missing = [t for t in nt if t not in bpos]
    out = {"n_new": len(nt), "n_banked": len(bt), "new_tokens_not_in_banked": len(missing)}
    if missing:
        return dict(out, **{"pass": False, "reason": f"{len(missing)} new tokens are not in the banked fan (e.g. {missing[:2]})"})
    set_equal = set(nt) == set(bt)
    cov_ok = set_equal if not subset_ok else True
    n_ok = (expect_n is None) or (len(nt) == expect_n) or subset_ok
    idx = np.asarray([bpos[t] for t in nt], np.int64)
    res = {}
    all_eq = True
    for k in GATING + BESIDE:
        if k not in new or k not in banked:
            res[k] = {"present_new": k in new, "present_banked": k in banked, "equal": None, "gating": k in GATING}
            if k in GATING:
                all_eq = False
            continue
        a, b = np.asarray(new[k]), np.asarray(banked[k])[idx]
        eq = bool(a.shape == b.shape and np.array_equal(a, b))
        md = None
        if a.shape == b.shape and a.dtype.kind in "fiu" and a.size:
            md = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
        per_tok_bad = int((np.asarray(a != b).reshape(len(nt), -1).any(1)).sum()) if a.shape == b.shape else None
        res[k] = {"equal": eq, "max_abs_diff": md, "n_tokens_differing": per_tok_bad, "gating": k in GATING}
        if k in GATING and not eq:
            all_eq = False
    return dict(out, token_sets_equal=bool(set_equal), subset_mode=bool(subset_ok), n_as_expected=bool(n_ok), keys=res,
                **{"pass": bool(all_eq and cov_ok and n_ok)})


def mutate_fan(fan: dict) -> dict:
    """Q2 deliberate-regression arm: one logit nudged by one ULP-ish amount -> must FAIL."""
    m = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in fan.items()}
    m["refined_logits"] = np.asarray(m["refined_logits"]).copy()
    flat = m["refined_logits"].reshape(-1)
    flat[0] = np.nextafter(flat[0], np.float32(np.inf))
    return m


def load(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["token"] = np.asarray([str(t) for t in d["token"]])
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("new-s0", "banked-s0", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--new-s1", default="", help="omit (with --banked-s1) in the smoke: one seed")
    ap.add_argument("--banked-s1", default="")
    ap.add_argument("--mutate", action="store_true", help="deliberate-regression arm: one logit of the new fan nudged; must exit 3")
    ap.add_argument("--expect-n", type=int, default=2089)
    ap.add_argument("--subset-ok", action="store_true", help="smoke: compare only the tokens the new roll has")
    a = ap.parse_args(argv)
    res = {"seeds": {}, "subset_ok": bool(a.subset_ok), "mutated": bool(a.mutate)}
    for sd in ("s0", "s1"):
        n, b = getattr(a, f"new_{sd}"), getattr(a, f"banked_{sd}")
        if not n and not b:
            continue
        if not (n and b):
            ap.error(f"--new-{sd} and --banked-{sd} go together")
        new = load(n)
        r = compare_fans(mutate_fan(new) if a.mutate else new, load(b), expect_n=a.expect_n, subset_ok=a.subset_ok)
        r["new_file"], r["banked_file"] = n, b
        r["new_sha256"], r["banked_sha256"] = sha256_file(n), sha256_file(b)
        res["seeds"][sd] = r
    res["pass"] = bool(all(v["pass"] for v in res["seeds"].values()))
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("ZZQ2 " + json.dumps({"pass": res["pass"], "seeds": {k: v["pass"] for k, v in res["seeds"].items()}}), flush=True)
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
