"""famfix.py -- recompute the stage-2 family rows with the plan on the 0.5 s grid.  MM 4a3d05, 2026-12-23.  CPU only.

DEFECT (found 2026-12-23 while reading navtest): the stage-2 dump's `feat_plan` is the model's emitted plan at ITS knot times (0.5, 1, 1.5, 2, 3, 4, 5, 6 s); `r10rl_read.families` and
`r10rl_families` read it as 8 points at 0.5 .. 4.0 s.  So the plan's 6 s point was compared with the human's 4 s point.  Scores (fan_terms) are NOT affected: the labeller knows KNOT_T.
FIX here: feat_plan -> the 8 NAVSIM poses by the bridge's own spline (cubic in time, not-a-knot, through the origin), then the unchanged `families`.
CONTROLS: (A) on 2 x 12,146 real navtest plans the conversion must reproduce the scorer's `poses` xy; (B) without the conversion the stored rows of read.json must come back exactly.
  famfix.py --tree T --work <kit>/<commit>/stage2 --read read.json --out F.json [--seams A.npz B.npz]
"""
import argparse
import json
import os
import sys

ap = argparse.ArgumentParser()
for k in ("tree", "work", "read", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--seams", nargs="*", default=[])
a = ap.parse_args()
for p in (os.path.join(a.tree, "stack"), os.path.join(a.tree, "stack", "scripts"), os.path.join(a.tree, "taniteval")):
    sys.path.insert(0, p)
import numpy as np  # noqa: E402

import r10rl_probe_read as RD  # noqa: E402
import r10rl_read as RR  # noqa: E402

KNOT_T = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
OUT_T = tuple(0.5 * (i + 1) for i in range(8))


def spline_operator(knot_t=KNOT_T, out_t=OUT_T) -> np.ndarray:
    """W [len(out_t), len(knot_t)]: the not-a-knot cubic spline in time through (0, 0) and the knots, evaluated at out_t, as a linear map of the knots (the origin contributes 0)."""
    t = np.concatenate([[0.0], np.asarray(knot_t, float)])
    n = len(t)
    h = np.diff(t)
    A, R = np.zeros((n, n)), np.zeros((n, n))              # A m = R y, m = second derivatives
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        R[i, i - 1], R[i, i], R[i, i + 1] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    A[0, 0], A[0, 1], A[0, 2] = h[1], -(h[0] + h[1]), h[0]                    # third derivative continuous at t1
    A[-1, -3], A[-1, -2], A[-1, -1] = h[-1], -(h[-2] + h[-1]), h[-2]          # ... and at t_{n-2}
    M = np.linalg.solve(A, R)
    W = np.zeros((len(out_t), n))
    for k, x in enumerate(out_t):
        i = min(max(int(np.searchsorted(t, x, side="right")) - 1, 0), n - 2)
        u, v = t[i + 1] - x, x - t[i]
        W[k] += M[i] * (u ** 3 / (6 * h[i]) - u * h[i] / 6) + M[i + 1] * (v ** 3 / (6 * h[i]) - v * h[i] / 6)
        W[k, i] += u / h[i]
        W[k, i + 1] += v / h[i]
    return W[:, 1:]


W = spline_operator()


def conv(feat_plan):
    p = np.asarray(feat_plan, np.float64).reshape(len(feat_plan), 8, 2)
    return np.einsum("kj,njc->nkc", W, p)


ctrl = {}
for s in a.seams:
    z = np.load(s, allow_pickle=False)
    d = np.abs(conv(z["knots"]) - z["poses"][:, :, :2].astype(np.float64))
    ctrl[s.split("/thor_read/")[-1]] = {"n": int(len(d)), "max_abs_m": float(d.max())}
print("CONTROL A", ctrl)
assert all(v["max_abs_m"] < 1e-3 for v in ctrl.values())

read = json.load(open(a.read, encoding="utf-8"))
te = os.path.join(a.tree, "taniteval")


def flat(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{p}/{i}")
    else:
        yield p, x


out = {"schema": "famfix/1", "read": a.read, "work": a.work, "control_A_seams": ctrl, "cells": {}}
for st in ("sample", "hold"):
    for sd in ("s0", "s1"):
        b, r = RD.load_dir(f"{a.work}/dumps/{st}_base_{sd}"), RD.load_dir(f"{a.work}/dumps/{st}_rl_{sd}")
        pos = {str(t): i for i, t in enumerate(r["token"])}
        o = np.array([pos[str(t)] for t in b["token"]])
        assert len(pos) == len(b["token"])
        r = {k: v[o] for k, v in r.items()}
        cl = [str(c) for c in b["log_name"]]
        stored = None
        for path in (("sets", st, "seeds", sd[1:]), ("sets", st, sd), ("sets", st, "cells", sd), ("sets", st, sd[1:])):
            x = read
            for k in path:
                x = x.get(k) if isinstance(x, dict) else None
            if isinstance(x, dict) and "families" in x:
                stored = x["families"]
        assert stored is not None, ("no stored families", list(read["sets"][st])[:8])
        old = json.loads(json.dumps(RR.families(b, r, cl, 2000, te), default=lambda q: q.item() if hasattr(q, "item") else list(q)))
        A_, B_ = dict(flat(old)), dict(flat(stored))
        diff = [k for k in A_ if k in B_ and A_[k] != B_[k] and not (isinstance(A_[k], float) and isinstance(B_[k], float) and abs(A_[k] - B_[k]) < 1e-9)
                and not (A_[k] != A_[k] and B_[k] != B_[k])]
        b2 = dict(b, feat_plan=conv(b["feat_plan"]).reshape(len(cl), 16))
        r2 = dict(r, feat_plan=conv(r["feat_plan"]).reshape(len(cl), 16))
        new = RR.families(b2, r2, cl, 2000, te)
        out["cells"][f"{st}_{sd}"] = {"n": len(cl), "control_B": {"n_values": len(A_), "keys_equal": set(A_) == set(B_), "n_different": len(diff), "first": diff[:3]}, "old": old, "new": new}
        print(st, sd, "CONTROL B", out["cells"][f"{st}_{sd}"]["control_B"], flush=True)
json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, default=lambda q: q.item() if hasattr(q, "item") else list(q))
print("ZZFAMFIX_DONE", a.out)
