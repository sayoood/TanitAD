#!/usr/bin/env python3
"""cap_ade -- POD-SIDE, numpy only: per token ADE (mean over the 8 poses) and FDE (4 s) of each arm's plan to the logged human future, from the seam npz and the export.
    python cap_ade.py --inputs I.json.gz --seam s0=seam.npz --seam s1=seam_s1.npz --out cap_ade.json
Reported, never a bar (CAPABILITY_CRITERIA CAP-8)."""
import argparse
import gzip
import json
import sys

import numpy as np


def ade_fde(plan: np.ndarray, human: np.ndarray):
    d = np.sqrt(((plan[:, :2] - human[:, :2]) ** 2).sum(1))
    return float(d.mean()), float(d[-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--seam", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    exp = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))["tokens"]
    out = {}
    for s in a.seam:
        n, p = s.split("=", 1)
        z = np.load(p, allow_pickle=True)
        out[n] = {str(t): ade_fde(np.asarray(z["poses"][i], float), np.asarray(exp[str(t)]["human_future_poses"], float)) for i, t in enumerate(z["token"])}
    json.dump(out, open(a.out, "w"))
    print("ZZCAPADE done", {k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    sys.exit(main())
