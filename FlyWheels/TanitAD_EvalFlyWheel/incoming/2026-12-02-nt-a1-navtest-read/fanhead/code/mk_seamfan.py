#!/usr/bin/env python3
"""mk_seamfan.py -- MM 2026-12-03, pre-smoke for E-NS-HEAD's SCORING path only (no GPU, no fan dump).

Builds a stand-in fan npz from an existing bridge seam: every token's 149 "candidates" are the seam's own emitted knots (sel_idx 0).
Scoring it with ``fan_headroom.py score --harness-csv <the same roll's harness CSV>`` then tests, before any fan exists, exactly the
pieces the CPU tests could not: the NAVSIM v1.1 import under the pod's python, the MetricCache layout, the parts order,
``knots_to_navsim`` vs the poses the bridge submitted, and score_plans' PDMS vs the harness PDMS (K2-lite).  It also checks that the
seam's knots reproduce its poses through the bridge's converter.  Never a headroom number: all 149 candidates are identical.
    python3 mk_seamfan.py --seam <seam_R8_LEGAL.npz> --bridge-py <bridge.py> --out <seamfan.npz> [--limit N]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seam", required=True)
    ap.add_argument("--bridge-py", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-cand", type=int, default=149)
    a = ap.parse_args(argv)
    z = np.load(a.seam, allow_pickle=False)
    tok, knots, poses = z["token"], z["knots"].astype(np.float64), z["poses"].astype(np.float64)
    if a.limit:
        tok, knots, poses = tok[:a.limit], knots[:a.limit], poses[:a.limit]
    spec = importlib.util.spec_from_file_location("fh_bridge", a.bridge_py)
    m = importlib.util.module_from_spec(spec)
    sys.modules["fh_bridge"] = m                      # @dataclass in bridge.py needs its module registered
    spec.loader.exec_module(m)
    d = max(float(np.abs(np.asarray(m.knots_to_navsim(k), np.float64) - p).max()) for k, p in zip(knots, poses))
    print(f"ZZSEAMFAN knots->poses max|diff| {d:.3g} over {len(tok)} tokens ({'PASS' if d <= 1e-5 else 'FAIL'})")
    fan = np.repeat(knots[:, None, :, :], a.n_cand, axis=1).astype(np.float32)
    np.savez(a.out, token=np.asarray([str(t) for t in tok]), anchor_traj=fan, sel_idx=np.zeros(len(tok), np.int64),
             traj=knots.astype(np.float32))
    print(f"ZZSEAMFAN wrote {a.out}: {fan.shape}")
    return 0 if d <= 1e-5 else 3


if __name__ == "__main__":
    sys.exit(main())
