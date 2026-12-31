#!/usr/bin/env python3
"""thor_read -- the pod kit's r10_read.py (UNCHANGED, found next to it or via R10_CODE) with ONE change: the tier / backend string the verdict carries names Thor, not B_POD.
Every bar, estimator, rule and control is r10_read's own. The K0-POD identity control reads NOT CHECKED (pass None: it never fails a verdict) because it is a pod-backend record; on Thor the launcher
runs K0/KD on CUDA at every roll (cuda_controls.json beside each roll) and THOR_BACKEND_CHECK.json carries the cross-backend comparison.
    python -I thor_read.py <r10_read arguments>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R10_CODE = os.environ.get("R10_CODE") or os.path.join(HERE, "..", "..", "2026-12-07-r10-arm-read", "code")
sys.path.insert(0, os.path.abspath(R10_CODE))
import r10_read as R  # noqa: E402

THOR_TIER = "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, backend THOR (CUDA roll on the Jetson Thor, Thor CPU scorer; same-backend comparator = A1X-C re-rolled on Thor; never closed loop)"
R.TIER = THOR_TIER

if __name__ == "__main__":
    sys.exit(R.main())
