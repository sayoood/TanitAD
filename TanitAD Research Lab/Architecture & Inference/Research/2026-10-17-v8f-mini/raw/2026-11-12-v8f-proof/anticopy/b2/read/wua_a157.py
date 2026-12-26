#!/usr/bin/env python3
"""wua_a157.py -- ADD157 (ACTCONS-RH) A3/A4 reads. New file beside wua_axc1d.py, wua_axc1.py, wua_axrk4.py and wua_near.py (all unedited). Imports wua_axc1d (which imports the chain down to wua_near and wua_path_only, sha-asserts the frozen readers,
registers pseudo seeds up to AXC1D_s1 = 9018), then APPENDS the ten ADD157 labels A157_<RUN> to wua_path_only.ORDER -> pseudo seeds 9019..9028 (pod order). Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain     (plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; the frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802 via the path-only wrapper)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_axc1d as X
N = X.N
RUNS = ("C0R0_s0", "C1R1_s0", "C1R0_s0", "C0R1_s0", "C0R0_s1", "C1R1_s1", "C1R0_s1", "C0R1_s1", "C0R0b_s0", "NEG_s0")
LABELS = tuple("A157_" + r for r in RUNS)
for _r in LABELS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("AXC1D_s0", "AXC1D_s1")] == [9017, 9018]
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == list(range(9019, 9029))
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "r1":                                    # control r1: LABEL SRC_NPZ SRC_JSON CKPT SHA256 (copy-last on that extraction; wrapper cmd_r1)
        sys.exit(N.P.cmd_r1(*sys.argv[2:7]))
    if c == "imag":
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]))
    sys.exit(__doc__)
