#!/usr/bin/env python3
"""wua_axc1d.py -- AXC1D (ADD178) reads. New file beside wua_axc1.py, wua_axrk4.py and wua_near.py (all unedited). Imports wua_axc1 (which imports wua_axrk4 -> wua_near, sha-asserts wua_path_only.py,
registers AXRK_s0/s1, AX1_s0/s1 as pseudo seeds 9009..9012, AXRK4_s0/s1 as 9013, 9014 and AXC1_s0/s1 as 9015, 9016), then APPENDS AXC1D_s0, AXC1D_s1 to wua_path_only.ORDER -> pseudo seeds 9017, 9018.
Existing seeds unchanged (asserted).
  extract RUN CKPT SHA256 | imag RUN CKPT SHA256 plain | imag RUN CKPT SHA256 near   (plain = wua_path_only.cmd_imag as wua_plain_aux.py; near = wua_near.cmd_imag)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_axc1 as X1
N = X1.N
for _r in ("AXC1D_s0", "AXC1D_s1"):
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "AXRK4_s0", "AXRK4_s1", "AXC1_s0", "AXC1_s1", "AXC1D_s0", "AXC1D_s1")] == [9009, 9010, 9011, 9012, 9013, 9014, 9015, 9016, 9017, 9018]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "imag":
        b = sys.argv[5] if len(sys.argv) > 5 else "near"
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]) if b == "plain" else N.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4], b))
    sys.exit(__doc__)
