#!/usr/bin/env python3
"""wua_a181.py -- ADD181 (ACTCONS-U2-DOSE) A3/A4 reads. New file beside wua_a180.py (unedited). Imports wua_a180 (which imports wua_a179 and wua_a157 and registers the ADD179 and ADD180 labels, pseudo seeds of ADD179 and ADD180),
then APPENDS the two ADD181 labels A181_<RUN> to wua_path_only.ORDER -> pseudo seeds 9036 (U2M77_s0) and 9037 (U2D3_s0). Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_a180 as X
N = X.N
RUNS = ("U2M77_s0", "U2D3_s0")
LABELS = tuple("A181_" + r for r in RUNS)
for _r in LABELS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("A157_C0R0_s0", "A157_NEG_s0")] == [9019, 9028]
assert [N.P.ORDER.index(r) for r in X.LABELS] == [N.P.ORDER.index(X.LABELS[0]), N.P.ORDER.index(X.LABELS[0]) + 1]
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == [9036, 9037]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "r1":
        sys.exit(N.P.cmd_r1(*sys.argv[2:7]))
    if c == "imag":
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]))
    sys.exit(__doc__)
