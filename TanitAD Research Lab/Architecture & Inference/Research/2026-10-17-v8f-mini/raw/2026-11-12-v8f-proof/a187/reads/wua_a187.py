#!/usr/bin/env python3
"""wua_a187.py -- ADD187 A3/A4 reads (box-2 arms). New file beside wua_a186.py (unedited). Imports wua_a186 (which imports wua_b2 ... and registers the labels 9042-9053), then APPENDS the label slots of this card's two runs to
wua_path_only.ORDER: A187_V2Fc_s0 9054, A187_C0R0Bc_s0 9055. Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_a186 as X
N = X.N
RUNS = ("V2Fc_s0", "C0R0Bc_s0")
SLOTS = ("A187_V2Fc_s0", "A187_C0R0Bc_s0")
LABELS = SLOTS
for _r in SLOTS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("A157_C0R0_s0", "A157_C0R0b_s0", "A157_NEG_s0")] == [9019, 9027, 9028]
assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9050, 9051, 9052, 9053]
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == [9054, 9055]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "r1":
        sys.exit(N.P.cmd_r1(*sys.argv[2:7]))
    if c == "imag":
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]))
    sys.exit(__doc__)
