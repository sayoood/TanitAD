#!/usr/bin/env python3
"""wua_a188.py -- ADD188 A3/A4 reads (box-2 arms). New file beside wua_a187.py (unedited). Imports wua_a187 (which imports wua_a186 ... and registers the labels 9042-9055), then APPENDS the label slots of this card's two arms to
wua_path_only.ORDER: A188_C0R1Bb_s0 9056, A188_C0R1Bc_s0 9057. The control C0R0Bc_s0 keeps its ADD187 slot A187_C0R0Bc_s0 (9055, registered by wua_a187). Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_a187 as X
N = X.N
RUNS = ("C0R1Bb_s0", "C0R1Bc_s0")
SLOTS = ("A188_C0R1Bb_s0", "A188_C0R1Bc_s0")
LABELS = SLOTS
for _r in SLOTS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("A157_C0R0_s0", "A157_C0R0b_s0", "A157_NEG_s0")] == [9019, 9027, 9028]
assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9054, 9055]
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == [9056, 9057]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "r1":
        sys.exit(N.P.cmd_r1(*sys.argv[2:7]))
    if c == "imag":
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]))
    sys.exit(__doc__)
