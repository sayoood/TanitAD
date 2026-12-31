#!/usr/bin/env python3
"""wua_a186.py -- ADD186 A3/A4 reads (box-2 arms). New file beside wua_b2.py (unedited). Imports wua_b2 (which imports wua_a184 ... and registers the ADD185 box-2 labels 9042-9049), then APPENDS the label slots of this card's runs to
wua_path_only.ORDER: A186_V2E_s0 9050, A186_V2Eb_s0 9051, A186_V2F_s0 9052, A186_V2Fb_s0 9053. Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_b2 as X
N = X.N
RUNS = ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")
SLOTS = ("A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0")
LABELS = SLOTS
for _r in SLOTS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("A157_C0R0_s0", "A157_C0R0b_s0", "A157_NEG_s0")] == [9019, 9027, 9028]
assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9042, 9043, 9047, 9048, 9049]
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == [9050, 9051, 9052, 9053]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "r1":
        sys.exit(N.P.cmd_r1(*sys.argv[2:7]))
    if c == "imag":
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]))
    sys.exit(__doc__)
