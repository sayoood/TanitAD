#!/usr/bin/env python3
"""wua_b2.py -- ADD185 AM2 (box-2 arms) A3/A4 reads. New file beside wua_a184.py (unedited; wua_a185.py is NOT imported: the pod labels of ADD185 never ran). Imports wua_a184 (which imports wua_a182 ... wua_a157 and registers
the ADD179 .. ADD184 labels), then APPENDS the label slots of the box-2 runs to wua_path_only.ORDER: A185B2_V2DB_s0 9042, A185B2_V2DBb_s0 9043, three reserved slots 9044-9046, A185B2_C0R0B_s0 9047, A185B2_C0R0Bb_s0 9048, A185B2_V2TB_s0 9049
(the AM2 run map). Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua_a184 as X
N = X.N
RUNS = ("V2DB_s0", "V2DBb_s0", "C0R0B_s0", "C0R0Bb_s0", "V2TB_s0")
SLOTS = ("A185B2_V2DB_s0", "A185B2_V2DBb_s0", "RSV_9044", "RSV_9045", "RSV_9046", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0")
LABELS = tuple(s for s in SLOTS if not s.startswith("RSV_"))
for _r in SLOTS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("A157_C0R0_s0", "A157_C0R0b_s0", "A157_NEG_s0")] == [9019, 9027, 9028]
assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9040, 9041]
assert [N.P.ORDER.index(r) for r in X.LABELS + SLOTS] == list(range(N.P.ORDER.index(X.LABELS[0]), N.P.ORDER.index(X.LABELS[0]) + 2 + len(SLOTS)))      # the ADD184 labels sit right before the box-2 slots
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == [9042, 9043, 9047, 9048, 9049]
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "extract":
        sys.exit(N.P.cmd_extract(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]))
    if c == "r1":
        sys.exit(N.P.cmd_r1(*sys.argv[2:7]))
    if c == "imag":
        sys.exit(N.P.cmd_imag(sys.argv[2], sys.argv[3], sys.argv[4]))
    sys.exit(__doc__)
