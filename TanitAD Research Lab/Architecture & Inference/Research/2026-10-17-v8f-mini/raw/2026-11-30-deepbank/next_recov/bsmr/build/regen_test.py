"""regen_test.py -- rewrite bsmr/test_bsm_read.py from bs4r/test_bs4_read.py with mk_bsmr.py's counted rules (used when a hand-edit script of the test file has to be re-run from the start)."""
import re
SRC = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
DST = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/test_bsm_read.py"
RULES = [(r"bs4_(read|roll|engine)", r"bsm_\1"), (r"bs4_chain\.rc", "bsm_chain.rc"), (r"PREREG_L2_BS4(?![0-9A-Za-z_])", "PREREG_L2_BSM"), (r"D_S4", "D_M"),
         (r"(?<![A-Za-z])BS4", "BSM"), (r"(?<![A-Za-z0-9])bs4r(?![A-Za-z0-9])", "bsmr"), (r"S-LOWERS", "M-CLEARS"), (r"S-NO-EFFECT", "M-NO-EFFECT"), (r"S-RAISES", "M-RAISES")]
s = open(SRC, encoding="utf-8", newline="").read()
for p, r in RULES:
    s = re.sub(p, r, s)
open(DST, "w", encoding="utf-8", newline="").write(s)
print("regenerated", len(s))
