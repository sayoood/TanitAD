"""derive_read_a176.py -- writes read_acfam_a176.py from anticopy/read2/read_acfam.py (sha recorded) by COUNTED replacements (each must match exactly the stated number of times, else it stops).
Only the arm tables, the card table and the labels change; every engine call, the pinned module sha, the estimators and the bar-3 rule are read_acfam.py's."""
import hashlib, sys
SRC = "F:/TanitAD-scratch/v8proof/anticopy/read2/read_acfam.py"
DST = "F:/TanitAD-scratch/v8proof/add176/reads/read_acfam_a176.py"
s = open(SRC, encoding="utf-8", newline="").read()
sha = hashlib.sha256(s.encode("utf-8")).hexdigest()
R = [
 # (old, new, count)
 ('r"""read_acfam.py -- four-family reader for cards ADD156 (ANTICOPY, bar 3) and ADD174 (AUXIMAG, bar 3).',
  'r"""read_acfam_a176.py -- four-family reader for card ADD176 (the distance-trained encoder inside v8F; PREREG_V8F_PROOF_ADD176.md section 4/5 with AM1). Derived from read_acfam.py (sha256 %s) by derive_read_a176.py (counted replacements only).\nPrimary pair INT - CTLr (pooled over bases RH_s0 and RH_s1); beside: INT - CTL, CTLr - CTL; floor CTLb - CTL (ADD156 banked dumps, base RH_s0, seed 0) beside every cell.\nOriginal docstring follows.\nread_acfam.py -- four-family reader for cards ADD156 (ANTICOPY, bar 3) and ADD174 (AUXIMAG, bar 3).' % sha, 1),
 ('LEVER_PAIRS = {"RKHI-CTL": ("RKHI", "CTL"), "RKLO-CTL": ("RKLO", "CTL"), "AXRK-CTL": ("AXRK", "CTL"), "AX1-CTL": ("AX1", "CTL"), "AXRK-RKHI": ("AXRK", "RKHI")}',
  'LEVER_PAIRS = {"INT-CTLr": ("INT", "CTLr"), "INT-CTL": ("INT", "CTL"), "CTLr-CTL": ("CTLr", "CTL")}', 1),
 ('CARDS = {"ADD156": {"named": "RKHI-CTL", "beside": ["RKLO-CTL"]}, "ADD174": {"named": "AXRK-CTL", "beside": ["AX1-CTL", "AXRK-RKHI"]}}',
  'CARDS = {"ADD176": {"named": "INT-CTLr", "beside": ["INT-CTL", "CTLr-CTL"]}}', 1),
 ('SEEDS_ALL = {"CTL": (0, 1), "RKHI": (0, 1), "RKLO": (0, 1), "AXRK": (0, 1), "AX1": (0, 1), "CTLb": (0,)}',
  'SEEDS_ALL = {"INT": (0, 1), "CTLr": (0, 1), "CTL": (0, 1), "CTLb": (0,)}', 1),
 ('res = {"reader": "read_acfam.py", "cards": ["PREREG_V8F_PROOF_ADD156 (bar 3, section 4)", "PREREG_V8F_PROOF_ADD174 (bar 3, section 5)"],',
  'res = {"reader": "read_acfam_a176.py", "cards": ["PREREG_V8F_PROOF_ADD176 (sections 4 and 5) + AM1 (CTLr primary)"],', 1),
 ('s_arms = [x for x in ("CTL", "RKHI", "RKLO", "AXRK", "AX1") if set(seeds) <= set(ok_tick[x])]',
  's_arms = [x for x in ("INT", "CTLr", "CTL") if set(seeds) <= set(ok_tick[x])]', 1),
 ('Pairs: RKHI-CTL, RKLO-CTL (ADD156); AXRK-CTL, AX1-CTL (ADD174, deciding); AXRK-RKHI (beside); noise floor CTLb-CTL (base RH_s0, seed 0 only) beside every lever cell.',
  'Pairs: INT-CTLr (primary, AM1), INT-CTL and CTLr-CTL (beside); noise floor CTLb-CTL (base RH_s0, seed 0 only) beside every lever cell.', 1),
 ('"# READ_ACFAM -- four families, bar 3 of ADD156 and ADD174"', '"# READ_ACFAM_A176 -- four families of card ADD176 (INT - CTLr primary)"', 1),
 ('"READ_ACFAM.json"', '"READ_ACFAM_A176.json"', 1),
 ('"READ_ACFAM.md"', '"READ_ACFAM_A176.md"', 1),
 ('"4 family cell tables of bar 3"', '"4 family cell tables"', 0),
]
for old, new, n in R:
    c = s.count(old)
    if c != n:
        sys.exit("COUNT %d != %d for: %s" % (c, n, old[:80]))
    s = s.replace(old, new)
# the pairs of bar 3: seeds_read must equal both bases; LEVER_PAIRS defaults and 'CTL' spread arm / s3 arm stay (ADD156 convention: CTL's two seeds give the spread)
open(DST, "w", encoding="utf-8", newline="\n").write(s)
print("wrote", DST, "from read_acfam.py sha256", sha)
