"""mk_bsmr.py -- bsmr = the BS4 read (next_recov/bs4r, itself a counted port of bsr) with the arm names BSM_sK, W 1.0 and its own paths (PREREG_L2_BSM). Mechanical, counted replacements on a fresh copy of bs4r's code
(the bs4r files are only READ). The hand edits for what is new (names M-*, fresh clause, secondaries, controls, BS4 / RW beside, g_head) are made on the copies afterwards by the other scripts in build/ and are NOT part of this script.
Refuses to overwrite an existing bsmr file."""
import os
import re

SRC = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r"
DST = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr"
FILES = {"bs4_read.py": "bsm_read.py", "bs4_roll.py": "bsm_roll.py", "bs4_engine.py": "bsm_engine.py", "run_bs4_read.py": "run_bsm_read.py", "test_bs4_read.py": "test_bsm_read.py",
         "run_bs4_read_mutants.py": "run_bsm_read_mutants.py", "headfit.py": "headfit.py", "diag/dvhat_replay.py": "diag/dvhat_replay.py", "run_bs4_read.cmd": "run_bsm_read.cmd"}
RULES = [(r"bs4_(read|roll|engine)", r"bsm_\1"), (r"bs4_chain\.rc", "bsm_chain.rc"), (r"PREREG_L2_BS4(?![0-9A-Za-z_])", "PREREG_L2_BSM"), (r"D_S4", "D_M"),
         (r"(?<![A-Za-z])BS4", "BSM"), (r"(?<![A-Za-z0-9])bs4r(?![A-Za-z0-9])", "bsmr"),
         (r"S-LOWERS", "M-CLEARS"), (r"S-NO-EFFECT", "M-NO-EFFECT"), (r"S-RAISES", "M-RAISES")]
tot = {p: 0 for p, _ in RULES}
os.makedirs(DST + "/diag", exist_ok=True)
for a, b in FILES.items():
    assert not os.path.exists(f"{DST}/{b}"), b
    s = open(f"{SRC}/{a}", encoding="utf-8", newline="").read()
    for p, r in RULES:
        s, n = re.subn(p, r, s)
        tot[p] += n
    open(f"{DST}/{b}", "w", encoding="utf-8", newline="").write(s)
for p, n in tot.items():
    print(f"{n:4d}  {p}")
print("files", len(FILES))
for b in FILES.values():
    for i, l in enumerate(open(f"{DST}/{b}", encoding="utf-8"), 1):
        if re.search(r"(?<![0-9.])4\.0(?![0-9])|bs4|S-LOWERS|BS4", l):
            print("CHECK", b, i, l.strip()[:170])
