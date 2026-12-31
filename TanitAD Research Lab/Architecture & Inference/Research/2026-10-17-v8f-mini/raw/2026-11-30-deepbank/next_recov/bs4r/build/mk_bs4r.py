"""mk_bs4r.py -- bs4r = the B-s read (next_recov/bsr) with the arm names BS4_sK, W 4.0 and its own paths (PREREG_L2_BS4). Mechanical, counted replacements on a fresh copy of bsr's code
(the B-s files themselves are only READ). The hand edits for what is new (three-file P0, BS4 - BS beside, head fit, own-bytes log tail) are made on the copies afterwards and are NOT part of this script.
Refuses to overwrite an existing bs4r file."""
import os
import re

SRC = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr"
DST = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r"
FILES = {"bs_read.py": "bs4_read.py", "bs_roll.py": "bs4_roll.py", "bs_engine.py": "bs4_engine.py", "run_bs_read.py": "run_bs4_read.py", "test_bs_read.py": "test_bs4_read.py",
         "run_bs_read_mutants.py": "run_bs4_read_mutants.py", "diag/dvhat_replay.py": "diag/dvhat_replay.py", "run_bs_read.cmd": "run_bs4_read.cmd", "run_tests.cmd": "run_tests.cmd", "run_mutants.cmd": "run_mutants.cmd"}
RULES = [(r"bs_(read|roll|engine)", r"bs4_\1"), (r"bs_chain\.rc", "bs4_chain.rc"), (r"PREREG_L2_BS(?![0-9A-Za-z_])", "PREREG_L2_BS4"),
         (r"RESULT_BS\.json", "RESULT_BS4.json"), (r"C1_BS\.json", "C1_BS4.json"), (r"BS_SEQ", "BS4_SEQ"), (r"BS\.done", "BS4.done"), (r"BS-SEQ", "BS4-SEQ"), (r"BS-READ", "BS4-READ"),
         (r"BS_s(?=[01K{\[(\"])", "BS4_s"), (r"BS_(minus_|vs_|VS_)", r"BS4_\1"), (r"BS_(W|K|NR)\b", r"BS4_\1"), (r"BS(cam|off)", r"BS4\1"), (r"H-ST-BS-1", "H-ST-BS4-1"),
         (r"(?<![A-Za-z0-9])bsr(?![A-Za-z0-9])", "bs4r"), (r"(?<![A-Za-z0-9_])BS(?![A-Za-z0-9_])", "BS4")]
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
        if re.search(r"(?<![0-9.])1\.0(?![0-9])", l) and re.search(r"BS4_W|BS4_K|along_sup|w-along|\bw\b|\"w\"", l):
            print("CHECK", b, i, l.strip()[:200])
