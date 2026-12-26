"""copies patch_checker_bs.py and bs_suite.py into kit13 with mk_kit13.py's own rules (both are read by the gate tests)."""
import re
src = open("F:/TanitAD-scratch/rollhist/deepbank/mm_bs/mk_kit13.py", encoding="utf-8").read()
i = src.index("RULES = ["); j = src.index("tot = {")
ns = {}; exec(src[i:j], ns)
for f in ("patch_checker_bs.py", "bs_suite.py"):
    s = open(f"F:/TanitAD-scratch/rollhist/deepbank/kit12/{f}", encoding="utf-8", newline="").read()
    for p, r in ns["RULES"]:
        s = re.sub(p, r, s)
    open(f"F:/TanitAD-scratch/rollhist/deepbank/kit13/{f}", "w", encoding="utf-8", newline="").write(s)
