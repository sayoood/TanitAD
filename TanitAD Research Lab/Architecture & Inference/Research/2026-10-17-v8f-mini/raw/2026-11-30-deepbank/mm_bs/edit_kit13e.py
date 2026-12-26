import re
p = "F:/TanitAD-scratch/rollhist/deepbank/kit13/patch_checker_bs.py"
s = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
i = s.index('blk = rep_in(blk, "BS: the checker pins of PREREG_L2_BS:')
s = s[:i] + 'blk = blk.replace("BS_s{seed}", "BS4_s{seed}")                        # kit13 (PREREG_L2_BS4): the arms are BS4_s0 / BS4_s1, the checker kind stays BS' + nl + s[i:]
open(p, "w", encoding="utf-8", newline="").write(s)
