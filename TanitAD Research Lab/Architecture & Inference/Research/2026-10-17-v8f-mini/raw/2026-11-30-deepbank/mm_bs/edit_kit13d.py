p = "F:/TanitAD-scratch/rollhist/deepbank/kit13/patch_checker_bs.py"
s = open(p, encoding="utf-8", newline="").read()
a = 'blk = rep_in(blk, "BS: the checker pins of PREREG_L2_BS4:'
assert s.count(a) == 1
s = s.replace(a, 'blk = rep_in(blk, "BS: the checker pins of PREREG_L2_BS:')          # the BHD block with BHD -> BS applied reads PREREG_L2_BS
open(p, "w", encoding="utf-8", newline="").write(s)
