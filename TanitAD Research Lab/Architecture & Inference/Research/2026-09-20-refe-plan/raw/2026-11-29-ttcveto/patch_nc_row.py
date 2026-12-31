"""MM 2026-11-29 ~16:58Z (TTC dump running, no part written): add an NC-only checker row to ttc_analyse.py, so the phantom-free NC veto
(d0 / a0) is read from the same dump. The NC feasibility run (ncveto/) took its t0 set from the cache's step 0, which includes
single-observation phantoms (nc_dump.py:140-148), exactly like ttc_dump's d / a. Writes atomically."""
import os
P = "E:/Projects/TanitAD-artifacts/ttcveto/ttc_analyse.py"
s = open(P, encoding="utf-8").read()
a = 'CHK = {"ttc": (lambda b: b["ttc"], R2), "nc_ttc": (lambda b: b["nc"] & b["ttc"], R2),'
assert s.count(a) == 1
s = s.replace(a, 'CHK = {"nc": (lambda b: b["nc"], R2), "ttc": (lambda b: b["ttc"], R2), "nc_ttc": (lambda b: b["nc"] & b["ttc"], R2),')
compile(s, P, "exec")
open(P + ".new", "w", encoding="utf-8", newline="").write(s)
os.replace(P + ".new", P)
print("patched")
