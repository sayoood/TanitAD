import sys
P = sys.argv[1]
t = open(P, encoding="utf-8", newline="").read()
new = open("F:/TanitAD-scratch/compose_fix/tmp/newtests.py", encoding="utf-8", newline="").read()
anchor = "# ------------------------------------------------------------------------------------------------ the mutation anchors\n"
assert t.count(anchor) == 1
t = t.replace(anchor, new + anchor)
old = "below; this tree must reproduce it key for key and bit for bit."
assert t.count(old) == 1
t = t.replace(old, old + " Section 7 (2026-10-28) proves the perturbation draws from a stream INDEPENDENT of the swap's even at equal seeds (the box-2 defect: 0.2492 instead of 0.3).")
open(P, "w", encoding="utf-8", newline="").write(t)
print("inserted")
