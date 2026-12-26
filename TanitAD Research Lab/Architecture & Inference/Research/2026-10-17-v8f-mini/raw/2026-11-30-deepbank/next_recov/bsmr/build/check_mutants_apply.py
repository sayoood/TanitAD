"""check_mutants_apply.py -- every mutant of run_bsm_read_mutants.py must apply EXACTLY once to its target file in bsmr/ and change the text (no pytest, no heavy import): the cheap half of the mutation proof."""
import importlib.util
import os
import sys

HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr"
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("mutmod", HERE + "/run_bsm_read_mutants.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
bad = 0
for name, (fn, old, new) in m.MUT.items():
    s = open(f"{HERE}/{fn}", encoding="utf-8", newline="").read()
    c = s.count(old)
    if c != 1 or old == new:
        bad += 1
        print("NOT APPLICABLE", name, fn, "count", c, repr(old[:80]))
print("mutants", len(m.MUT), "not applicable", bad)
sys.exit(1 if bad else 0)
