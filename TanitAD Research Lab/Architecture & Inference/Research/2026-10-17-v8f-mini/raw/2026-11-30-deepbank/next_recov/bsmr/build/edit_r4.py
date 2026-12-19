"""edit_r4.py -- small text fixes of bsm_read.py (W 1.0 in a docstring)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_read.py"
ed.sub(P, "(w, windows) = (4.0, swap)", "(w, windows) = (1.0, swap)")
print("edit_r4 done")
