"""edit_c1.py -- run_bsm_read.cmd: no --start-gib (every step reads its own floor: measured peak + 6 GiB from STEP_PEAK_GIB)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/run_bsm_read.cmd"
ed.sub(P, "run_bsm_read.py --start-gib 8.5 --kill-gib 3.5 <", "run_bsm_read.py --kill-gib 3.5 <")
print("edit_c1 done")
