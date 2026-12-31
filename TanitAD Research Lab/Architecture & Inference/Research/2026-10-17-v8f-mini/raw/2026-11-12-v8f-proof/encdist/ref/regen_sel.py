"""Regenerates ADD173 stage 2's S2_SEL.npz (the MID 292 / FAR 50 clip lists) with build173_s2.py unedited; only its OUT global is re-pointed."""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add173/s2")
import build173_s2 as B
B.OUT = "F:/TanitAD-scratch/v8proof/encdist/ref"
rc = B.main()
print("RC", rc)
