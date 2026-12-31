#!/usr/bin/env python3
"""runwith.py SCRIPT ARGS... -- box 2: run one unedited reader script. Adds the side folder with scikit-learn (same version as the dev box) and points the label table (wua_a1.LAB, a C: path on the dev box) at RD_LAB. Nothing else changes."""
import os, runpy, sys
sys.dont_write_bytecode = True
sys.path.append(os.environ["RD_SK"])
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
import wua_a1 as A1
A1.LAB = os.environ["RD_LAB"]
assert os.path.isfile(A1.LAB), A1.LAB
import wua_extract as WX
WX.CACHE = os.environ["RD_CACHE"]  # same files as the dev box cache (manifest and meta sha256 equal)
assert os.path.isdir(WX.CACHE + "/eval/clips"), WX.CACHE
import sklearn
assert sklearn.__version__ == "1.9.0", sklearn.__version__
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
