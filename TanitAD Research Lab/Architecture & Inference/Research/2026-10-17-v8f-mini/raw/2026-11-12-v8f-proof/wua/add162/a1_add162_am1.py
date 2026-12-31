"""a1_add162_am1.py -- card ADD162 Amendment 1, arm U60-T2: a1_add162.py UNEDITED with the U60 work folder pointed at u60r2 (labels unchanged) and the
card written to RESULT_ADD162_AM1.json. Run under OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=2 (row 221's setting).
  python -I a1_add162_am1.py {a1,perm,card} [--arm u60 --seed K --target lead_gap]
"""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add162")
import a1_add162 as M  # noqa: E402

M.ARMS["u60"] = (f"{M.W}/u60r2", f"{M.W}/ext", f"{M.W}/u60/labels/WUA_LABELS.npz")
M.OUT = f"{M.W}/add162/RESULT_ADD162_AM1.json"
if __name__ == "__main__":
    sys.exit(M.main() or 0)
