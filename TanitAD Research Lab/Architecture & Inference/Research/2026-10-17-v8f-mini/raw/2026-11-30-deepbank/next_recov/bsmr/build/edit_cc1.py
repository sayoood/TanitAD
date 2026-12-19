"""edit_cc1.py -- bsm_codecarry.py: the exit code follows the OWN condition's controls (P0, C0, C1, C2); C3 (the label conditions' control, wrong premise: codecarry/C3_DIAG.md) is recorded as codecarry_read computes it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_codecarry.py"
ed.sub(P, '    res["controls_all_pass"] = ok\n', '    res["controls_all_pass"] = ok\n    res["controls_own_pass"] = bool(res["controls"]["P0"] and all(res["controls"][a][c] for a in arms for c in ("C0", "C1", "C2")))\n')
ed.sub(P, 'print(json.dumps({"controls_all_pass": res["controls_all_pass"],', 'print(json.dumps({"controls_own_pass": res["controls_own_pass"], "controls_all_pass": res["controls_all_pass"],')
ed.sub(P, '    return 0 if res["controls_all_pass"] else 2\n', '    return 0 if res["controls_own_pass"] else 2\n')
print("edit_cc1 done")
