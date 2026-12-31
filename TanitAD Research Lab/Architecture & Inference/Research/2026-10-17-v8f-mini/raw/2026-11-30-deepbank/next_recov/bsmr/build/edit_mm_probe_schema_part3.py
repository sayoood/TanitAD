"""MM edit (2026-12-19), part 3 of edit_mm_probe_schema.py (parts 1-2 applied): four mutants on the rewritten code-probe check. The mutant
table ends with a CRLF line, so the insertion matches CRLF. Backup run_bsm_read_mutants.py.before_mm_probe_schema."""
import shutil

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/run_bsm_read_mutants.py"
NEW_MUT = '''    "M126_code_probe_tol_rule_dropped": (R, '    tol_ok = _num(p["tol"]) and 0.0 < p["tol"] <= CODE_PROBE_TOL_MAX\\n', '    tol_ok = True\\n'),
    "M127_code_probe_p_gt_rule_dropped": (R, '    if not (_num(p["p_gt"]) and p["p_gt"] == CODE_PROBE_P_GT):', '    if False:'),
    "M128_code_probe_missing_keys_pass": (R, '    if missing:\\n        return [f"along_sup_code probe: keys', '    if False:\\n        return [f"along_sup_code probe: keys'),
    "M129_code_probe_one_row_kind_enough": (R, '    for k in ("n_labelled", "n_own_rows", "n_label_rows"):\\n', '    for k in ("n_labelled", "n_own_rows"):\\n'),
}
'''
s = open(P, "rb").read().decode("utf-8")
END = "\r\n}\r\n"
assert s.count(END) == 1, s.count(END)
shutil.copyfile(P, P + ".before_mm_probe_schema")
s = s.replace(END, "\r\n" + NEW_MUT.replace("\n", "\r\n"), 1)
open(P, "wb").write(s.encode("utf-8"))
print("run_bsm_read_mutants.py ok")
