"""pure_logic_check2.py -- light check of the log / lever rules of bsm_read.py (ast-extracted) and of headfit.py's split helpers."""
import ast, json, math, os, sys, tempfile
sys.dont_write_bytecode = True
B = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr"
tree = ast.parse(open(B + "/bsm_read.py", encoding="utf-8").read())
ns = {"json": json, "math": math, "os": os, "BSM_W": 1.0, "BSM_K": "swap", "BSM_CODE": "own", "N_LOG_LINES": 60, "MIN_TF_LINES": 50}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ("_num", "along_sup_log_problems", "along_sup_lever_problems"):
        exec(compile(ast.Module([node], []), "bsm_read", "exec"), ns)
d = tempfile.mkdtemp(dir="F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/tmp")
f = d + "/log.jsonl"
wl = lambda rows: open(f, "w").write("".join(json.dumps(x) + "\n" for x in rows))
line = lambda i, tf: dict({"step": 50 * (i + 1), "ade": 3.0, "along_sup": 0.5, "along_sup_n": 20}, **({} if tf is None else {"along_sup_tf": tf}))
P = ns["along_sup_log_problems"]
wl([line(i, 5) for i in range(60)]); assert P(f) == [], P(f)
wl([line(i, 5 if i < 50 else 0) for i in range(60)]); assert P(f) == [], P(f)
wl([line(i, 5 if i < 49 else 0) for i in range(60)]); assert any("along_sup_tf" in x for x in P(f))
wl([line(i, None) for i in range(60)]); assert any("along_sup_tf" in x for x in P(f))
wl([line(i, "5" if i < 11 else 5) for i in range(60)]); assert any("along_sup_tf" in x for x in P(f))
wl([line(i, 5) for i in range(49)]); assert any("along_sup_tf" in x for x in P(f))
L = ns["along_sup_lever_problems"]
g = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}
s = d + "/s.json"
def lv(x): open(s, "w").write(json.dumps({"levers": {"along_sup": x}})); return L(s)
assert lv(g) == [] and lv(dict(g, along_sup_code="any")) and lv(dict(g, w_along_sup=4.0)) and lv({"w_along_sup": 1.0, "along_sup_windows": "swap"}) and L(d + "/none.json")
import numpy as np
sys.path.insert(0, B)
import headfit as H
r = np.array([[1., 2.], [3., 4.], [5., 6.]]); o = np.array([[1., 2.], [3., 9.], [5., 6.]])
assert H.own_row_mask(r, o).tolist() == [True, False, True]
y = np.array([1., -2., .5, 4., -1., 2.]); own = np.array([True] * 3 + [False] * 3); h = np.where(own, .5 * y, y)
sp = H.split_stats(h, y, own)
assert abs(sp["own_code_rows"]["g_fit"] - .5) < 1e-12 and abs(sp["teacher_forced_rows"]["g_fit"] - 1.) < 1e-12 and sp["split"]["n_own_code"] == 3
assert "not_fitted" in H.split_stats(h, y, np.array([True] + [False] * 5))["own_code_rows"]
import shutil
shutil.rmtree(d)
print("PURE LOGIC CHECK 2 OK")
