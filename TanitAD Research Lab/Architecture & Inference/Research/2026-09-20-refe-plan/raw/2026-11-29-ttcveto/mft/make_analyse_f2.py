"""MM 2026-11-29 gate F2: ttc_analyse_f2.py = the landed ttc_analyse.py with the MF-T variants d0m / a0m added to VARN and to the
decomposition's flagged_by list. Nothing else changes (same estimator, controls 1-5, rankings, pick rule)."""
S = "E:/Projects/TanitAD-artifacts/ttcveto/ttc_analyse.py"
D = "E:/Projects/TanitAD-artifacts/ttcveto/mft/ttc_analyse_f2.py"
s = open(S, encoding="utf-8").read()
a = '        "a0": "a0: agents ANNOTATED in the t0 frame (cache phantoms excluded), constant-velocity forecast"}'
assert s.count(a) == 1
s = s.replace(a, '        "a0": "a0: agents ANNOTATED in the t0 frame (cache phantoms excluded), constant-velocity forecast",\n'
                 '        "d0m": "d0m: as d0, MAP-FREE checker (every map-derived NC / TTC term = True)",\n'
                 '        "a0m": "a0m: as a0, MAP-FREE checker (every map-derived NC / TTC term = True)"}')
b = '    for v in ("d", "a", "b", "d0", "a0"): d["flagged_by_" + v] = int((mm_ & flag_v[v]).sum())'
assert s.count(b) == 1
s = s.replace(b, '    for v in ("d", "a", "b", "d0", "a0", "d0m", "a0m"): d["flagged_by_" + v] = int((mm_ & flag_v[v]).sum())')
compile(s, D, "exec")
open(D, "w", encoding="utf-8", newline="").write(s)
print("wrote", D)
