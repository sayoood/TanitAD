"""pure_logic_check.py -- exec only the pure name / table functions of bsm_read.py (ast-extracted, no numpy, no statepart import) and run the prereg's boundary cases: the light half of the proof while free commit is below the pytest gate."""
import ast, math, sys
sys.dont_write_bytecode = True
src = open("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_read.py", encoding="utf-8").read()
tree = ast.parse(src)
want = {"fresh_non_inferior", "name_of", "mask_name", "head_g_name", "meaning_of", "code_probe_problems", "_num"}
ns = {"math": math, "BAR": 1.0, "F_CARD": 0.248, "MASK_F": 0.248, "HEAD_READS": 0.10, "HEAD_FLAT": 0.06}
consts = {"VERDICT_KEYS", "CODE_PROBE_MIN_KEYS", "CODE_PROBE_ZERO_KEYS", "CODE_PROBE_TOL_KEYS", "CODE_PROBE_TRUE_KEYS", "CODE_PROBE_KEYS", "MEANING_TABLE", "MEANING_FOOTNOTES"}
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        exec(compile(ast.Module([node], []), "bsm_read", "exec"), ns)
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in consts for t in node.targets):
        exec(compile(ast.Module([node], []), "bsm_read", "exec"), ns)
D = lambda d, lo, hi, per: {"D": d, "ci95": [lo, hi], "per_seed_D": per}
n, m, h = ns["name_of"], ns["mask_name"], ns["head_g_name"]
up = lambda u: {"D": 0.0, "ci95": [-0.5, u], "per_seed_D": [0, 0]}
lo_d = D(-1.5, -2.0, -1.2, [-1.4, -1.6])
assert n(lo_d, True, DF=up(0.2479)) == "M-CLEARS" and n(lo_d, True, DF=up(0.248)) == "M-TRADES" and n(lo_d, False) == "BLOCKED"
assert n(D(-0.2, -0.5, 0.3, [-.1, -.3]), True) == "M-NO-EFFECT" and n(D(1.6, 1.2, 2.0, [1.5, 1.7]), True) == "M-RAISES" and n(D(-0.8, -1.6, 0.1, [-.8, -.8]), True) == "UNRESOLVED"
assert n(D(-1.5, -2.0, -1.0, [-1.4, -1.6]), True, DF=up(0)) == "UNRESOLVED" and n(D(-0.248, -2.0, -1.2, [-.1, -.3]), True, DF=up(0)) == "UNRESOLVED"
try:
    n(lo_d, True); raise SystemExit("missing DF did not raise")
except ValueError:
    pass
dm = lambda d, lo, hi, per: D(d, lo, hi, per)
helps = dm(-0.5, -0.9, -0.1, [-0.4, -0.6])
assert m(helps, up(0.2)) == "MASK-HELPS" and m(helps, up(0.248)) == "MASK-TRADES" and m(dm(-0.248, -0.5, -0.1, [-.2, -.3]), up(0)) == "MASK-HELPS"
assert m(dm(-0.2479, -0.9, -0.1, [-.2, -.3]), up(0)) == "UNRESOLVED" and m(dm(-0.5, -0.9, 0.0, [-.4, -.6]), up(0)) == "UNRESOLVED"
assert m(dm(0.0, -0.2, 0.2, [0, 0]), up(5)) == "MASK-NONE" and m(dm(0.0, -0.248, 0.1, [0, 0]), up(0)) == "UNRESOLVED"
assert m(dm(0.5, 0.1, 0.9, [.4, .6]), up(0)) == "MASK-HURTS" and m(dm(0.248, 0.1, 0.4, [.2, .3]), up(0)) == "MASK-HURTS" and m(dm(0.5, 0.1, 0.9, [.4, -.1]), up(0)) == "UNRESOLVED"
assert h([0.10, 0.10]) == "HEAD-READS" and h([0.0999, 0.2]) == "HEAD-PARTIAL" and h([0.0363, 0.032]) == "HEAD-FLAT" and h([0.06, 0.03]) == "HEAD-PARTIAL" and h([float("nan"), .1]) == "NOT-READ" and h([True, .2]) == "NOT-READ"
M, T = ns["meaning_of"], ns["MEANING_TABLE"]
r = [x["next"] for x in T]
assert M("M-CLEARS", "x", "y") == [r[0]] and M("M-TRADES") == [r[1]] and M("M-RAISES") == [r[4]] and M("BLOCKED", "-", "-") == [r[5]]
assert M("UNRESOLVED", "MASK-HELPS", "HEAD-READS") == [r[2]] and M("M-NO-EFFECT", "MASK-HELPS", "HEAD-FLAT") == [r[3]] and M("M-NO-EFFECT", "MASK-TRADES", "HEAD-READS") == [r[3]] and M("UNRESOLVED", "NOT-READ", "HEAD-READS") == [r[2], r[3]]
P, G = ns["code_probe_problems"], {"pass": True, "n_own_rows": 20, "n_label_rows": 18, "n_neither_rows": 0, "term_hand_abs_diff": 2e-8, "mask_is_own_or_unlabelled": True}
assert P({"along_sup_code_probe": G}) == [] and P({"probes": {"along_sup_code": G}}) == [] and P({}) and P(None) and P({"along_sup_code_probe": dict(G, n_own_rows=0)}) and P({"along_sup_code_probe": {"n_own_rows": 5}})
assert not P({"along_sup_code_probe": dict(G, term_hand_abs_diff=1e-6)}) and P({"along_sup_code_probe": dict(G, term_hand_abs_diff=1.1e-6)}) and P({"along_sup_code_probe": dict(G, **{"pass": "yes"})})
print("PURE LOGIC CHECK OK")
