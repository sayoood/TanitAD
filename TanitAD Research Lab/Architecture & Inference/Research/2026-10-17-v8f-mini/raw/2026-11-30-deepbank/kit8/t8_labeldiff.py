#!/usr/bin/env python3
"""t8_labeldiff.py -- task 1: speed_v1 labeller, cf27dbb7 (RL's code: blobs == RECLAB3 CHANGED_FILES sha256) vs tree_recov, per top-level def/class-method/constant (AST, CPU).
Writes kit8/LABELDIFF.json and prints a table."""
import ast, json, subprocess, sys, hashlib
GIT = ["git", "--git-dir", "C:/Users/Admin/tanitad-push/.git"]
TREE = "C:/Users/Admin/deepbank/tree_recov/stack/"
FILES = ["tanitad/data/v8f_recovery.py", "tanitad/data/v8f_dagger.py"]

def units(src):
    t = ast.parse(src); out = {}
    def seg(n): return ast.get_source_segment(src, n)
    for n in t.body:
        if isinstance(n, (ast.FunctionDef,)):
            out["def " + n.name] = (n.lineno, ast.dump(n, include_attributes=False))
        elif isinstance(n, ast.ClassDef):
            out["class " + n.name + " (header)"] = (n.lineno, "")
            for m in n.body:
                if isinstance(m, ast.FunctionDef):
                    out[f"def {n.name}.{m.name}"] = (m.lineno, ast.dump(m, include_attributes=False))
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            tg = n.targets[0] if isinstance(n, ast.Assign) else n.target
            nm = ast.unparse(tg)
            out["const " + nm] = (n.lineno, ast.dump(n, include_attributes=False))
    return out

res = {}
for f in FILES:
    a = subprocess.run(GIT + ["show", "cf27dbb7:stack/" + f], capture_output=True).stdout.decode("utf-8")
    b = open(TREE + f, encoding="utf-8").read()
    ua, ub = units(a), units(b)
    rows = []
    for k in sorted(set(ua) | set(ub), key=lambda k: (ua.get(k) or ub.get(k))[0]):
        if k not in ua: s = "ONLY_IN_RECOV"
        elif k not in ub: s = "ONLY_IN_RL"
        else: s = "same" if ua[k][1] == ub[k][1] else "DIFF"
        rows.append((k, s, ua.get(k, (0,))[0], ub.get(k, (0,))[0]))
    res[f] = rows
    print("==", f)
    for r in rows:
        if r[1] != "same": print(f"  {r[1]:14s} {r[0]}  (rl:{r[2]} recov:{r[3]})")
    print("  same:", sum(r[1] == "same" for r in rows), "of", len(rows))
json.dump(res, open("LABELDIFF.json", "w"), indent=1)
