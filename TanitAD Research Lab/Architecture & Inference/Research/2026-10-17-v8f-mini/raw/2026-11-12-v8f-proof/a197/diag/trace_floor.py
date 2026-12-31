"""ADD197 c1 diagnosis: per logged row, the max relative difference over the LOSS keys (timing keys excluded) for three pairs:
unpatched replicate vs ADD194 DAG_s0 (the run-to-run floor), CTRL_DAG_s0_OFF vs ADD194, CTRL vs unpatched. argv: <dir>"""
import json, sys
d = sys.argv[1]
SKIP = {"step", "epoch", "sec", "lr", "p_gt"}
rd = lambda f: [json.loads(l) for l in open(f"{d}/{f}", encoding="utf-8") if l.strip()]
R, A, C = rd("repl_train_log.jsonl"), rd("a194_DAG_s0_train_log.jsonl"), rd("ctrl_train_log.jsonl")
n = min(len(R), len(A), len(C))


def mr(x, y):
    ks = [k for k in x if k in y and k not in SKIP and isinstance(x[k], (int, float)) and not isinstance(x[k], bool)]
    v = [(abs(x[k] - y[k]) / max(abs(x[k]), abs(y[k]), 1e-12), k) for k in ks if x[k] != y[k]]
    return max(v) if v else (0.0, "-")


out = []
for i in range(n):
    assert R[i]["step"] == A[i]["step"] == C[i]["step"]
    row = {"step": R[i]["step"]}
    for tag, (x, y) in {"unpatched_vs_ADD194": (R[i], A[i]), "CTRL_vs_ADD194": (C[i], A[i]), "CTRL_vs_unpatched": (C[i], R[i])}.items():
        m, k = mr(x, y); row[tag] = {"max_rel": m, "key": k}
    out.append(row)
    print(json.dumps(row))
# the full 60-row CTRL vs ADD194 trace (both runs finished 3000 steps)
full = [mr(C[i], A[i])[0] for i in range(min(len(C), len(A)))]
print("CTRL_vs_ADD194 over", len(full), "rows: max_rel at rows 0, 10, 30, 59:", [full[i] for i in (0, 10, 30, len(full) - 1)], "max", max(full))
ta, tc = A[-1], C[-1]
print("final row step", ta["step"], {k: (ta[k], tc[k]) for k in ("total", "ade", "fde", "goal") if k in ta})
json.dump({"rows": out, "ctrl_vs_a194_full_max_rel": full}, open(f"{d}/trace_floor.json", "w"), indent=1)
