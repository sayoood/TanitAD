"""plan_moved.py <control bridge dir> <arm bridge dir> <out.json> -- on SMOKE20: same inputs per token, and the arm's plan is NOT the control's (the trained `gen` copy is really used)."""
import json
import math
import sys


def load(p):
    return {json.loads(x)["token"]: json.loads(x) for x in open(p, encoding="utf-8") if x.strip()}


def flat(x):
    return [float(v) for y in x for v in flat(y)] if isinstance(x, list) else [float(x)]


out, ok = {}, True
for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
    a, b = load(f"{sys.argv[1]}/rows_{arm}.jsonl"), load(f"{sys.argv[2]}/rows_{arm}.jsonl")
    same_tok = set(a) == set(b) and len(a) == 20
    same_in = all(a[t][k] == b[t][k] for t in a for k in ("frame_sha16", "v0", "nav", "r8_nav", "vmax", "declared_values")) if same_tok else False
    d = [max(abs(x - y) for x, y in zip(flat(a[t]["poses"]), flat(b[t]["poses"]))) for t in a] if same_tok else []
    moved = sum(x > 1e-3 for x in d)
    out[arm] = {"same_tokens": same_tok, "same_inputs": same_in, "n_plan_moved_gt_1mm": moved, "max_abs_m": max(d) if d else None, "median_abs_m": sorted(d)[len(d) // 2] if d else None}
    ok = ok and same_tok and same_in and moved >= 10 and all(math.isfinite(x) and x < 30 for x in d)
out["verdict"] = "PASS" if ok else "FAIL"
json.dump(out, open(sys.argv[3], "w"), indent=1)
print("QQMOVED", json.dumps(out))
