"""MM check: the V1 kit's select_train300 (extracted by AST from r9_pr_v1.py, no torch import) on the REAL train4572 pool must give aed6d0dc28d8.
Prints counts and digests only (no clip ids)."""
import ast, hashlib, json, sys
import numpy as np

SRC = "C:/Users/Admin/v1kit_work/tree/stack/ops/r9e3_read/r9_pr_v1.py"
tree = ast.parse(open(SRC, encoding="utf-8").read())
fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("select_train300", "sha12_of")]
assert len(fns) == 2, [f.name for f in fns]
ns = {"hashlib": hashlib, "N_TRAIN": 300}
def _fail(msg, rc=2):
    raise SystemExit(f"FAIL {msg}")
ns["_fail"] = _fail
exec(compile(ast.Module(body=fns, type_ignores=[]), SRC, "exec"), ns)

e12 = set(map(str, np.load("E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz")["clip__sha12"].tolist()))
allk = list(json.load(open("E:/refcv8_eval_kit/data/refcv8_train4572_eval139_extrinsics.json")).keys())
h12 = lambda c: hashlib.sha256(c.encode()).hexdigest()[:12]
train = [c for c in allk if h12(c) not in e12]
evalc = [c for c in allk if h12(c) in e12]
sel = ns["select_train300"](train)
print("pool", len(train), "eval", len(evalc), "picked", len(sel["ids"]), "overlap_with_eval", len(set(sel["ids"]) & set(evalc)))
print("list_digest12", sel["list_digest12"], "expected aed6d0dc28d8", "MATCH" if sel["list_digest12"] == "aed6d0dc28d8" else "MISMATCH")
print("beside: sha12_list_digest12", sel["sha12_list_digest12"], "sorted", sel["list_digest12_sorted"])
# mutation: the old (sha12-list) definition must NOT reproduce the expected digest
print("control: old definition matches?", sel["sha12_list_digest12"] == "aed6d0dc28d8")
sys.exit(0 if sel["list_digest12"] == "aed6d0dc28d8" else 1)
