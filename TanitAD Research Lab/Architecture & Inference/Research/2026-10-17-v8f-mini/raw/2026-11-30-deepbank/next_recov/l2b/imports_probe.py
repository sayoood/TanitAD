import sys, os, json, hashlib, importlib.util
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
TREE = "F:/TanitAD-scratch/rollhist/read/tree"
NEW = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
BUILD = "F:/TanitAD-scratch/rollhist/lever3/read/inputs/build"
for p in (TREE + "/stack", TREE + "/taniteval", BUILD):
    sys.path.insert(0, p)
os.environ["DISTRULE_DIR"] = BUILD
spec = importlib.util.spec_from_file_location("v8f_t1_eval", TREE + "/stack/scripts/v8f_t1_eval.py")
m = importlib.util.module_from_spec(spec); sys.modules["v8f_t1_eval"] = m; spec.loader.exec_module(m)
import v8f_t1_eval_rule_mix  # noqa
import qcal_map  # noqa
import tok_reader  # noqa
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
rows = []
for name, mod in sorted(sys.modules.items()):
    f = getattr(mod, "__file__", None)
    if not f: continue
    f = f.replace("\\", "/")
    if f.startswith(TREE + "/"):
        rel = f[len(TREE) + 1:]
        o = NEW + "/" + rel
        rows.append({"module": name, "rel": rel, "equal_in_tree_l2b": os.path.isfile(o) and sha(o) == sha(f)})
print(json.dumps({"n_tree_modules_loaded": len(rows), "not_equal": [r for r in rows if not r["equal_in_tree_l2b"]], "dagger_or_recovery_loaded": [r["rel"] for r in rows if "dagger" in r["rel"] or "recovery" in r["rel"]], "all": [r["rel"] for r in rows]}, indent=1))
