import hashlib, json, os
D = "F:/TanitAD-scratch/rollhist/deepbank"
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
rel = ["stack/scripts/v8f_mini_train.py", "stack/tests/test_v8f_along_sup.py", "stack/tanitad/models/v8f_mini.py", "stack/tests/test_v8f_along_head.py", "stack/tanitad/data/v8f_dagger.py"]
out = {"note": "sha256 before = tree_l2b (read only, never touched), after = tree_bs. Changed files: the trainer (patched by next_recov/bs/apply_patch_bs.py) and the new test file. The others are listed as unchanged controls.", "files": []}
for r in rel:
    b, a = sha(f"{D}/tree_l2b/{r}"), sha(f"{D}/tree_bs/{r}")
    out["files"].append({"path": r, "before": b, "after": a, "changed": b != a})
# every file of the two stacks: which differ
import glob
l2 = {os.path.relpath(p, f"{D}/tree_l2b/stack"): p for p in glob.glob(f"{D}/tree_l2b/stack/**/*", recursive=True) if os.path.isfile(p) and "__pycache__" not in p}
bs = {os.path.relpath(p, f"{D}/tree_bs/stack"): p for p in glob.glob(f"{D}/tree_bs/stack/**/*", recursive=True) if os.path.isfile(p) and "__pycache__" not in p and ".pytest_cache" not in p}
out["n_files_l2b"], out["n_files_bs"] = len(l2), len(bs)
out["only_in_bs"] = sorted(set(bs) - set(l2))
out["only_in_l2b"] = sorted(set(l2) - set(bs))
out["differing"] = sorted(k for k in set(l2) & set(bs) if sha(l2[k]) != sha(bs[k]))
json.dump(out, open(f"{D}/next_recov/bs/TREE_BS_DIFF.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
