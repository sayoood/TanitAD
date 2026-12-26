import os, hashlib, json, sys
A, B = "C:/Users/Admin/deepbank/tree_recov", "F:/TanitAD-scratch/rollhist/deepbank/tree_recov_f"
def walk(r):
    o = {}
    for dp, dn, fn in os.walk(r):
        for f in fn:
            p = os.path.join(dp, f)
            o[os.path.relpath(p, r).replace("\\", "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return o
a, b = walk(A), walk(B)
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
rec = {"src": A, "copy": B, "n_src": len(a), "n_copy": len(b), "n_diff": len(diff), "diff": diff[:20], "equal": not diff}
os.makedirs("F:/TanitAD-scratch/rollhist/deepbank/kit10/records", exist_ok=True)
json.dump(rec, open("F:/TanitAD-scratch/rollhist/deepbank/kit10/records/tree_recov_f_copy.json", "w"), indent=1)
print(rec)
sys.exit(0 if rec["equal"] else 1)
