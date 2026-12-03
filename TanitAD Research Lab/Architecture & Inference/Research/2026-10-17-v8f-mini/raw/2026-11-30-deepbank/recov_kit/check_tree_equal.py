"""Check tree_recov vs tree_db: every file blob-equal except the 20 files changed 97fe0a56..4097a89e
(which must be blob-equal to 4097a89e), plus the recov_v1 edit set (listed in EDITED, if present)."""
import hashlib, os, subprocess, sys, json
GIT = ["git", "--git-dir", "C:/Users/Admin/tanitad-push/.git"]
A = "C:/Users/Admin/deepbank/tree_db"
B = "F:/TanitAD-scratch/rollhist/recov/tree_recov"
changed = [l.split()[1] for l in open("F:/TanitAD-scratch/rollhist/recov/changed_files.txt") if l.strip()]
edited = set()
p = "F:/TanitAD-scratch/rollhist/recov/EDITED.txt"
if os.path.exists(p):
    edited = {l.strip() for l in open(p) if l.strip()}

def blob(path):  # git blob sha without filters
    d = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()

def files(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in ("__pycache__", ".pytest_cache")]
        for f in fn:
            if f.endswith(".pyc"): continue
            full = os.path.join(dp, f); out[os.path.relpath(full, root).replace("\\", "/")] = full
    return out
fa, fb = files(A), files(B)
bad = []
for rel, full in fb.items():
    if rel in edited: continue
    if rel in changed:
        sha = subprocess.check_output(GIT + ["rev-parse", "4097a89e:" + rel]).decode().strip()
        if blob(full) != sha: bad.append(("not_4097a89e", rel))
    else:
        if rel not in fa: bad.append(("extra", rel))
        elif blob(full) != blob(fa[rel]): bad.append(("differs_from_tree_db", rel))
for rel in fa:
    if rel not in fb: bad.append(("missing", rel))
print(json.dumps({"n_files_recov": len(fb), "n_files_db": len(fa), "n_changed_from_commits": len(changed),
                  "n_edited_recov_v1": len(edited), "bad": bad}, indent=1))
sys.exit(1 if bad else 0)
