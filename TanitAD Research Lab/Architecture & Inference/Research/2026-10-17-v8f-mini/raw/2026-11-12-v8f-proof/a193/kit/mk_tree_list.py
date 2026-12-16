"""mk_tree_list.py MANIFEST OUT -- the path list of the ADD193 box-2 tree: the 69 members of stopperc's tree_manifest.json (commit 3e264bbf) plus the code folders
stack/tanitad, stack/scripts, taniteval/taniteval, taniteval/tools, taniteval/adapters at the same commit (taniteval/tools/t1_eval.py is what the stopperc tree lacks)."""
import json, subprocess, sys

m = json.load(open(sys.argv[1]))
assert m["commit"].startswith("3e264bbf")
names = subprocess.run(["git", "-C", "C:/Users/Admin/tanitad-push", "ls-tree", "-r", "-l", "--full-tree", m["commit"]], capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
keep, size = [], 0
for ln in names:
    meta, path = ln.split("\t", 1)
    sz = int(meta.split()[3])
    if path.startswith(("stack/tanitad/", "stack/scripts/", "taniteval/taniteval/", "taniteval/tools/", "taniteval/adapters/")) or path in m["members"]:
        keep.append(path); size += sz
missing = [p for p in m["members"] if p not in keep]
assert not missing, missing[:3]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(keep) + "\n")
print(len(keep), "paths", round(size / 1e6, 1), "MB")
