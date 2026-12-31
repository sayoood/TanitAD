"""Writes tree_d1_MANIFEST.sha256 (sha256  relpath, sorted, no __pycache__, no COPY_VERIFY_D1.json) by hashing every file of tree_d1."""
import hashlib, os, sys
R = "F:/TanitAD-scratch/v8proof/anticopy/b2/tree_d1"
out = []
for r, d, fs in os.walk(R):
    d[:] = [x for x in d if x != "__pycache__"]
    for f in fs:
        rel = os.path.relpath(os.path.join(r, f), R).replace("\\", "/")
        if rel == "COPY_VERIFY_D1.json":
            continue
        h = hashlib.sha256(open(os.path.join(r, f), "rb").read()).hexdigest()
        out.append(f"{h}  ./{rel}")
out.sort(key=lambda s: s.split("  ", 1)[1])
open("F:/TanitAD-scratch/v8proof/anticopy/b2/tree_d1_MANIFEST.sha256", "w", newline="\n").write("\n".join(out) + "\n")
print(len(out))
