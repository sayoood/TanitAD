"""tree_check.py <tree_root> <manifest> : every file under <tree_root>/stack and <tree_root>/taniteval must equal the git blob in <manifest>
(`git ls-tree -r <commit> -- stack taniteval` output). Prints MISMATCH / MISSING / EXTRA lines and a summary; rc 0 only on 0/0/0.
(The D1 read's script, e3/d1read/code/tree_check.py, with a main guard so the lander's import probe can import it.)"""
import hashlib
import os
import sys


def main(root, man):
    exp = {}
    with open(man, encoding="utf-8") as f:
        for line in f:
            meta, path = line.rstrip("\n").split("\t", 1)
            mode, typ, sha = meta.split()
            if typ == "blob":
                exp[path] = sha
    got = {}
    for top in ("stack", "taniteval"):
        for dp, dn, fn in os.walk(os.path.join(root, top)):
            for n in fn:
                p = os.path.join(dp, n)
                rel = os.path.relpath(p, root).replace(os.sep, "/")
                d = open(p, "rb").read()
                got[rel] = hashlib.sha1(b"blob %d\0" % len(d) + d).hexdigest()
    mis = sorted(k for k in exp if k in got and got[k] != exp[k])
    miss = sorted(k for k in exp if k not in got)
    extra = sorted(k for k in got if k not in exp)
    for k in mis:
        print("MISMATCH", k)
    for k in miss:
        print("MISSING", k)
    for k in extra[:50]:
        print("EXTRA", k)
    print(f"ZZTREECHECK expected={len(exp)} files={len(got)} mismatch={len(mis)} missing={len(miss)} extra={len(extra)}")
    return 0 if not (mis or miss or extra) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
