import os, sys, hashlib, json
def walk(root):
    out = {}
    for sub in ("stack", "taniteval"):
        for dp, dn, fn in os.walk(os.path.join(root, sub)):
            dn[:] = [d for d in dn if d not in ("__pycache__", ".pytest_cache")]
            for f in fn:
                p = os.path.join(dp, f)
                rel = os.path.relpath(p, root).replace("\\", "/")
                out[rel] = p
    return out
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
a, b = walk(sys.argv[1]), walk(sys.argv[2])
only_a = sorted(set(a) - set(b)); only_b = sorted(set(b) - set(a))
diff = sorted(k for k in set(a) & set(b) if sha(a[k]) != sha(b[k]))
print(json.dumps({"n_a": len(a), "n_b": len(b), "only_a": only_a[:40], "only_b": only_b[:40], "n_only_a": len(only_a), "n_only_b": len(only_b), "differ": diff}, indent=1))
