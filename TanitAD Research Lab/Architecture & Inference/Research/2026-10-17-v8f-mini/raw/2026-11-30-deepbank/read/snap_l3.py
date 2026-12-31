"""snap_l3.py -- (path, size, mtime_ns) manifest of the lever 3 dumps this read touches in place (D3K, D9K, RH); run before and after a read, the two must be equal.  usage: python snap_l3.py OUT.json"""
import json, os, sys
R = "F:/TanitAD-scratch/rollhist/lever3/read"
roots = [f"{R}/out/t1/{d}" for d in sorted(os.listdir(R + "/out/t1")) if d.startswith(("I10D3K", "I10D9K"))] + [R + "/rh_dumps"]
m = {}
for r in roots:
    for dp, _, fs in os.walk(r):
        for f in fs:
            p = os.path.join(dp, f); st = os.stat(p); m[p.replace("\\", "/")] = [st.st_size, st.st_mtime_ns]
json.dump(m, open(sys.argv[1], "w")); print(len(m), "files")
