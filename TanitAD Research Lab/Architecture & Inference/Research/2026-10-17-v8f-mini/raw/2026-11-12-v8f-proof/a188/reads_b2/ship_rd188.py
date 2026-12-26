#!/usr/bin/env python3
"""ship_rd188.py -- dev box: send the reads kit to box 2 (D:/tanitad/rd188) as tar streams over ssh, then SHA_KIT.json with the sha256 of every file; b2_reads_job.py checks all of them before it starts. Nothing on the dev box is written except SHA_KIT.json beside this file."""
import hashlib, json, os, subprocess, tarfile
V = "F:/TanitAD-scratch/v8proof"; H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/"); HOST = "tanitad-box2"; R = "D:/tanitad/rd188"; FV = "F/TanitAD-scratch/v8proof/"; SP = "C:/Users/Admin/venvs/tanitad/Lib/site-packages/"
items = []
def tree(src, dst, ok=None):
    for r, ds, fs in os.walk(src):
        ds[:] = sorted(d for d in ds if d not in ("__pycache__", ".git", "tests"))
        for f in sorted(fs):
            p = os.path.join(r, f).replace("\\", "/")
            if not f.endswith(".pyc") and (ok is None or f.endswith(ok)): items.append((p, dst + p[len(src):].lstrip("/")))
for f in sorted(x for x in os.listdir(f"{V}/wua") if x.endswith(".py")): items.append((f"{V}/wua/{f}", FV + "wua/" + f))
tree(f"{V}/rhacc10k/tree/stack/tanitad", FV + "rhacc10k/tree/stack/tanitad/"); tree(f"{V}/a185/b2port/tree_a184/stack/tanitad", FV + "a185/b2port/tree_a184/stack/tanitad/")
for d in ("anticopy/read", "anticopy/b2/read"): tree(f"{V}/{d}", FV + d + "/", (".py", ".sha256"))
items.append((f"{V}/anticopy/read2/perclip_a188.py", FV + "anticopy/read2/perclip_a188.py")); items.append((f"{V}/a189/code/reader_a189.py", FV + "a189/code/reader_a189.py"))
for f in ("REAL_CTLR_A189.json", "REAL_CTLR_A189_WIDEALPHA.json", "STATES_CTLr_s0.npz", "STATES_CTLr_s1.npz"): items.append((f"{V}/a189/out/{f}", "out/a189/" + f))
for r in ("INT_s0", "INT_s1", "CTLr_s0", "CTLr_s1"): tree(f"C:/Users/Admin/v8proof_reads_a176/exports/{r}", f"exports/{r}/", None if r.startswith("INT") else ".json")
for p in ("sklearn", "joblib", "narwhals"): tree(SP + p, f"sk/{p}/")
items.append((SP + "threadpoolctl.py", "sk/threadpoolctl.py")); tree(SP + "scikit_learn-1.9.0.dist-info", "sk/scikit_learn-1.9.0.dist-info/")
items.append(("C:/Users/Admin/wua_work/labels/WUA_LABELS.npz", "WUA_LABELS.npz"))
items.append(("C:/Users/Admin/v8proof_reads_a188/anticopy/A188_C0R1Bb_s0/ext/WUA_RH_s9056.npz", "dev/WUA_RH_s9056.npz"))
tree("C:/Users/Admin/v8proof_a189/tokens_E1_s0", "tokens_E1_s0/")
for f in ("runwith.py", "b2_reads_job.py"): items.append((f"{H}/{f}", f))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
assert len({d for _, d in items}) == len(items)
tab = {d: sha(s) for s, d in items}; json.dump(tab, open(f"{H}/SHA_KIT.json", "w"), indent=0); items.append((f"{H}/SHA_KIT.json", "SHA_KIT.json"))
print(len(items), "files", round(sum(os.path.getsize(s) for s, _ in items) / 1e9, 2), "GB", flush=True)
W = R.replace("/", "\\")
subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, f"if not exist {W} mkdir {W}"], stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
p = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", HOST, f"tar -xf - -C {W}"], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
with tarfile.open(fileobj=p.stdin, mode="w|", format=tarfile.PAX_FORMAT) as t:
    for s, d in items: t.add(s, arcname=d, recursive=False)
p.stdin.close(); print("ZZ SHIP rc", p.wait())
