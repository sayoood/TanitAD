#!/usr/bin/env python3
"""ship_b2.py -- DEV BOX. Pushes the small parts to box 2 (code, tree_a184 873 files, 8 inputs 2.5 GB, union manifest + meta) with sftp and verifies every file's sha256 ON box 2 (Get-FileHash). Resumable: files already
there with the right sha are skipped. Not run by the builder. Sources are READ ONLY. Usage: python -I ship_b2.py [--only code|tree|inputs|cache_meta]"""
import hashlib, json, os, subprocess, sys
V = "F:/TanitAD-scratch/v8proof"; HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), "/"); B = V + "/a185/b2port"
R = "/D:/tanitad/a185b2"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"]
M = "C:/Users/Admin/lever3/merged"
items = []   # (local, remote relative to R, sha256 or None)
def sh(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()
exp = json.load(open(HERE + "/expected_tree.json"))
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
if only in (None, "code"):
    for f in ["b2_a185_chain.py", "PROBES_B2PORT.json", "expected_tree.json", "link_corpus_b2.py"] + ["src_argv/" + x for x in os.listdir(HERE + "/src_argv")]:
        items.append((f"{HERE}/{f}", "code/" + f, None))
if only in (None, "tree"):
    for p, h in exp.items():
        items.append((f"{B}/tree_a184/{p}", "tree_a184/" + p, h))
if only in (None, "inputs"):
    for rel, loc in (("inputs/v9_labels_union.npz", M), ("inputs/lead_union.npz", M), ("inputs/speed_union.jsonl", M), ("inputs/join_union.npz", M), ("inputs/native_tracks_union.pt", M)):
        items.append((f"{loc}/{os.path.basename(rel)}", rel, None))
    items.append(("E:/Projects/TanitAD-artifacts/sfresh_inputs/inputs/p10/p10_prior.pt", "inputs/p10/p10_prior.pt", None))
    items.append((V + "/rhacc10k/inputs/RH_s0/ckpt_last.pt", "rh/RH_s0/ckpt_last.pt", None))
    items.append((V + "/actcons180/probe/PROBE180_U2_RH_s0.pt", "inputs/probe/PROBE180_U2_RH_s0.pt", None))
if only in (None, "cache_meta"):
    for f in ("manifest.jsonl", "meta.json"):
        items.append((f"E:/TanitAD-scratch/lever3/cache_union/train/{f}", "../cache_union/train/" + f, None))
def remote_shas(rels):
    ps = "foreach($r in @(" + ",".join("'" + r + "'" for r in rels) + ")){ $f='D:\\tanitad\\a185b2\\'+$r.Replace('/','\\'); if(Test-Path $f){ $r+' '+(Get-FileHash $f -Algorithm SHA256).Hash.ToLower() } else { $r+' MISSING' } }"
    o = subprocess.run(SSH + ["powershell -NoProfile -Command \"" + ps.replace('"', '\\"') + "\""], capture_output=True, text=True).stdout
    return {l.split()[0]: l.split()[1] for l in o.splitlines() if len(l.split()) == 2}
dirs = sorted({os.path.dirname(r) for _, r, _ in items if os.path.dirname(r)})
subprocess.run(SSH + ["cmd /c " + " & ".join(f'(if not exist "D:\\tanitad\\a185b2\\{d.replace("/", chr(92))}" mkdir "D:\\tanitad\\a185b2\\{d.replace("/", chr(92))}")' for d in dirs[:15])], check=True)
for i in range(0, len(dirs), 15):
    subprocess.run(SSH + ["cmd /c " + " & ".join(f'(if not exist "D:\\tanitad\\a185b2\\{d.replace("/", chr(92))}" mkdir "D:\\tanitad\\a185b2\\{d.replace("/", chr(92))}")' for d in dirs[i:i + 15])], check=True)
for i in range(0, len(items), 50):
    part = items[i:i + 50]
    have = remote_shas([r for _, r, _ in part])
    todo = [(l, r) for l, r, h in part if have.get(r) != (h or sh(l))]
    if todo:
        bf = f"{B}/ship_state_{i}.sftp"
        open(bf, "w").write("".join(f'put "{l}" "{R}/{r}"\n' for l, r in todo))
        rc = subprocess.run(["sftp", "-b", bf, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"], capture_output=True, text=True)
        if rc.returncode != 0:
            print("sftp rc", rc.returncode, rc.stderr[-300:]); sys.exit(2)
        have = remote_shas([r for _, r, _ in part])
    bad = [r for l, r, h in part if have.get(r) != (h or sh(l))]
    if bad:
        print("FAIL sha", bad[:3]); sys.exit(3)
    print(f"batch {i // 50} ok ({len(part)} files)", flush=True)
print("ZZ SHIP B2 OK", len(items), "files")
