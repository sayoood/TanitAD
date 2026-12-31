#!/usr/bin/env python3
"""ship_a188.py -- DEV BOX. Pushes ONLY the code files and PINS_A188.json of the ADD188 chain to box 2 (D:/tanitad/a188/code) with sftp and verifies every file's sha256 ON box 2 (Get-FileHash). Resumable: files already there with the
right sha are skipped. NOT run by the builder. Sources are READ ONLY. Nothing else is shipped: the tree, the inputs, the probe and the cache are ADD185's, reused in place on box 2. Usage: python -I ship_a188.py [--list | --dry]   (--list / --dry print the plan and the local sha256 of every file, touch nothing, need no ssh)"""
import hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), "/")
R = "/D:/tanitad/a188"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"]
FILES = ["b2_a188_chain.py", "PINS_A188.json", "expected_tree.json", "src_argv/C0R0Bb_s0.argv.json", "src_argv/C0R0Bc_s0.argv.json", "src_argv/SRC_ARGV_SHA.json"]


def sh(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def items():
    return [(f"{HERE}/{f}", "code/" + f) for f in FILES]


def remote_shas(rels):
    ps = "foreach($r in @(" + ",".join("'" + r + "'" for r in rels) + ")){ $f='D:\\tanitad\\a188\\'+$r.Replace('/','\\'); if(Test-Path $f){ $r+' '+(Get-FileHash $f -Algorithm SHA256).Hash.ToLower() } else { $r+' MISSING' } }"
    o = subprocess.run(SSH + ["powershell -NoProfile -Command \"" + ps.replace('"', '\\"') + "\""], capture_output=True, text=True, encoding="utf-8").stdout
    return {l.split()[0]: l.split()[1] for l in o.splitlines() if len(l.split()) == 2}


def main():
    its = items()
    for l, _ in its:
        if not os.path.isfile(l):
            print("missing source", l)
            return 2
    if "--list" in sys.argv or "--dry" in sys.argv:
        print(json.dumps({r: sh(l) for l, r in its}, indent=1))
        return 0
    dirs = sorted({os.path.dirname(r) for _, r in its})
    subprocess.run(SSH + ["powershell -NoProfile -Command \"" + ";".join(f"New-Item -ItemType Directory -Force D:\\tanitad\\a188\\{d.replace('/', chr(92))} | Out-Null" for d in dirs) + "\""], check=True)
    have = remote_shas([r for _, r in its])
    todo = [(l, r) for l, r in its if have.get(r) != sh(l)]
    if todo:
        bf = HERE + "/ship_a188_state.sftp"
        open(bf, "w").write("".join(f'put "{l}" "{R}/{r}"\n' for l, r in todo))
        rc = subprocess.run(["sftp", "-b", bf, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"], capture_output=True, text=True, encoding="utf-8")
        if rc.returncode != 0:
            print("sftp rc", rc.returncode, rc.stderr[-300:])
            return 2
        have = remote_shas([r for _, r in its])
    bad = [r for l, r in its if have.get(r) != sh(l)]
    if bad:
        print("FAIL sha", bad[:3])
        return 3
    print("ZZ SHIP A188 OK", len(its), "files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
