#!/usr/bin/env python3
"""ship_a189.py -- DEV BOX. Pushes ONLY the two box-2 code files of ADD189 (a189_eval_reencode.py, b2_a189_job.py) to D:/tanitad/a189/code with sftp and verifies every file's sha256 ON box 2 (Get-FileHash).
Resumable: files already there with the right sha are skipped. NOT run by the builder. Nothing else is shipped: the LoRA weights, the v2ep frames, the source cache, the venv and the encdist code are
already on box 2 and are only read. Usage: python -I ship_a189.py [--list | --dry]   (prints the plan and the local sha256, touches nothing, needs no ssh)"""
import hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), "/")
R = "/D:/tanitad/a189"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"]
FILES = ["box2/a189_eval_reencode.py", "box2/b2_a189_job.py"]


def sh(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def dest(f):
    return "code/" + os.path.basename(f)


def remote_shas(rels):
    ps = "foreach($r in @(" + ",".join("'" + r + "'" for r in rels) + ")){ $f='D:\\tanitad\\a189\\'+$r.Replace('/','\\'); if(Test-Path $f){ $r+' '+(Get-FileHash $f -Algorithm SHA256).Hash.ToLower() } else { $r+' MISSING' } }"
    o = subprocess.run(SSH + ["powershell -NoProfile -Command \"" + ps.replace('"', '\\"') + "\""], capture_output=True, text=True, encoding="utf-8").stdout
    return {l.split()[0]: l.split()[1] for l in o.splitlines() if len(l.split()) == 2}


def main():
    its = [(f"{HERE}/{f}", dest(f)) for f in FILES]
    for l, _ in its:
        if not os.path.isfile(l):
            print("missing source", l); return 2
    if "--list" in sys.argv or "--dry" in sys.argv:
        print(json.dumps({r: sh(l) for l, r in its}, indent=1)); return 0
    subprocess.run(SSH + ["powershell -NoProfile -Command \"New-Item -ItemType Directory -Force D:\\tanitad\\a189\\code | Out-Null; New-Item -ItemType Directory -Force D:\\tanitad\\a189\\out | Out-Null\""], check=True)
    have = remote_shas([r for _, r in its])
    todo = [(l, r) for l, r in its if have.get(r) != sh(l)]
    if todo:
        bf = HERE + "/ship_a189_state.sftp"
        open(bf, "w", encoding="utf-8", newline="\n").write("".join(f'put "{l}" "{R}/{r}"\n' for l, r in todo))
        rc = subprocess.run(["sftp", "-b", bf, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"], capture_output=True, text=True, encoding="utf-8")
        if rc.returncode != 0:
            print("sftp rc", rc.returncode, rc.stderr[-300:]); return 2
        have = remote_shas([r for _, r in its])
    bad = [r for l, r in its if have.get(r) != sh(l)]
    if bad:
        print("FAIL sha", bad[:3]); return 3
    print("ZZ SHIP A189 OK", len(its), "files"); return 0


if __name__ == "__main__":
    sys.exit(main())
