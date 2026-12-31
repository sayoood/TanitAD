#!/usr/bin/env python3
"""ship_a191.py -- DEV BOX. Pushes the ADD191 kit to box 2 with sftp and verifies every file's sha256 ON box 2 (Get-FileHash): five code files and the banked tick-0 plans into D:/tanitad/a191/code, three job .cmd
files into D:/tanitad/jobs. Nothing else is shipped (the model tree, the pins, the cache and the four checkpoints are read where they already are). Resumable: files with the right sha are skipped.
Usage: python -I ship_a191.py [--list]  (prints the plan and the local sha256, touches nothing, needs no ssh). No address, port or host id in this file."""
import hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), "/")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"]
ITEMS = [(f"{HERE}/{n}", f"a191/code/{n}") for n in ("reader_a191.py", "feat_a191.py", "dump_a191.py", "BANKED_PLANS_A191.npz")] + [(f"{HERE}/box2/b2_a191_job.py", "a191/code/b2_a191_job.py")] + \
        [(f"{HERE}/box2/a191_{n}.cmd", f"jobs/a191_{n}.cmd") for n in ("run", "rehearse", "detect")]


def sh(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def remote_shas(rels):
    ps = "foreach($r in @(" + ",".join("'" + r + "'" for r in rels) + ")){ $f='D:\\tanitad\\'+$r.Replace('/','\\'); if(Test-Path $f){ $r+' '+(Get-FileHash $f -Algorithm SHA256).Hash.ToLower() } else { $r+' MISSING' } }"
    o = subprocess.run(SSH + ["powershell -NoProfile -Command \"" + ps.replace('"', '\\"') + "\""], capture_output=True, text=True, encoding="utf-8").stdout
    return {l.split()[0]: l.split()[1] for l in o.splitlines() if len(l.split()) == 2}


def main():
    for l, _ in ITEMS:
        if not os.path.isfile(l):
            print("missing source", l); return 2
    if "--list" in sys.argv or "--dry" in sys.argv:
        print(json.dumps({r: sh(l) for l, r in ITEMS}, indent=1)); return 0
    subprocess.run(SSH + ["powershell -NoProfile -Command \"foreach($d in 'a191\\code','a191\\run','a191\\rehearse','a191\\detect','jobs'){ New-Item -ItemType Directory -Force ('D:\\tanitad\\'+$d) | Out-Null }\""], check=True)
    have = remote_shas([r for _, r in ITEMS])
    todo = [(l, r) for l, r in ITEMS if have.get(r) != sh(l)]
    if todo:
        bf = HERE + "/ship_a191_state.sftp"
        open(bf, "w", encoding="utf-8", newline="\n").write("".join(f'put "{l}" "/D:/tanitad/{r}"\n' for l, r in todo))
        rc = subprocess.run(["sftp", "-b", bf, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"], capture_output=True, text=True, encoding="utf-8")
        if rc.returncode != 0:
            print("sftp rc", rc.returncode, rc.stderr[-300:]); return 2
        have = remote_shas([r for _, r in ITEMS])
    bad = [r for l, r in ITEMS if have.get(r) != sh(l)]
    if bad:
        print("FAIL sha", bad[:3]); return 3
    print("ZZ SHIP A191 OK", len(ITEMS), "files"); return 0


if __name__ == "__main__":
    sys.exit(main())
