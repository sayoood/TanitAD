#!/usr/bin/env python3
"""ship_a190.py -- DEV BOX. Pushes the ADD190 kit to box 2 with sftp and verifies every file's sha256 ON box 2 (Get-FileHash): three code files and three job .cmd files, plus the two CTLr
checkpoint exports (the INT exports are already in D:/tanitad/rd188/exports and are only read). Resumable: files already there with the right sha are skipped. Usage: python -I ship_a190.py [--list]
(prints the plan and the local sha256, touches nothing, needs no ssh). No address, port or host id in this file."""
import hashlib, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), "/")
EXP = "C:/Users/Admin/v8proof_reads_a176/exports"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"]
ITEMS = [(f"{HERE}/reader_a190.py", "a190/code/reader_a190.py"), (f"{HERE}/box2/a190_reencode.py", "a190/code/a190_reencode.py"), (f"{HERE}/box2/b2_a190_job.py", "a190/code/b2_a190_job.py"),
         (f"{HERE}/box2/a190_run.cmd", "jobs/a190_run.cmd"), (f"{HERE}/box2/a190_rehearse.cmd", "jobs/a190_rehearse.cmd"), (f"{HERE}/box2/a190_power.cmd", "jobs/a190_power.cmd")]
for arm in ("CTLr_s0", "CTLr_s1"):
    ITEMS += [(f"{EXP}/{arm}/ckpt_cfgstripped.pt", f"a190/exports/{arm}/ckpt_cfgstripped.pt"), (f"{EXP}/{arm}/CFG_EXPORT.json", f"a190/exports/{arm}/CFG_EXPORT.json")]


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
    subprocess.run(SSH + ["powershell -NoProfile -Command \"foreach($d in 'a190\\code','a190\\exports\\CTLr_s0','a190\\exports\\CTLr_s1','a190\\out'){ New-Item -ItemType Directory -Force ('D:\\tanitad\\'+$d) | Out-Null }\""], check=True)
    have = remote_shas([r for _, r in ITEMS])
    todo = [(l, r) for l, r in ITEMS if have.get(r) != sh(l)]
    if todo:
        bf = HERE + "/ship_a190_state.sftp"
        open(bf, "w", encoding="utf-8", newline="\n").write("".join(f'put "{l}" "/D:/tanitad/{r}"\n' for l, r in todo))
        rc = subprocess.run(["sftp", "-b", bf, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"], capture_output=True, text=True, encoding="utf-8")
        if rc.returncode != 0:
            print("sftp rc", rc.returncode, rc.stderr[-300:]); return 2
        have = remote_shas([r for _, r in ITEMS])
    bad = [r for l, r in ITEMS if have.get(r) != sh(l)]
    if bad:
        print("FAIL sha", bad[:3]); return 3
    print("ZZ SHIP A190 OK", len(ITEMS), "files"); return 0


if __name__ == "__main__":
    sys.exit(main())
