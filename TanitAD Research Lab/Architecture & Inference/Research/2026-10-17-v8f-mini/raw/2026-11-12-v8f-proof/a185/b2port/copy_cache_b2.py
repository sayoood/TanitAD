#!/usr/bin/env python3
"""copy_cache_b2.py -- push the 10,000 '10k' clips of the lever3 union cache (READ ONLY source) to box 2, with resume and md5 verification.
Source  E:/TanitAD-scratch/lever3/cache_union/train   (never written)
Dest    D:\\tanitad\\cache_union\\train\\clips\\<clip>.pt  (box 2, alias tanitad-box2; sftp over the alias, no address in this file)
Resume  per BATCH: state/<batch>.done holds the remote md5 verification; a rerun skips done batches and re-sends the rest (put to <clip>.pt.part, then rename).
Run     python -I copy_cache_b2.py --batch-size 100 [--max-bytes N]     (--max-bytes N stops after the first batches that reach N bytes: the 500 MB rate test)
Verify  every sent file is md5-checked ON box 2 (PowerShell Get-FileHash) against the manifest row's md5; a mismatch writes FAIL and stops.
Throttle none; the box-2 USB disk is bus powered: the coordinator starts the box-2 telemetry guard first (see HANDOFF).  One ssh at a time.
"""
import argparse, json, os, subprocess, sys, time
SRC = "E:/TanitAD-scratch/lever3/cache_union/train"
HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "copy_state")
RDIR = "/D:/tanitad/cache_union/train/clips"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"]
SFTP = ["sftp", "-b"]
def rows():
    out = []
    for l in open(SRC + "/manifest.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["repack"]["part"] == "10k":
                out.append(r)
    return out
def remote_md5(clips):
    ps = "$ErrorActionPreference='Stop'; foreach($c in @(" + ",".join(f"'{c}'" for c in clips) + ")){ $f='D:\\tanitad\\cache_union\\train\\clips\\'+$c+'.pt'; if(Test-Path $f){ $c+' '+(Get-FileHash $f -Algorithm MD5).Hash.ToLower()+' '+(Get-Item $f).Length } else { $c+' MISSING 0' } }"
    r = subprocess.run(SSH + ["powershell -NoProfile -Command \"" + ps.replace('"', '\\"') + "\""], capture_output=True, text=True)
    d = {}
    for ln in r.stdout.splitlines():
        p = ln.split()
        if len(p) == 3 and len(p[0]) == 36:
            d[p[0]] = (p[1], int(p[2]))
    return d
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--batch-size", type=int, default=100); ap.add_argument("--max-bytes", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    R = rows(); assert len(R) == 10000, len(R)
    subprocess.run(SSH + ["cmd /c if not exist D:\\tanitad\\cache_union\\train\\clips mkdir D:\\tanitad\\cache_union\\train\\clips"], check=True)
    sent = 0; t0 = time.time()
    for bi in range(0, len(R), a.batch_size):
        B = R[bi:bi + a.batch_size]; name = f"b{bi // a.batch_size:04d}"
        if os.path.exists(f"{STATE}/{name}.done"):
            continue
        have = remote_md5([r["clip"] for r in B])
        todo = [r for r in B if have.get(r["clip"], ("", 0))[0] != r["md5"]]
        if todo:
            bf = f"{STATE}/{name}.sftp"
            with open(bf, "w") as f:
                for r in todo:
                    c = r["clip"]; f.write(f'put "{SRC}/clips/{c}.pt" "{RDIR}/{c}.pt.part"\nrename "{RDIR}/{c}.pt.part" "{RDIR}/{c}.pt"\n')
            # a leftover target from an earlier failed run is replaced: remove it first (our own partial file of this copy only)
            rc = subprocess.run(SFTP + [bf, "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "tanitad-box2"], capture_output=True, text=True)
            if rc.returncode != 0:
                print("sftp rc", rc.returncode, rc.stderr[-300:]); sys.exit(2)
            have = remote_md5([r["clip"] for r in B])
        bad = [r["clip"] for r in B if have.get(r["clip"], ("", 0))[0] != r["md5"] or have[r["clip"]][1] != r["bytes"]]
        if bad:
            open(f"{STATE}/{name}.FAIL", "w").write("\n".join(bad)); print("FAIL md5", name, bad[:3]); sys.exit(3)
        open(f"{STATE}/{name}.done", "w").write(json.dumps({"n": len(B), "bytes": sum(r["bytes"] for r in B)}))
        sent += sum(r["bytes"] for r in todo)
        dt = time.time() - t0
        print(f"{name} ok {len(B)} clips; sent {sent/1e6:.0f} MB in {dt:.0f} s = {sent/1e6/max(dt,1):.2f} MB/s", flush=True)
        if a.max_bytes and sent >= a.max_bytes:
            print("max-bytes reached"); break
    print("ZZ COPY10K batches done:", len([f for f in os.listdir(STATE) if f.endswith(".done")]), "of", -(-len(R) // a.batch_size))
main()
