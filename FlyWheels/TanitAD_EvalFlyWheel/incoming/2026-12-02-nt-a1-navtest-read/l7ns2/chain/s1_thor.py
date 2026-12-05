"""S1a: copy the 5,000 v2ep files + the 200 log pickles from Thor (READ ONLY, scp -l 80000 = 10 MB/s). Per log: remote md5sum+stat (nice 19), scp, local md5+size
compare, per-log ok marker (resumable). Thor: no python, no GPU, no writes."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

V2EP_R = "/home/nvidia/r8ns/nt/v2ep_a1"
LOG_R = "/home/nvidia/r8ns/navtrain/navsim_logs/trainval"
V2EP_L = W + "/v2ep"
LOG_L = W + "/openscene/navsim_logs/trainval"
OKDIR = W + "/s1_ok"
for d in (V2EP_L, LOG_L, OKDIR):
    os.makedirs(d, exist_ok=True)


def ssh_thor(cmd, host=None):
    for h in ([host] if host else [THOR, "tanitad-thor-wifi"]):
        rc, txt = sh([SSH, "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", h, cmd], "s1_thor", timeout=1800)
        if rc == 0:
            return rc, txt
    return rc, txt


def fetch(files, rdir, ldir, tag):
    """files: names. Remote md5+size, scp, verify. Returns True when every file matches."""
    for attempt in range(3):
        names = " ".join(files)
        rc, txt = ssh_thor(f"cd {rdir} && nice -n 19 md5sum {names} && stat -c '%s %n' {names}")
        if rc != 0:
            log(f"{tag}: remote md5/stat rc={rc} attempt {attempt}: {txt[-200:]}", "s1_thor")
            time.sleep(20)
            continue
        rmd5, rsz = {}, {}
        for ln in txt.replace("\r", "").splitlines():
            p = ln.split()
            if len(p) == 2 and len(p[0]) == 32:
                rmd5[p[1]] = p[0]
            elif len(p) == 2 and p[0].isdigit():
                rsz[p[1]] = int(p[0])
        if len(rmd5) != len(files) or len(rsz) != len(files):
            log(f"{tag}: remote listing incomplete {len(rmd5)}/{len(rsz)} of {len(files)}", "s1_thor")
            time.sleep(20)
            continue
        todo = [f for f in files if not (os.path.exists(f"{ldir}/{f}") and os.path.getsize(f"{ldir}/{f}") == rsz[f] and md5(f"{ldir}/{f}") == rmd5[f])]
        if todo:
            srcs = [f"{THOR}:{rdir}/{f}" for f in todo]
            rc, txt = sh([SCP, "-q", "-l", "80000", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"] + srcs + [ldir + "/"], "s1_thor", timeout=3600)
            if rc != 0:
                log(f"{tag}: scp rc={rc}: {txt[-200:]}", "s1_thor")
                time.sleep(20)
                continue
        bad = [f for f in files if not (os.path.exists(f"{ldir}/{f}") and os.path.getsize(f"{ldir}/{f}") == rsz[f] and md5(f"{ldir}/{f}") == rmd5[f])]
        if not bad:
            return True
        log(f"{tag}: verify FAILED for {len(bad)} files, e.g. {bad[:2]}; removing and retrying", "s1_thor")
        for f in bad:
            try:
                os.remove(f"{ldir}/{f}")
            except OSError:
                pass
    return False


def main():
    d = load_tokens()
    by_log = {}
    for t in d["tokens"]:
        by_log.setdefault(d["token_log"][t], []).append(t)
    logs = d["log_names"]
    assert len(logs) == 200 and sum(len(v) for v in by_log.values()) == 5000
    t0 = time.time()
    done_bytes = 0
    for i, lg in enumerate(logs):
        ok = f"{OKDIR}/{lg}.ok"
        if os.path.exists(ok):
            continue
        need_free("S1a", 2.0)
        toks = sorted(by_log[lg])
        f_v = [f"navtrain-{t}.v2ep.pt" for t in toks]
        if not fetch(f_v, V2EP_R, V2EP_L, f"v2ep {lg}"):
            marker("S1a.FAILED", f"v2ep {lg}")
            status(f"S1a FAILED at log {lg}")
            sys.exit(41)
        if not fetch([lg + ".pkl"], LOG_R, LOG_L, f"pkl {lg}"):
            marker("S1a.FAILED", f"pkl {lg}")
            status(f"S1a FAILED at pkl {lg}")
            sys.exit(41)
        done_bytes += sum(os.path.getsize(f"{V2EP_L}/{f}") for f in f_v) + os.path.getsize(f"{LOG_L}/{lg}.pkl")
        with open(ok, "w") as f:
            f.write(ts() + "\n")
        el = time.time() - t0
        n = i + 1
        msg = f"S1a log {n}/200 ok; {done_bytes / 2**20:.0f} MiB this run in {el:.0f} s = {done_bytes / 2**20 / max(el, 1):.2f} MiB/s; C: free {free_gb():.1f} GB"
        log(msg, "s1_thor")
        status(msg)
    # final audit: all 5,000 files present with the manifest sizes
    man = {}
    for ln in open(W + "/thor_meta/MANIFEST_A1.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        man[r["token"]] = r
    bad = [t for t in d["tokens"] if not os.path.exists(f"{V2EP_L}/navtrain-{t}.v2ep.pt") or os.path.getsize(f"{V2EP_L}/navtrain-{t}.v2ep.pt") != man[t]["bytes"]]
    nl = [lg for lg in logs if not os.path.exists(f"{LOG_L}/{lg}.pkl")]
    if bad or nl:
        marker("S1a.FAILED", f"audit: {len(bad)} v2ep size mismatch vs manifest, {len(nl)} pkl missing")
        sys.exit(42)
    tot = sum(os.path.getsize(f"{V2EP_L}/{f}") for f in os.listdir(V2EP_L))
    marker("S1a.DONE", f"5000 v2ep ({tot} B) + 200 pkl verified (size+md5 vs Thor, size vs manifest)")
    status("S1a DONE")


if __name__ == "__main__":
    main()
