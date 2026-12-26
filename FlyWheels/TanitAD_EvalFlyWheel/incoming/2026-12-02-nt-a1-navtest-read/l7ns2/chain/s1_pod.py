"""S1b: download (scp -r, read-only) from the pod: the sample frame_bank, the sample metric cache (nsexp), the sample inputs and the 30 sample log pickles
(needed by K5/K6). Every file: remote md5 (md5sum on the pod, read only) vs local md5; extra/missing files fail. No pod writes, no python on the pod."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

R = "/workspace/r8ns/navtrain"
D = W + "/sample"
ROOTS = [("frame_bank", D), ("nsexp", D), ("inputs", D), ("navsim_logs", D + "/openscene")]


def loc(rel):
    return D + "/" + (("openscene/" + rel) if rel.startswith("navsim_logs/") else rel)


def main():
    if has("S1b.DONE"):
        return
    need_free("S1b", 6.0)
    os.makedirs(D + "/openscene", exist_ok=True)
    t0 = time.time()
    rc, txt = sh([SSH] + POD + [f"cd {R} && find frame_bank nsexp inputs navsim_logs -type f -print0 | xargs -0 nice -n 19 md5sum"], "s1_pod", timeout=3600)
    if rc != 0:
        marker("S1b.FAILED", "remote md5 listing")
        sys.exit(51)
    rem = {}
    for ln in txt.replace("\r", "").splitlines():
        p = ln.split("  ", 1)
        if len(p) == 2 and len(p[0]) == 32:
            rem[p[1].strip()] = p[0]
    log(f"S1b remote files listed: {len(rem)}", "s1_pod")
    if len(rem) < 100:
        marker("S1b.FAILED", f"only {len(rem)} remote files listed")
        sys.exit(51)
    for root, dest in ROOTS:
        if os.path.isdir(f"{dest}/{root}") and root != "navsim_logs":
            pass
        # scp -r is cheap to repeat; verified file by file below
        rc, txt = sh([SCP, "-r", "-q", "-l", "200000", "-i", POD_KEY, "-P", "22056", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
                      f"root@69.30.85.198:{R}/{root}", dest + "/"], "s1_pod", timeout=7200)
        log(f"S1b scp {root} rc={rc} {time.time() - t0:.0f}s: {txt[-150:]}", "s1_pod")
        status(f"S1b scp {root} rc={rc}, {time.time() - t0:.0f} s, C: free {free_gb():.1f} GB")
        if rc != 0:
            marker("S1b.FAILED", f"scp {root} rc={rc}")
            sys.exit(52)
    bad = []
    for rel, m in rem.items():
        p = loc(rel)
        if not os.path.exists(p) or md5(p) != m:
            bad.append(rel)
    extra = []
    for root, dest in ROOTS:
        base = f"{dest}/{root}"
        for r, _, fs in os.walk(base):
            for f in fs:
                rel = os.path.relpath(os.path.join(r, f), D).replace("\\", "/")
                rel = rel.replace("openscene/", "", 1) if rel.startswith("openscene/") else rel
                if rel not in rem:
                    extra.append(rel)
    if bad or extra:
        marker("S1b.FAILED", f"verify: {len(bad)} missing/mismatch (e.g. {bad[:2]}), {len(extra)} extra (e.g. {extra[:2]})")
        sys.exit(53)
    marker("S1b.DONE", f"{len(rem)} files md5-verified vs pod, {time.time() - t0:.0f} s")
    status("S1b DONE")


if __name__ == "__main__":
    main()
