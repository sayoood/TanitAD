"""ext_janitor.py -- keeps C: small during the reads: deletes a run's extraction .npz (own temp, ~167 MB, re-creatable by wua_near.py extract in ~28 min, sha256 kept in state/extract_<run>.done)
once every read that uses it has a done marker. CTL_s0's is kept until kB1 (imag_zeroinf_CTL_s0) and r1 (r1_run) are done. Literal paths; each deletion logged to OUT/DELETIONS.log.
Exits when READS_DONE.txt or STOP.txt exists and nothing is left to delete."""
import os, time
OUT = "C:/Users/Admin/v8proof_reads"
ORDER = ["CTL_s0", "CTL_s1", "CTLb_s0", "RKLO_s0", "RKLO_s1", "RKHI_s0", "RKHI_s1", "r1", "r3", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1"]
NEAR = {"CTL_s0", "CTL_s1", "CTLb_s0", "RKHI_s0", "RKHI_s1", "AXRK_s0", "AXRK_s1", "AX1_s0", "AX1_s1", "r1"}
d = lambda n: os.path.exists(f"{OUT}/state/{n}.done")
def ready(l):
    need = [f"imag_plain_{l}"] + ([f"imag_near_{l}"] if l in NEAR else [])
    if l == "CTL_s0": need += ["imag_zeroinf_CTL_s0", "r1_run"]
    return all(d(n) for n in need)
while True:
    left = 0
    for l in ORDER:
        p = f"{OUT}/anticopy/{l}/ext/WUA_RH_s{9000 + ORDER.index(l)}.npz"
        if os.path.exists(p):
            if ready(l):
                sz = os.path.getsize(p); os.remove(p)
                open(f"{OUT}/DELETIONS.log", "a").write(f"{time.strftime('%FT%TZ', time.gmtime())} {p} {sz} bytes (extraction npz, own temp; reads done; re-creatable)\n")
            else: left += 1
    if (os.path.exists(f"{OUT}/READS_DONE.txt") or os.path.exists(f"{OUT}/STOP.txt")) and left == 0: break
    time.sleep(120)
