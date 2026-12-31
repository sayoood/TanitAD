#!/usr/bin/env python3
"""db_pilot_chain.py -- DEEPBANK pilot: wait for free commit, then the 20-clip pilot bank (ticks 1,2,3, seed 0, 4 shards as lever 3) and db_repro --pilot
against lever 3's bank s0. CPU only. Writes C:/Users/Admin/deepbank/pilot/PILOT_CHAIN.json and, at the end, PILOT_CHAIN.done (one line: status).
The wait: free commit >= --need-gib on two readings 60 s apart, for at most --wait-s; the box is shared and the generator refuses below its own floor."""
import argparse, ctypes, json, os, subprocess, sys, time

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
K2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
ROOT = "C:/Users/Admin/deepbank/pilot"


def free_commit_gib():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--need-gib", type=float, default=3.4)
    ap.add_argument("--wait-s", type=int, default=12 * 3600)
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    rec = {"start_utc": time.strftime("%FT%TZ", time.gmtime()), "need_gib": a.need_gib, "steps": []}
    t0, ok_prev = time.time(), False
    while True:
        fc = free_commit_gib()
        if fc >= a.need_gib and ok_prev:
            break
        ok_prev = fc >= a.need_gib
        if time.time() - t0 > a.wait_s:
            rec["status"] = f"STOP_WAIT free commit {fc:.2f} GiB < {a.need_gib} after {a.wait_s} s"
            json.dump(rec, open(ROOT + "/PILOT_CHAIN.json", "w"), indent=1)
            open(ROOT + "/PILOT_CHAIN.done", "w").write(rec["status"] + "\n")
            return 3
        time.sleep(60)
    rec["wait_s"] = int(time.time() - t0)
    gen = [PY, "-u", K2 + "/db_bank_gen.py", "gen", "--seed", "0", "--ticks", "1,2,3", "--cache", "E:/TanitAD-scratch/lever3/cache_union",
           "--join", "C:/Users/Admin/lever3/merged/join_union.npz", "--tracks", "C:/Users/Admin/lever3/merged/native_tracks_union.pt",
           "--out", ROOT + "/s0_t123", "--limit-clips", "20", "--shards", "4", "--commit-per-shard-gib", "1.7", "--max-par", "2"]
    ts = time.time()
    r = subprocess.run(gen, stdout=open(ROOT + "/gen.out", "w"), stderr=subprocess.STDOUT)
    rec["steps"].append({"step": "gen", "rc": r.returncode, "wall_s": int(time.time() - ts)})
    if r.returncode != 0:
        rec["status"] = "STOP_GEN"
    else:
        ts = time.time()
        r = subprocess.run([PY, "-u", K2 + "/db_repro.py", "--new", ROOT + "/s0_t123", "--old", "C:/Users/Admin/lever3/bank/s0", "--out", ROOT + "/PILOT_REPRO.json", "--pilot"],
                           stdout=open(ROOT + "/repro.out", "w"), stderr=subprocess.STDOUT)
        rec["steps"].append({"step": "repro", "rc": r.returncode, "wall_s": int(time.time() - ts)})
        rec["status"] = "PILOT_DONE" if r.returncode == 0 else "STOP_REPRO"
    rec["end_utc"] = time.strftime("%FT%TZ", time.gmtime())
    json.dump(rec, open(ROOT + "/PILOT_CHAIN.json", "w"), indent=1)
    open(ROOT + "/PILOT_CHAIN.done", "w").write(rec["status"] + "\n")
    return 0 if rec["status"] == "PILOT_DONE" else 1


if __name__ == "__main__":
    sys.exit(main())
