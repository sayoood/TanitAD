"""Extract the navtest t0 - 0.5 s camera frames that the shared frame zips lack (MM 2026-12-01; PRED_FRAMES_PROBE.md section 3).

Pairing rule = eval/build_navtest_frames.py (planner.FrameResolver): per camera, the nuPlan DB image nearest to the
target timestamp, <= 120 ms. Target = the token's lidar_pc timestamp - 500,000 us.
* The shared zips E:/Projects/TanitAD/data/refe_navtest/frames/<log>_<CAM>.zip are READ ONLY here (C1's seams read them).
* Frames they lack go to NEW stored zips <out>/<log>_<CAM>.zip. Each zip is closed after every archive, so the run is
  resumable and a finished archive leaves readable zips.
* <out>/tokens_prev.json: {"<log>/<token>": [[zip_kind, basename] x 4 cams]}, zip_kind "shared" or "prev".
* Runs at Windows background priority (PROCESS_MODE_BACKGROUND_BEGIN: low CPU, I/O and memory priority).

  python extract_nt_prev.py --out F:/vagt_run/forecast_frames/navtest_prev [--plan-only]
Prints ZZNTPREV_OK <wanted> <extracted> only when every wanted frame is present in a zip.
"""
import argparse
import ctypes
import glob
import json
import os
import sqlite3
import sys
import tarfile
import time
import zipfile

import numpy as np

JOB = "F:/vdactrk_run/plan/job_navtest.json"
ARCHIVES = "F:/Archive/devbox-C/navsim/data/openscene-v1.1/openscene_sensor_test_camera/openscene_sensor_test_camera_*.tgz"
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
DT_US = 500000
MAX_DT_US = 120000


def background():
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        return bool(k.SetPriorityClass(k.GetCurrentProcess(), 0x00100000))
    except Exception:
        return False


def plan(job):
    shared = job["frames"]
    want, rows, misses = {}, {}, []
    for L in job["logs"]:
        log = L["log"]
        c = sqlite3.connect(f"file:{L['db']}?mode=ro", uri=True)
        ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
        cam = {}
        for ch in CAMS:
            tok = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()[0]
            rs = c.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp", (tok,)).fetchall()
            cam[ch] = (np.array([r[0] for r in rs], np.int64), [r[1] for r in rs])
        c.close()
        have = {ch: set(os.path.basename(x) for x in zipfile.ZipFile(f"{shared}/{log}_{ch}.zip").namelist()) for ch in CAMS}
        for tk in L["tokens"]:
            t = int(ts[tk]) - DT_US
            r = []
            for ch in CAMS:
                a, nm = cam[ch]
                j = int(np.argmin(np.abs(a - t)))
                if abs(int(a[j]) - t) > MAX_DT_US:
                    misses.append(f"{log}/{tk}/{ch}")
                    r = None
                    break
                base = os.path.basename(nm[j])
                if base in have[ch]:
                    r.append(["shared", base])
                else:
                    r.append(["prev", base])
                    want.setdefault((log, ch), set()).add(base)
            if r is not None:
                rows[f"{log}/{tk}"] = r
    return want, rows, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--archives", default=ARCHIVES)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    print("background priority:", background(), flush=True)
    job = json.load(open(JOB, encoding="utf-8"))
    want, rows, misses = plan(job)
    n_want = sum(len(v) for v in want.values())
    n_tok_prev = sum(1 for r in rows.values() if any(k == "prev" for k, _ in r))
    print(f"tokens {len(rows)} (pairing misses {len(misses)}); tokens needing >= 1 new frame {n_tok_prev}; frames wanted {n_want} "
          f"over {len(want)} log x camera zips", flush=True)
    if a.plan_only:
        return 0
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "tokens_prev.json"), "w"))
    by_base = {b: k for k, m in want.items() for b in m}
    got = {k: set() for k in want}
    for k in want:
        zp = os.path.join(a.out, f"{k[0]}_{k[1]}.zip")
        if os.path.exists(zp):
            got[k] |= set(zipfile.ZipFile(zp).namelist())
    t0 = time.time()
    zips = {}
    try:
        for ai, arc in enumerate(sorted(glob.glob(a.archives))):
            if all(want[k] <= got[k] for k in want):
                break
            n_arc = 0
            with tarfile.open(arc, mode="r|gz") as tf:
                for mem in tf:
                    if not mem.isfile():
                        continue
                    base = os.path.basename(mem.name)
                    key = by_base.get(base)
                    if key is None or base in got[key]:
                        continue
                    if not mem.name.replace("\\", "/").endswith(f"{key[0]}/{key[1]}/{base}"):
                        continue
                    data = tf.extractfile(mem).read()
                    zf = zips.get(key)
                    if zf is None:
                        zf = zips[key] = zipfile.ZipFile(os.path.join(a.out, f"{key[0]}_{key[1]}.zip"), "a", compression=zipfile.ZIP_STORED)
                    zf.writestr(base, data)
                    got[key].add(base)
                    n_arc += 1
            for zf in zips.values():
                zf.close()
            zips.clear()
            print(f"  [{ai + 1}] {os.path.basename(arc)}: +{n_arc} frames ({sum(len(got[k] & want[k]) for k in want)}/{n_want}, {time.time() - t0:.0f} s)", flush=True)
    finally:
        for zf in zips.values():
            zf.close()
    n_got = sum(len(got[k] & want[k]) for k in want)
    missing = [f"{k[0]}/{k[1]}/{b}" for k in want for b in sorted(want[k] - got[k])]
    man = {"tool": "extract_nt_prev/1", "job": JOB, "archives": a.archives, "out": a.out, "dt_us": DT_US, "max_dt_us": MAX_DT_US,
           "tokens": len(rows), "pairing_misses": len(misses), "frames_wanted": n_want, "frames_extracted": n_got,
           "missing_frames": len(missing), "missing_examples": missing[:10]}
    json.dump(man, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    print(json.dumps(man, indent=1), flush=True)
    if n_want > 0 and n_got == n_want and not misses:
        print(f"ZZNTPREV_OK {n_want} {n_got}")
        return 0
    print("ZZNTPREV_" + "INCOMPLETE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
