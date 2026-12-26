"""Extract the navtest t0 - 1.0 s camera frames for the forecast arm's THIRD input frame (MM 2026-12-01).

Why: PREREG_HIST's outcome is HISTORY-WEAK (register row H-HIST-ORACLE-1, landed 9e57441f), and its section 4 rule gives
the temporal (forecast) arm's head THREE frames: t0, t0 - 0.5 s, t0 - 1.0 s. extract_nt_prev.py (sha256 f78c5086...)
fetched t0 - 0.5 s. This is the same tool with the target moved to t0 - 1.0 s, written as a new file so the banked run's
hash stays valid.

Pairing rule = extract_nt_prev.py = eval/build_navtest_frames.py (planner.FrameResolver): per camera, the nuPlan DB image
nearest to the target timestamp, <= 120 ms. Target = the token's lidar_pc timestamp - DT_US (default 1,000,000 us).
* A frame counts as present if it is already in a shared t0 zip (E:/Projects/TanitAD/data/refe_navtest/frames, READ ONLY)
  or in any --have-dir zip set (default: the t0 - 0.5 s zips). Only frames in neither are extracted.
* New frames go to stored zips <out>/<log>_<CAM>.zip, closed after every archive, so the run is resumable.
* <out>/tokens_prev10.json: {"<log>/<token>": [[zip_kind, basename] x 4 cams]}; zip_kind is "shared", the --have-dir
  folder's basename, or "prev10".
* Runs at Windows background priority (low CPU, I/O and memory priority).

  python extract_nt_prev10.py --out F:/vagt_run/forecast_frames/navtest_prev10 [--plan-only]
Prints ZZNTPREV10_OK <wanted> <extracted> only when every wanted frame is present in a zip. A frame absent from every
test camera archive is a release gap (NTPREV_RESULT.md): the run then ends ZZNTPREV10_INCOMPLETE and MANIFEST.json lists
EVERY missing frame and token, for the forecast-arm card's missing-history rule.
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
HAVE_DIRS = ("F:/vagt_run/forecast_frames/navtest_prev",)
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
MAX_DT_US = 120000


def background():
    try:
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        return bool(k.SetPriorityClass(k.GetCurrentProcess(), 0x00100000))
    except Exception:
        return False


def zip_names(path):
    if not os.path.exists(path):
        return set()
    return set(os.path.basename(x) for x in zipfile.ZipFile(path).namelist())


def plan(job, dt_us, have_dirs):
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
        have = {ch: [("shared", zip_names(f"{shared}/{log}_{ch}.zip"))] +
                    [(os.path.basename(d.rstrip("/\\")), zip_names(f"{d}/{log}_{ch}.zip")) for d in have_dirs]
                for ch in CAMS}
        for tk in L["tokens"]:
            t = int(ts[tk]) - dt_us
            r = []
            for ch in CAMS:
                a, nm = cam[ch]
                j = int(np.argmin(np.abs(a - t)))
                if abs(int(a[j]) - t) > MAX_DT_US:
                    misses.append(f"{log}/{tk}/{ch}")
                    r = None
                    break
                base = os.path.basename(nm[j])
                kind = next((k for k, s in have[ch] if base in s), None)
                if kind is not None:
                    r.append([kind, base])
                else:
                    r.append(["prev10", base])
                    want.setdefault((log, ch), {})[base] = tk
            if r is not None:
                rows[f"{log}/{tk}"] = r
    return want, rows, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--archives", default=ARCHIVES)
    ap.add_argument("--dt-us", type=int, default=1000000)
    ap.add_argument("--have-dir", action="append", default=None)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    have_dirs = tuple(a.have_dir) if a.have_dir else HAVE_DIRS
    print("background priority:", background(), flush=True)
    job = json.load(open(JOB, encoding="utf-8"))
    want, rows, misses = plan(job, a.dt_us, have_dirs)
    n_want = sum(len(v) for v in want.values())
    kinds = {}
    for r in rows.values():
        for k, _ in r:
            kinds[k] = kinds.get(k, 0) + 1
    n_tok_new = sum(1 for r in rows.values() if any(k == "prev10" for k, _ in r))
    print(f"dt_us {a.dt_us}; tokens {len(rows)} (pairing misses {len(misses)}); frame sources {kinds}; tokens needing >= 1 new "
          f"frame {n_tok_new}; frames wanted {n_want} over {len(want)} log x camera zips", flush=True)
    if a.plan_only:
        return 0
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "tokens_prev10.json"), "w"))
    by_base = {b: k for k, m in want.items() for b in m}
    got = {k: set() for k in want}
    for k in want:
        got[k] |= zip_names(os.path.join(a.out, f"{k[0]}_{k[1]}.zip"))
    t0 = time.time()
    zips = {}
    try:
        for ai, arc in enumerate(sorted(glob.glob(a.archives))):
            if all(set(want[k]) <= got[k] for k in want):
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
            print(f"  [{ai + 1}] {os.path.basename(arc)}: +{n_arc} frames ({sum(len(got[k] & set(want[k])) for k in want)}/{n_want}, "
                  f"{time.time() - t0:.0f} s)", flush=True)
    finally:
        for zf in zips.values():
            zf.close()
    n_got = sum(len(got[k] & set(want[k])) for k in want)
    missing = [{"log": k[0], "cam": k[1], "frame": b, "token": want[k][b]} for k in want for b in sorted(set(want[k]) - got[k])]
    man = {"tool": "extract_nt_prev10/1", "job": JOB, "archives": a.archives, "out": a.out, "dt_us": a.dt_us,
           "max_dt_us": MAX_DT_US, "have_dirs": list(have_dirs), "tokens": len(rows), "pairing_misses": len(misses),
           "frame_sources": kinds, "frames_wanted": n_want, "frames_extracted": n_got, "missing_frames": len(missing),
           "missing_tokens": sorted({f"{m['log']}/{m['token']}" for m in missing}), "missing": missing}
    json.dump(man, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k != "missing"}, indent=1), flush=True)
    if n_want > 0 and n_got == n_want and not misses:
        print(f"ZZNTPREV10_OK {n_want} {n_got}")
        return 0
    print("ZZNTPREV10_" + "INCOMPLETE")
    return 1


if __name__ == "__main__":
    sys.exit(main())
