"""Probe the 24 navtest t0-0.5 s frames that extract_nt_prev.py could not find in the 32 test camera archives (MM 2026-12-01)."""
import json, os, sqlite3, sys, zipfile
import numpy as np
OUT = "F:/vagt_run/forecast_frames/navtest_prev"
JOB = json.load(open("F:/vdactrk_run/plan/job_navtest.json", encoding="utf-8"))
man = json.load(open(OUT + "/MANIFEST.json"))
rows = json.load(open(OUT + "/tokens_prev.json"))
shared = JOB["frames"]
# all missing frames (re-derive: wanted 'prev' frames absent from the prev zips)
miss = []
for key, r in rows.items():
    log, tk = key.split("/")
    for ch, (kind, base) in zip(("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"), r):
        if kind != "prev":
            continue
        zp = f"{OUT}/{log}_{ch}.zip"
        names = set(zipfile.ZipFile(zp).namelist()) if os.path.exists(zp) else set()
        if base not in names:
            miss.append((log, tk, ch, base))
toks = sorted(set((m[0], m[1]) for m in miss))
print("missing frames", len(miss), "tokens", len(toks), "logs", len(set(m[0] for m in miss)))
dbs = {L["log"]: L["db"] for L in JOB["logs"]}
for log, tk in toks:
    c = sqlite3.connect(f"file:{dbs[log]}?mode=ro", uri=True)
    t0 = c.execute("SELECT timestamp FROM lidar_pc WHERE lower(hex(token))=?", (tk,)).fetchone()[0]
    for ch in ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0"):
        if not any(m[0] == log and m[1] == tk and m[2] == ch for m in miss):
            continue
        ct = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()[0]
        rs = c.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? AND timestamp BETWEEN ? AND ? ORDER BY timestamp",
                       (ct, t0 - 1200000, t0 + 100000)).fetchall()
        sh = set(os.path.basename(x) for x in zipfile.ZipFile(f"{shared}/{log}_{ch}.zip").namelist())
        zp = f"{OUT}/{log}_{ch}.zip"
        pv = set(zipfile.ZipFile(zp).namelist()) if os.path.exists(zp) else set()
        desc = []
        for ts, fn in rs:
            b = os.path.basename(fn)
            tag = "S" if b in sh else ("P" if b in pv else "-")
            desc.append(f"{(ts - t0) / 1e3:+.0f}ms{tag}")
        print(f"{log[:40]} {tk[:8]} {ch}: " + " ".join(desc))
    c.close()
