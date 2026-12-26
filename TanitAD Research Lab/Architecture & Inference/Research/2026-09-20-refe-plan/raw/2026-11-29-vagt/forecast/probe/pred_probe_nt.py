"""MM 2026-12-01: are navtest t0-0.5 s camera frames inside the per-log frame zips? (DB rule: nearest image within 120 ms)"""
import json, os, sqlite3, zipfile
import numpy as np
job = json.load(open("F:/vdactrk_run/plan/job_navtest.json", encoding="utf-8"))
FR = job["frames"]; CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")
n = t0_in = pr_in = pr_all4 = pr_none = 0
for L in job["logs"]:
    c = sqlite3.connect(f"file:{L['db']}?mode=ro", uri=True)
    ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
    cam = {}
    for ch in CAMS:
        tok = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()[0]
        rs = c.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp", (tok,)).fetchall()
        cam[ch] = (np.array([r[0] for r in rs], np.int64), [os.path.basename(r[1]) for r in rs])
    c.close()
    zn = {ch: set(os.path.basename(x) for x in zipfile.ZipFile(f"{FR}/{L['log']}_{ch}.zip").namelist()) for ch in CAMS}
    def name(ch, t):
        a, nm = cam[ch]; j = int(np.argmin(np.abs(a - t)))
        return nm[j] if abs(int(a[j]) - t) <= 120000 else None
    for tk in L["tokens"]:
        n += 1; t = ts[tk]
        f0 = name("CAM_F0", t); t0_in += f0 is not None and f0 in zn["CAM_F0"]
        p = [name(ch, t - 500000) for ch in CAMS]
        ok = [x is not None and x in zn[ch] for x, ch in zip(p, CAMS)]
        pr_in += ok[0]; pr_all4 += all(ok); pr_none += p[0] is None
print("navtest tokens", n, "| t0 CAM_F0 in zip %d (%.4f)" % (t0_in, t0_in / n),
      "| t0-0.5s CAM_F0 in zip %d (%.4f)" % (pr_in, pr_in / n), "| all 4 cams %d (%.4f)" % (pr_all4, pr_all4 / n), "| no DB image within 120 ms %d" % pr_none)
