"""MM 2026-12-01: predecessor coverage on the DB-backed logs: is there a KEY within +-60 ms of t0-0.5 s (lidar_pc timestamps)?"""
import json, os, sqlite3, sys
import numpy as np
idx = json.load(open("F:/vdactrk_meta/frame_index_564.json", encoding="utf-8"))["logs"]
nodb = {x.strip() for x in open("F:/vdactrk_frames/_fetch/logs_nodb.txt") if x.strip()}
DB_ROOT = sys.argv[1]
def db_path(log):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(DB_ROOT, sub, f"{log}.db")
        if os.path.exists(p):
            return p
nk = hit = logs = nodbfile = 0
for log, keys in idx.items():
    if log in nodb:
        continue
    p = db_path(log)
    if p is None:
        nodbfile += 1; continue
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall()); c.close()
    kt = np.sort(np.array([ts[k] for k in keys], np.int64)); logs += 1
    for k in keys:
        nk += 1; want = ts[k] - 500000
        j = np.searchsorted(kt, want); best = min((abs(int(kt[i]) - want) for i in (j - 1, j) if 0 <= i < kt.size), default=10**9)
        hit += best <= 60000
print("DB logs", logs, "(no DB file: %d)" % nodbfile, "keys", nk, "predecessor key within 60 ms of t0-0.5 s: %d = %.4f" % (hit, hit / max(nk, 1)))
