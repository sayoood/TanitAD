"""MM 2026-12-01: t0-0.5 s predecessor coverage split by set (HC40 vs POOL50). Predecessor = a key within 60 ms of t0-0.5 s
(DB logs: lidar_pc timestamps) or the previous token in OpenScene pickle order (no-DB logs; 2 Hz verified on 12 logs)."""
import json, os, sqlite3, sys
import numpy as np
A = "E:/Projects/TanitAD-artifacts"
idx = json.load(open("F:/vdactrk_meta/frame_index_564.json", encoding="utf-8"))["logs"]
nodb = {x.strip() for x in open("F:/vdactrk_frames/_fetch/logs_nodb.txt") if x.strip()}
hc40 = {x.strip() for x in open(f"{A}/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt") if x.strip()}
pool = {x.strip() for x in open(f"{A}/vdactrk/POOL50_logs.txt") if x.strip()}
DB_ROOT = sys.argv[1]
def db_path(log):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(DB_ROOT, sub, f"{log}.db")
        if os.path.exists(p):
            return p
res = {"HC40": [0, 0], "POOL50": [0, 0], "other": [0, 0]}
for log, keys in idx.items():
    s = "HC40" if log in hc40 else ("POOL50" if log in pool else "other")
    ks = set(keys)
    if log in nodb:
        order = list(json.load(open(f"F:/vdactrk_frames/_fetch/meta/{log}.json", encoding="utf-8")).keys()); pos = {k: i for i, k in enumerate(order)}
        h = sum(1 for k in keys if pos[k] > 0 and order[pos[k] - 1] in ks)
    else:
        c = sqlite3.connect(f"file:{db_path(log)}?mode=ro", uri=True)
        ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall()); c.close()
        kt = np.sort(np.array([ts[k] for k in keys], np.int64)); h = 0
        for k in keys:
            w = ts[k] - 500000; j = np.searchsorted(kt, w)
            h += min((abs(int(kt[i]) - w) for i in (j - 1, j) if 0 <= i < kt.size), default=10**9) <= 60000
    res[s][0] += h; res[s][1] += len(keys)
for s, (h, n) in res.items():
    print("%-6s keys %6d  predecessor present %6d = %.4f" % (s, n, h, h / max(n, 1)))
print("hc40 logs", len(hc40), "pool50 logs", len(pool), "overlap", len(hc40 & pool))
