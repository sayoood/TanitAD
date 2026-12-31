"""MM 2026-12-01: trainval coverage of the forecast arm's THREE frames (t0, t0-0.5 s, t0-1.0 s), after PREREG_HIST's
HISTORY-WEAK outcome gave the head three frames. Same rules as pred_probe_split.py (whose t0-0.5 s counts this must
reproduce, as its control): a predecessor is on disk iff it is itself a VDAC-TRK key (the fetch took only key frames).
* no-DB logs: OpenScene pickle order (_fetch/meta), t0-0.5 s = previous token, t0-1.0 s = the one before (2 Hz verified
  on 12 logs, PRED_FRAMES_PROBE.md s1).
* DB logs: a key within 60 ms of t0-0.5 s / t0-1.0 s (lidar_pc timestamps).
  python pred_probe10.py <nuplan splits root>
"""
import json
import os
import sqlite3
import sys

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


def near(kt, w):
    j = np.searchsorted(kt, w)
    return min((abs(int(kt[i]) - w) for i in (j - 1, j) if 0 <= i < kt.size), default=10 ** 9) <= 60000


res = {s: {"keys": 0, "p05": 0, "p10": 0, "both": 0, "p10_only": 0} for s in ("HC40", "POOL50", "other")}
for log, keys in idx.items():
    s = "HC40" if log in hc40 else ("POOL50" if log in pool else "other")
    ks = set(keys)
    if log in nodb:
        order = list(json.load(open(f"F:/vdactrk_frames/_fetch/meta/{log}.json", encoding="utf-8")).keys())
        pos = {k: i for i, k in enumerate(order)}
        flags = [(pos[k] > 0 and order[pos[k] - 1] in ks, pos[k] > 1 and order[pos[k] - 2] in ks) for k in keys]
    else:
        c = sqlite3.connect(f"file:{db_path(log)}?mode=ro", uri=True)
        ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
        c.close()
        kt = np.sort(np.array([ts[k] for k in keys], np.int64))
        flags = [(near(kt, ts[k] - 500000), near(kt, ts[k] - 1000000)) for k in keys]
    r = res[s]
    r["keys"] += len(keys)
    r["p05"] += sum(a for a, _ in flags)
    r["p10"] += sum(b for _, b in flags)
    r["both"] += sum(a and b for a, b in flags)
    r["p10_only"] += sum(b and not a for a, b in flags)
tot = {k: sum(res[s][k] for s in res) for k in res["HC40"]}
res["all"] = tot
for s, r in res.items():
    n = max(r["keys"], 1)
    print("%-6s keys %6d | t0-0.5 %6d = %.4f | t0-1.0 %6d = %.4f | both %6d = %.4f | -1.0 without -0.5 %d"
          % (s, r["keys"], r["p05"], r["p05"] / n, r["p10"], r["p10"] / n, r["both"], r["both"] / n, r["p10_only"]))
print("missing for full 3-frame coverage: %d keys lack >= 1 predecessor; frames to fetch (4 cams): %d"
      % (tot["keys"] - tot["both"], 4 * ((tot["keys"] - tot["p05"]) + (tot["keys"] - tot["p10"]))))
print("CONTROL vs pred_probe_split.py (t0-0.5): HC40 2,860 / 3,482, POOL50 41,361 / 49,841 ->",
      "PASS" if (res["HC40"]["p05"], res["HC40"]["keys"], res["POOL50"]["p05"], res["POOL50"]["keys"]) == (2860, 3482, 41361, 49841) else "FAIL")
