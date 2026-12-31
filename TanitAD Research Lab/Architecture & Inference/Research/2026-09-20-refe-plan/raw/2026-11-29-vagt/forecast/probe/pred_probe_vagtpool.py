"""MM 2026-12-01: 3-frame readiness (t0, t0-0.5 s, t0-1.0 s) of VAGT's OWN training keys (the label-store tokens of the
(POOL50 - HC40) store logs, = vagt_train.StoreKeyIndex; CONTROL: must total 22,582 = vagt_gate.POOL_KEYS) and of the HC40
calibration list (HC40_VAGT_TOKENS.txt, 3,482). Rules = pred_probe10.py: a predecessor is on disk iff it is a frame-index key
(DB logs: within 60 ms of t0-0.5 s / t0-1.0 s by lidar_pc timestamps; no-DB logs: OpenScene pickle order).
  python pred_probe_vagtpool.py <nuplan splits root>
"""
import json, os, sqlite3, sys
import numpy as np
A = "E:/Projects/TanitAD-artifacts"
sys.path.insert(0, f"{A}/vagt/build")
import vagt_labels as VL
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
def flags_for(log, toks):
    keys = idx.get(log, [])
    ks = set(keys)
    if log in nodb:
        order = list(json.load(open(f"F:/vdactrk_frames/_fetch/meta/{log}.json", encoding="utf-8")).keys())
        pos = {k: i for i, k in enumerate(order)}
        return [(t in pos and pos[t] > 0 and order[pos[t] - 1] in ks, t in pos and pos[t] > 1 and order[pos[t] - 2] in ks) for t in toks]
    c = sqlite3.connect(f"file:{db_path(log)}?mode=ro", uri=True)
    ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
    c.close()
    kt = np.sort(np.array([ts[k] for k in keys], np.int64))
    return [(near(kt, ts[t] - 500000), near(kt, ts[t] - 1000000)) for t in toks]
res = {}
pool_logs = sorted((pool - hc40) & set(VL.list_logs()))
r = {"logs": len(pool_logs), "keys": 0, "p05": 0, "p10": 0, "both": 0, "logs_with_zero_ready": 0}
for lg in pool_logs:
    toks = sorted(VL.log_tokens(lg))
    f = flags_for(lg, toks)
    r["keys"] += len(toks); r["p05"] += sum(a for a, _ in f); r["p10"] += sum(b for _, b in f); b = sum(a and b for a, b in f); r["both"] += b
    r["logs_with_zero_ready"] += (b == 0)
res["VAGT_train_pool"] = r
hl = [l.split() for l in open(f"{A}/vagt/card/HC40_VAGT_TOKENS.txt") if l.strip()]
by = {}
for lg, t in hl:
    by.setdefault(lg, []).append(t)
h = {"logs": len(by), "keys": 0, "p05": 0, "p10": 0, "both": 0, "logs_with_zero_ready": 0}
for lg, toks in by.items():
    f = flags_for(lg, toks)
    h["keys"] += len(toks); h["p05"] += sum(a for a, _ in f); h["p10"] += sum(b for _, b in f); b = sum(a and b for a, b in f); h["both"] += b
    h["logs_with_zero_ready"] += (b == 0)
res["HC40_VAGT_TOKENS"] = h
for k, v in res.items():
    n = max(v["keys"], 1)
    print(f"{k}: logs {v['logs']} keys {v['keys']} | t0-0.5 {v['p05']} ({v['p05']/n:.4f}) | t0-1.0 {v['p10']} ({v['p10']/n:.4f}) | both {v['both']} ({v['both']/n:.4f}) | logs with 0 ready {v['logs_with_zero_ready']}")
print("CONTROL VAGT pool keys == 22,582 (vagt_gate.POOL_KEYS):", "PASS" if res["VAGT_train_pool"]["keys"] == 22582 else "FAIL")
print("CONTROL HC40 list == 3,482 tokens / 40 logs:", "PASS" if (h["keys"], h["logs"]) == (3482, 40) else "FAIL")
