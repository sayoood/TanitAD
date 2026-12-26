"""MM 2026-12-01: do the VDAC-TRK frames on F: include each key's t0-0.5 s predecessor?
Pickle-order logs (_fetch/meta, written by vdf_meta.py in OpenScene frame order) give the predecessor as the previous token.
The 2 Hz spacing is checked on the verify logs, which also have a local nuPlan DB (lidar_pc timestamps)."""
import json, os, sqlite3, sys
import numpy as np
FIDX = "F:/vdactrk_meta/frame_index_564.json"
FM = "F:/vdactrk_frames/_fetch/meta"
FR = "F:/vdactrk_frames"
DB_ROOT = sys.argv[1]
idx = json.load(open(FIDX, encoding="utf-8"))["logs"]
nodb = {x.strip() for x in open("F:/vdactrk_frames/_fetch/logs_nodb.txt") if x.strip()}
ver = [x.strip() for x in open("F:/vdactrk_frames/_fetch/logs_verify.txt") if x.strip()]
def db_path(log):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(DB_ROOT, sub, f"{log}.db")
        if os.path.exists(p):
            return p
# 1) spacing of consecutive pickle-order tokens on the verify logs (DB timestamps)
gaps = []
for log in ver:
    p = db_path(log); mf = f"{FM}/{log}.json"
    if not p or not os.path.exists(mf):
        continue
    order = list(json.load(open(mf, encoding="utf-8")).keys())
    c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall()); c.close()
    t = np.array([ts[k] for k in order if k in ts], np.int64)
    gaps.append(np.diff(t) / 1e6)
g = np.concatenate(gaps) if gaps else np.array([])
print("verify logs with DB:", len(gaps), "consecutive gaps n", g.size,
      "median %.4f s, p05 %.4f, p95 %.4f, frac in [0.45,0.55] %.4f, negative %d" % (np.median(g), np.percentile(g, 5), np.percentile(g, 95), np.mean((g > 0.45) & (g < 0.55)), int((g < 0).sum())) if g.size else "none")
# 2) predecessor coverage on pickle-order logs
nk = npk = nfirst = nphys = nmeta = 0; logs = 0; per_log = []
for log, keys in idx.items():
    if log not in nodb:
        continue
    mf = f"{FM}/{log}.json"
    if not os.path.exists(mf):
        continue
    meta = json.load(open(mf, encoding="utf-8")); order = list(meta.keys()); pos = {k: i for i, k in enumerate(order)}
    ks = set(keys); logs += 1; hit = 0
    for k in keys:
        nk += 1; i = pos.get(k)
        if i is None:
            continue
        nmeta += 1
        if i == 0:
            nfirst += 1; continue
        pr = order[i - 1]
        if pr in ks:
            npk += 1; hit += 1
        if os.path.exists(os.path.join(FR, meta[pr]["CAM_F0"])):
            nphys += 1
    per_log.append((hit, len(keys), len(order)))
print("pickle-order logs", logs, "keys", nk, "in meta", nmeta, "first-in-log", nfirst)
print("predecessor is itself a key: %d / %d = %.4f" % (npk, nk, npk / max(nk, 1)))
print("predecessor CAM_F0 jpg present on F:: %d / %d = %.4f" % (nphys, nk, nphys / max(nk, 1)))
pl = np.array(per_log, float)
print("keys per log median %.0f, meta frames per log median %.0f, key share of frames median %.3f" % (np.median(pl[:, 1]), np.median(pl[:, 2]), np.median(pl[:, 1] / pl[:, 2])))
