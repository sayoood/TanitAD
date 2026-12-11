"""MM 2026-11-29 diagnostic for the C-OBS lag-0 FAIL (102 of 15,568 observed future boxes > 1e-3 m Hausdorff, max 3.59 m).
Same log/token sampling as ctrl_obs.py (rng seed 0, 25 logs x 3 tokens). For every mismatch, find which 20 Hz lidar frame near the chosen
one reproduces the cache box, and record speed, class, step, chosen-frame time offset. Usage: diag_obs.py (navsim venv python)."""
from __future__ import annotations
import sys, os, glob, json, lzma, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L

root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
dbs = {os.path.basename(p)[:-3]: p.replace(chr(92), '/') for p in glob.glob(root + '/**/*.db', recursive=True)}
MC = 'F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest'
logs = sorted(l for l in os.listdir(MC) if l in dbs)
rng = np.random.RandomState(0)
logs = [logs[i] for i in sorted(rng.choice(len(logs), min(25, len(logs)), replace=False))]
AG = (0, 1, 2)
rows = []
for lg in logs:
    db = L.LogDB(dbs[lg])
    toks = sorted(os.listdir(MC + '/' + lg + '/unknown'))
    toks = [toks[i] for i in sorted(rng.choice(len(toks), min(3, len(toks)), replace=False))]
    for tk in toks:
        mc = pickle.loads(lzma.decompress(open(MC + '/' + lg + '/unknown/' + tk + '/metric_cache.pkl', 'rb').read()))
        tb = bytes.fromhex(tk)
        if tb not in db.idx:
            continue
        ego = mc.ego_state.rear_axle
        i0 = db.idx[tb]
        r = L.build_token(db, tb, lag=0, clip=False)
        ob = mc.observation
        fidx = db.future_idx(i0, L.NX)
        c, s = np.cos(ego.heading), np.sin(ego.heading)
        for i in range(len(r['track'])):
            if int(r['cls'][i]) not in AG:
                continue
            key = int(r['track'][i]).to_bytes(8, 'little').hex()
            tbytes = int(r['track'][i]).to_bytes(8, 'little')
            for k in range(L.NF):
                st = 5 * (k + 1)
                if st >= len(ob._occupancy_maps) or not (r['sc_mask'][i, k] and r['fmask'][i, k]):
                    continue
                m = ob[st]
                if key not in m.tokens:
                    continue
                pg = m[key]
                cx, cy = pg.centroid.x, pg.centroid.y
                x, y, h = [float(v) for v in r['sc_fut'][i, k]]
                gx, gy = ego.x + c * x - s * y, ego.y + s * x + c * y
                d0 = float(np.hypot(gx - cx, gy - cy))
                if d0 <= 1e-3:
                    continue
                j = fidx[k]
                best = None
                for off in range(-4, 5):
                    jj = j + off
                    if 0 <= jj < len(db.tok):
                        f = db.frame(jj)
                        if tbytes in f:
                            g = f[tbytes][2]
                            dd = float(np.hypot(g[0] - cx, g[1] - cy))
                            if best is None or dd < best[1]:
                                best = (off, dd)
                vx, vy = float(r['box'][i, 6]), float(r['box'][i, 7])
                # interpolated? the 2 Hz frames before/after in the cache are what NAVSIM interpolated between when the track was absent
                rows.append(dict(log=lg, tok=tk, trk=key, cls=int(r['cls'][i]), k=k + 1, d_center=round(d0, 4),
                                 speed0=round(float(np.hypot(vx, vy)), 2), dt_ms=round((int(db.ts[j]) - int(db.ts[i0]) - (k + 1) * L.STEP_US) / 1000, 1),
                                 best_off=None if best is None else best[0], best_d=None if best is None else round(best[1], 4),
                                 n_obs=int(r['n_obs'][i]), fm=''.join('1' if v else '0' for v in r['fmask'][i])))
print(len(rows))
json.dump(rows, open('E:/Projects/TanitAD-artifacts/agentlab/build/diag_obs.json', 'w'), indent=0)
from collections import Counter
print('best_off', Counter(r['best_off'] for r in rows))
print('cls', Counter(r['cls'] for r in rows), 'k', Counter(r['k'] for r in rows))
print('logs', Counter(r['log'] for r in rows).most_common(8))
print('tokens', Counter((r['log'], r['tok']) for r in rows).most_common(8))
for r in sorted(rows, key=lambda r: -r['d_center'])[:12]:
    print(r)
