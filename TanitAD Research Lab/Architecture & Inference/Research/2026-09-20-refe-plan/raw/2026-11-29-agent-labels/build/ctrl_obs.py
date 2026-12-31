"""C-OBS: future agent boxes in my labels vs the navtest metric-cache observation (the agents the NAVSIM scorer collides with).
Run with the navsim venv python. Usage: ctrl_obs.py <lag> <n_logs> <tokens_per_log>"""
from __future__ import annotations
import sys, os, glob, json, lzma, pickle, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L
from shapely.geometry import Polygon

lag = int(sys.argv[1]); nlogs = int(sys.argv[2]); tpl = int(sys.argv[3])
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
dbs = {os.path.basename(p)[:-3]: p.replace(chr(92), '/') for p in glob.glob(root + '/**/*.db', recursive=True)}
MC = 'F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest'
logs = sorted(l for l in os.listdir(MC) if l in dbs)
rng = np.random.RandomState(0)
logs = [logs[i] for i in sorted(rng.choice(len(logs), min(nlogs, len(logs)), replace=False))]
AG = (0, 1, 2)


def poly(cx, cy, h, l, w):
    c, s = np.cos(h), np.sin(h)
    pts = [(cx + c * a - s * b, cy + s * a + c * b) for a, b in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]
    return Polygon(pts)


R = dict(lag=lag, tokens=0, logs=0, compared_obs=0, compared_filled=0, over_1e3_obs=0, over_1e3_filled=0, max_hausdorff_obs=0.0, max_hausdorff_filled=0.0, presence_mismatch=0, ego_pose_maxerr=0.0, ego_fut_note='n/a', cache_objects_not_at_t0=0)
for lg in logs:
    db = L.LogDB(dbs[lg]); R['logs'] += 1
    toks = sorted(os.listdir(MC + '/' + lg + '/unknown'))
    toks = [toks[i] for i in sorted(rng.choice(len(toks), min(tpl, len(toks)), replace=False))]
    for tk in toks:
        mc = pickle.loads(lzma.decompress(open(MC + '/' + lg + '/unknown/' + tk + '/metric_cache.pkl', 'rb').read()))
        tb = bytes.fromhex(tk)
        if tb not in db.idx:
            continue
        R['tokens'] += 1
        ego = mc.ego_state.rear_axle
        i0 = db.idx[tb]
        R['ego_pose_maxerr'] = max(R['ego_pose_maxerr'], abs(ego.x - db.ex[i0]), abs(ego.y - db.ey[i0]), abs(float(L.wrap(ego.heading - db.eyaw[i0]))))
        r = L.build_token(db, tb, lag=lag, clip=False)
        ob = mc.observation
        keys0 = {}
        for i in range(len(r['track'])):
            keys0[int(r['track'][i]).to_bytes(8, 'little').hex()] = i
        t0keys = set(k for k in ob[0].tokens if 'red_light' not in k)
        R['cache_objects_not_at_t0'] += len([k for k in ob[5].tokens if k not in keys0 and 'red_light' not in k]) if len(ob._occupancy_maps) > 5 else 0
        c, s = np.cos(ego.heading), np.sin(ego.heading)
        for key, i in keys0.items():
            if int(r['cls'][i]) not in AG:
                continue
            l, w = float(r['box'][i, 3]), float(r['box'][i, 4])
            for k in range(L.NF):
                st = 5 * (k + 1)
                if st >= len(ob._occupancy_maps):
                    continue
                m = ob[st]
                inc = key in m.tokens
                if r['sc_mask'][i, k] != inc:
                    R['presence_mismatch'] += 1
                if r['sc_mask'][i, k] and inc:
                    x, y, h = [float(v) for v in r['sc_fut'][i, k]]
                    gx, gy, gh = ego.x + c * x - s * y, ego.y + s * x + c * y, h + ego.heading
                    hd = poly(gx, gy, gh, l, w).hausdorff_distance(m[key])
                    kind = 'obs' if r['fmask'][i, k] else 'filled'
                    R['compared_' + kind] += 1; R['max_hausdorff_' + kind] = max(R['max_hausdorff_' + kind], float(hd))
                    if hd > 1e-3:
                        R['over_1e3_' + kind] += 1
    print(lg, R['tokens'], R['compared_obs'], R['compared_filled'], R['over_1e3_obs'], R['presence_mismatch'], flush=True)
R['PASS'] = bool(R['over_1e3_obs'] + R['over_1e3_filled'] == 0 and R['compared_obs'] > 0 and R['presence_mismatch'] == 0)
print(json.dumps(R))
open('E:/Projects/TanitAD-artifacts/agentlab/build/ctrl_obs_lag%d.json' % lag, 'w', encoding='utf-8').write(json.dumps(R, indent=1))
