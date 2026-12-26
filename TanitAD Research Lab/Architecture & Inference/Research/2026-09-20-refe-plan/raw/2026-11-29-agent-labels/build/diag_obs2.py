"""MM 2026-11-29: is the single C-OBS-failing token (bcccfa73a6845d11) a lidar time gap, and does INDEX-based 2 Hz stepping
(every 10th lidar_pc, OpenScene-style) reproduce the cache where TIME-based stepping (nearest to +k*0.5 s) does not?"""
import sys, os, glob, lzma, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L

lg, tk = '2021.06.03.17.06.58_veh-35_02943_03220', 'bcccfa73a6845d11'
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
db = L.LogDB([p.replace(chr(92), '/') for p in glob.glob(root + '/**/' + lg + '.db', recursive=True)][0])
MC = 'F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest'
mc = pickle.loads(lzma.decompress(open(MC + '/' + lg + '/unknown/' + tk + '/metric_cache.pkl', 'rb').read()))
i0 = db.idx[bytes.fromhex(tk)]
dts = np.diff(db.ts[i0:i0 + 120]) / 1000.0
print('lidar dt ms after i0: min %.1f max %.1f; gaps > 75 ms at offsets' % (dts.min(), dts.max()), [(int(j), round(float(dts[j]), 1)) for j in np.where(dts > 75)[0]])
tf = db.future_idx(i0, L.NX)
print('time-based idx offsets', [j - i0 for j in tf])
print('index-based times s', [round((int(db.ts[i0 + 10 * k]) - int(db.ts[i0])) / 1e6, 3) for k in range(1, 11)])
ob = mc.observation
f0 = db.frame(i0)
for name, idxs in (('time', tf), ('index', [i0 + 10 * k for k in range(1, 11)])):
    worst, n = 0.0, 0
    for k in range(1, 9):
        j = idxs[k - 1]
        f = db.frame(j); m = ob[5 * k]
        for t, v in f0.items():
            key = t.hex()
            if v[0] not in (0, 1, 2) or key not in m.tokens or t not in f:
                continue
            g = f[t][2]; pg = m[key]
            d = float(np.hypot(g[0] - pg.centroid.x, g[1] - pg.centroid.y)); worst = max(worst, d); n += 1
    print(name, 'compared', n, 'max centre err m %.4f' % worst)
