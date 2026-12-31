"""C-OBS-v2 (MM 2026-11-29). Written AFTER C-OBS (ctrl_obs.py) read FAIL and its root cause was found; C-OBS stays FAILED as written.
Root cause (MEASURED, diag_obs*.py): all 102 failing boxes are ONE token (2021.06.03.17.06.58_veh-35_02943_03220 / bcccfa73a6845d11), steps 6-8.
The OpenScene pickle drops the +3.0 s frame (pickle frame 6 = DB lidar index +70 = +3.499 s), and NAVSIM's metric cache indexes the scene's
2 Hz frames as k*0.5 s without reading timestamps. The store follows true time (nearest lidar_pc to +k*0.5 s), which is physically right.

This control asks the narrower question: given the SAME frame sequence the scorer used, does label_lib reproduce the scorer's boxes?
The future frame indices come from the navtest pickle (frames j0+1..j0+10 mapped to DB lidar_pc indices) instead of from time.
Committed before the run:
  PASS iff over_1e3_obs + over_1e3_filled == 0 and presence_mismatch == 0 and compared_obs > 0, on the same 25 logs x 3 tokens (rng seed 0);
  the lag-1 arm must FAIL (lag shifts t0 by one 20 Hz frame; the future indices shift with it).
Also reports, over EVERY navtest metric-cache token with a pickle: how many have a non-uniform 2 Hz future (any of the next 10 pickle frames
off its k*0.5 s slot by > 25 ms) - the share of navtest tokens whose scorer observation is time-shifted.
Usage: ctrl_obs_v2.py <lag>   (navsim venv python)"""
from __future__ import annotations
import sys, os, glob, json, lzma, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L
from shapely.geometry import Polygon

lag = int(sys.argv[1])
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
dbs = {os.path.basename(p)[:-3]: p.replace(chr(92), '/') for p in glob.glob(root + '/**/*.db', recursive=True)}
MC = 'F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest'
PK = 'F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/'
all_logs = sorted(l for l in os.listdir(MC) if l in dbs)
rng = np.random.RandomState(0)
logs = [all_logs[i] for i in sorted(rng.choice(len(all_logs), min(25, len(all_logs)), replace=False))]
AG = (0, 1, 2)


def poly(cx, cy, h, l, w):
    c, s = np.cos(h), np.sin(h)
    return Polygon([(cx + c * a - s * b, cy + s * a + c * b) for a, b in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))])


def pickle_seq(lg):
    fr = pickle.load(open(PK + lg + '.pkl', 'rb'))
    return [f['token'] for f in fr], np.array([f['timestamp'] for f in fr], np.int64)


R = dict(lag=lag, tokens=0, logs=0, compared_obs=0, compared_filled=0, over_1e3_obs=0, over_1e3_filled=0, max_hausdorff_obs=0.0,
         max_hausdorff_filled=0.0, presence_mismatch=0, seq_unmapped=0)
for lg in logs:
    db = L.LogDB(dbs[lg]); R['logs'] += 1
    ptok, pts = pickle_seq(lg); pidx = {t: j for j, t in enumerate(ptok)}
    toks = sorted(os.listdir(MC + '/' + lg + '/unknown'))
    toks = [toks[i] for i in sorted(rng.choice(len(toks), min(3, len(toks)), replace=False))]
    for tk in toks:
        mc = pickle.loads(lzma.decompress(open(MC + '/' + lg + '/unknown/' + tk + '/metric_cache.pkl', 'rb').read()))
        tb = bytes.fromhex(tk)
        if tb not in db.idx or tk not in pidx:
            continue
        j0 = pidx[tk]
        seq = []
        for k in range(1, L.NX + 1):
            jj = j0 + k
            seq.append(db.idx.get(bytes.fromhex(ptok[jj]), -1) + lag if jj < len(ptok) and bytes.fromhex(ptok[jj]) in db.idx else -1)
        if any(s < 0 for s in seq):
            R['seq_unmapped'] += 1
        seq = [min(s, len(db.tok) - 1) if s >= 0 else -1 for s in seq]
        orig = db.future_idx
        db.future_idx = lambda i0, n=L.NF, _s=seq: _s[:n]
        try:
            r = L.build_token(db, tb, lag=lag, clip=False)
        finally:
            db.future_idx = orig
        R['tokens'] += 1
        ego = mc.ego_state.rear_axle; ob = mc.observation
        c, s = np.cos(ego.heading), np.sin(ego.heading)
        for i in range(len(r['track'])):
            if int(r['cls'][i]) not in AG:
                continue
            key = int(r['track'][i]).to_bytes(8, 'little').hex()
            l, w = float(r['box'][i, 3]), float(r['box'][i, 4])
            for k in range(L.NF):
                st = 5 * (k + 1)
                if st >= len(ob._occupancy_maps):
                    continue
                m = ob[st]; inc = key in m.tokens
                if r['sc_mask'][i, k] != inc:
                    R['presence_mismatch'] += 1
                if r['sc_mask'][i, k] and inc:
                    x, y, h = [float(v) for v in r['sc_fut'][i, k]]
                    hd = poly(ego.x + c * x - s * y, ego.y + s * x + c * y, h + ego.heading, l, w).hausdorff_distance(m[key])
                    kind = 'obs' if r['fmask'][i, k] else 'filled'
                    R['compared_' + kind] += 1; R['max_hausdorff_' + kind] = max(R['max_hausdorff_' + kind], float(hd))
                    if hd > 1e-3:
                        R['over_1e3_' + kind] += 1
    print(lg, R['tokens'], R['compared_obs'], R['over_1e3_obs'], R['presence_mismatch'], flush=True)
R['PASS'] = bool(R['over_1e3_obs'] + R['over_1e3_filled'] == 0 and R['compared_obs'] > 0 and R['presence_mismatch'] == 0)
if lag == 0:
    nt, nbad, bad_logs, exs = 0, 0, set(), []
    for lg in sorted(os.listdir(MC)):
        if not os.path.exists(PK + lg + '.pkl'):
            continue
        ptok, pts = pickle_seq(lg); pidx = {t: j for j, t in enumerate(ptok)}
        for tk in os.listdir(MC + '/' + lg + '/unknown'):
            if tk not in pidx:
                continue
            j0 = pidx[tk]; nt += 1
            ok = all(j0 + k < len(ptok) and abs(int(pts[j0 + k] - pts[j0]) - k * 500000) <= 25000 for k in range(1, 11))
            if not ok:
                nbad += 1; bad_logs.add(lg)
                if len(exs) < 10:
                    exs.append([lg, tk])
    R['navtest_tokens_checked'] = nt; R['navtest_tokens_time_shifted'] = nbad; R['navtest_logs_with_shift'] = len(bad_logs); R['examples'] = exs
print(json.dumps(R))
open('E:/Projects/TanitAD-artifacts/agentlab/build/ctrl_obs_v2_lag%d.json' % lag, 'w', encoding='utf-8').write(json.dumps(R, indent=1))
