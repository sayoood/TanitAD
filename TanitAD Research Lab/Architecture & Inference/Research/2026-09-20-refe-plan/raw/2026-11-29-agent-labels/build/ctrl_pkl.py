"""C-PKL: t0 labels vs OpenScene pickle anns (HC40 logs that have a DB). Usage: ctrl_pkl.py <lag> [max_logs]"""
from __future__ import annotations
import sys, os, glob, pickle, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import label_lib as L

lag = int(sys.argv[1]); maxlogs = int(sys.argv[2]) if len(sys.argv) > 2 else 99
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
dbs = {os.path.basename(p)[:-3]: p.replace(chr(92), '/') for p in glob.glob(root + '/**/*.db', recursive=True)}
pk = sorted(os.path.basename(p)[:-4] for p in glob.glob('F:/vdactrk_trk_hc40/navsim_logs/trainval/*.pkl'))
pk = [l for l in pk if l in dbs][:maxlogs]
tot = dict(frames=0, pkl_objs=0, matched=0, unmatched_pkl=0, label_only_in_pkl_extent=0, frames_missing_token=0)
maxerr = dict(x=0, y=0, yaw=0, l=0, w=0, vx=0, vy=0); nbad = 0
for lg in pk:
    t0 = time.time()
    db = L.LogDB(dbs[lg])
    frames = pickle.load(open('F:/vdactrk_trk_hc40/navsim_logs/trainval/' + lg + '.pkl', 'rb'))
    for fr in frames:
        tot['frames'] += 1
        tb = bytes.fromhex(fr['token'])
        if tb not in db.idx:
            tot['frames_missing_token'] += 1; continue
        # clip=False so any pickle object can be matched; extent check is reported separately
        r = L.build_token(db, tb, lag=lag, clip=False)
        lab = {int(t): i for i, t in enumerate(r['track'])}
        a = fr['anns']
        for k in range(len(a['track_tokens'])):
            tot['pkl_objs'] += 1
            key = int.from_bytes(bytes.fromhex(a['track_tokens'][k]), 'little')
            i = lab.get(key)
            if i is None:
                tot['unmatched_pkl'] += 1; continue
            tot['matched'] += 1
            g = a['gt_boxes'][k]; v = a['gt_velocity_3d'][k]; b = r['box'][i]
            e = dict(x=abs(b[0] - g[0]), y=abs(b[1] - g[1]), yaw=abs(L.wrap(b[2] - g[6])), l=abs(b[3] - g[3]), w=abs(b[4] - g[4]), vx=abs(b[6] - v[0]), vy=abs(b[7] - v[1]))
            for kk in e:
                maxerr[kk] = max(maxerr[kk], float(e[kk]))
            if max(e.values()) > 1e-3:
                nbad += 1
        # label objects (in the 80x40 extent) with no pickle object
        pk_set = set(int.from_bytes(bytes.fromhex(t), 'little') for t in a['track_tokens'])
        for i, t in enumerate(r['track']):
            bx = r['box'][i]
            if abs(bx[0]) <= 80 and abs(bx[1]) <= 40 and int(t) not in pk_set:
                tot['label_only_in_pkl_extent'] += 1
    print(lg, 'done', round(time.time() - t0, 1), 's', flush=True)
res = dict(lag=lag, logs=len(pk), **tot, matched_over_1e3=nbad, maxerr={k: round(v, 6) for k, v in maxerr.items()}, PASS=(nbad == 0 and tot['unmatched_pkl'] == 0 and tot['matched'] > 0))
print(json.dumps(res))
open('E:/Projects/TanitAD-artifacts/agentlab/build/ctrl_pkl_lag%d.json' % lag, 'w', encoding='utf-8').write(json.dumps(res, indent=1))
