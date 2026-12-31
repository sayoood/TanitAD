"""Build the agent label store. Resumable per log. Usage: build_all.py [max_logs]  (CPU, single process)"""
from __future__ import annotations
import sys, os, glob, json, time, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L

OUT = 'E:/Projects/TanitAD-artifacts/agentlab/label_store'
os.makedirs(OUT, exist_ok=True)
maxlogs = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
fi = json.load(open('F:/vdactrk_meta/frame_index_564.json', encoding='utf-8'))['logs']
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
dbs = {os.path.basename(p)[:-3]: p.replace(chr(92), '/') for p in glob.glob(root + '/**/*.db', recursive=True)}
logs = sorted(l for l in fi if l in dbs)
print('logs with DB', len(logs), flush=True)
t00 = time.time(); done = 0
for lg in logs[:maxlogs]:
    out = OUT + '/' + lg + '.npz'
    if os.path.exists(out):
        continue
    t0 = time.time()
    db = L.LogDB(dbs[lg])
    toks = sorted(fi[lg].keys())
    d = L.build_log(db, toks)
    tmp = out + '.tmp.npz'
    np.savez_compressed(tmp, **d)
    os.replace(tmp, out)
    done += 1
    print(lg, 'tokens', len(toks), 'objs', len(d['track']), 'MB', round(os.path.getsize(out) / 1e6, 2), 's', round(time.time() - t0, 1), flush=True)
print('BUILD_DONE new', done, 'wall', round(time.time() - t00), flush=True)
if maxlogs >= len(logs):
    open('E:/Projects/TanitAD-artifacts/agentlab/BUILD_DONE', 'w', encoding='utf-8').write('done %d logs\n' % len(logs))
