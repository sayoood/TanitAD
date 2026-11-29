"""build_hc40.py -- agent labels for the HC40 logs that have NO nuPlan DB, from their OpenScene pickles.
Token set: EVERY frame token of the pickle (SUPERSET of the HC40 calibration tokens). The authoritative calibration token list is the
VDAC-TRK frame index (F:/vdactrk_meta/frame_index_564.json); this agent was not permitted to read it, so the store is a superset and the
consumer selects its tokens by name (npz `tokens`). Selection rule of the DB store (frame-index tokens) is irregular, not derivable.
Output: agentlab/hc40/label_store/<log>.npz (label_lib schema + `seq_uniform` bool[n_tokens]) and build_stats.json.
Usage: build_hc40.py [max_logs]     (resumable; CPU; one log at a time)
"""
from __future__ import annotations
import os, sys, glob, json, time, ctypes
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hc40_lib as H

try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
except Exception:
    pass
PKL = 'F:/vdactrk_trk_hc40/navsim_logs/trainval/'
DBSTORE = 'E:/Projects/TanitAD-artifacts/agentlab/label_store/'
OUT = HERE + '/label_store/'
os.makedirs(OUT, exist_ok=True)
maxlogs = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 9
logs = sorted(os.path.basename(p)[:-4] for p in glob.glob(PKL + '*.pkl'))
nodb = [l for l in logs if not os.path.exists(DBSTORE + l + '.npz')]
print('pickles', len(logs), 'without DB store', len(nodb), flush=True)
stats = json.load(open(HERE + '/build_stats.json')) if os.path.exists(HERE + '/build_stats.json') else {}
done = 0
for lg in nodb[:maxlogs]:
    out = OUT + lg + '.npz'
    if os.path.exists(out):
        continue
    t0 = time.time()
    seq = H.PklSeq(PKL + lg + '.pkl')
    toks = list(seq.tok)
    d = H.build_log(seq, toks)
    # why a token is non-uniform: fewer than 10 same-scene successors vs a timing offset > 25 ms
    short = tim = 0
    for i in range(len(seq)):
        f, u = seq.future_idx(i)
        if not u:
            if -1 in f:
                short += 1
            else:
                tim += 1
    tmp = out + '.tmp.npz'
    np.savez_compressed(tmp, **d)
    os.replace(tmp, out)
    stats[lg] = dict(tokens=len(toks), objects=int(len(d['track'])), uniform=int(d['seq_uniform'].sum()), nonuniform_scene_end=short,
                     nonuniform_timing=tim, frames=len(seq))
    json.dump(stats, open(HERE + '/build_stats.json', 'w'), indent=1)
    done += 1
    print(lg, stats[lg], 'MB', round(os.path.getsize(out) / 1e6, 2), 's', round(time.time() - t0, 1), flush=True)
    del seq, d
print('BUILD_DONE new', done, flush=True)
