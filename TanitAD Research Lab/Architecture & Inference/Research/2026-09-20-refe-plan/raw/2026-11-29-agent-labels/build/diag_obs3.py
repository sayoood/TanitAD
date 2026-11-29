"""MM 2026-11-29: the OpenScene frame sequence around the C-OBS-failing token. Prints each pickle frame's timestamp and lidar token
relative to the token frame, and whether each pickle frame's token is a DB lidar_pc at the expected +10*k index."""
import sys, os, glob, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_lib as L

lg, tk = '2021.06.03.17.06.58_veh-35_02943_03220', 'bcccfa73a6845d11'
P = 'F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/' + lg + '.pkl'
fr = pickle.load(open(P, 'rb'))
toks = [f['token'] for f in fr]
j0 = toks.index(tk)
root = 'E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits'
db = L.LogDB([p.replace(chr(92), '/') for p in glob.glob(root + '/**/' + lg + '.db', recursive=True)][0])
i0 = db.idx[bytes.fromhex(tk)]
print('pickle frames', len(fr), 'token at', j0)
for j in range(max(0, j0 - 1), min(len(fr), j0 + 11)):
    t = fr[j]['token']; b = bytes.fromhex(t)
    di = db.idx.get(b, None)
    print(j - j0, t, 'ts_rel_s %.3f' % ((fr[j]['timestamp'] - fr[j0]['timestamp']) / 1e6), 'db_idx_off', None if di is None else di - i0)
