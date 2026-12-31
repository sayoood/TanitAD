import os, json, hashlib, glob
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
st = json.load(open(H + '/build_stats.json'))
rows = {}
for p in sorted(glob.glob(H + '/label_store/*.npz')):
    lg = os.path.basename(p)[:-4]
    z = np.load(p)
    rows[lg] = dict(sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest(), bytes=os.path.getsize(p), tokens=int(len(z['tokens'])),
                    objects=int(len(z['track'])), seq_uniform=int(z['seq_uniform'].sum()), **{k: st[lg][k] for k in ('nonuniform_scene_end', 'nonuniform_timing')})
tot = {k: sum(r[k] for r in rows.values()) for k in ('bytes', 'tokens', 'objects', 'seq_uniform', 'nonuniform_scene_end', 'nonuniform_timing')}
tot['logs'] = len(rows)
json.dump(dict(tool='hc40_manifest/1', note='superset: every pickle frame token of the 27 HC40 logs without a nuPlan DB; calibration subset to be selected by token name',
               totals=tot, logs=rows), open(H + '/MANIFEST.json', 'w'), indent=1)
print(tot)
