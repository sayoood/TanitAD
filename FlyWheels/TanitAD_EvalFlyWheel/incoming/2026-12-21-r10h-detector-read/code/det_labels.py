"""det_labels.py -- MM 4a3d05 2026-12-21 (detector read, PREREG_DETREAD.md sha256 6798c779). CPU, on Thor: the NavSim test-log labels of the
wanted navtest scenes, converted exactly as the training join (nt_joins.py agents_of_frame): gt_boxes = (cx, cy, cz, l, w, h, yaw) in the
ego frame; vehicle -> automobile, pedestrian -> person, bicycle -> rider, every other class dropped. No scope cut here (the scorer applies it).
usage: det_labels.py <logs dir> <out.json> <tokens.json> [<tokens.json> ...]
Output: {token: {"log": <log index>, "boxes": [[cx, cy, yaw, l, w, cls], ...]}} -- log indices, never log names.
"""
import glob
import json
import math
import os
import pickle
import sys

CLASS_MAP = {"vehicle": "automobile", "pedestrian": "person", "bicycle": "rider"}
logs, out = sys.argv[1], sys.argv[2]
want = set()
for f in sys.argv[3:]:
    want |= set(json.load(open(f))["tokens"])
res = {}
for li, p in enumerate(sorted(glob.glob(os.path.join(logs, "*.pkl")))):
    frames = pickle.load(open(p, "rb"))
    for fr in frames:
        t = fr.get("token")
        if t not in want:
            continue
        an = fr.get("anns") or {}
        boxes, names = an.get("gt_boxes", []), list(an.get("gt_names", []))
        if len(boxes) != len(names):
            sys.exit(f"[det-labels] anns length mismatch at log {li}")
        bx = []
        for b, nm in zip(boxes, names):
            cls = CLASS_MAP.get(str(nm))
            if cls is None:
                continue
            cx, cy, cz, l, w, h, yaw = (float(v) for v in b)
            if all(math.isfinite(v) for v in (cx, cy, l, w, yaw)):
                bx.append([round(cx, 4), round(cy, 4), round(yaw, 5), round(l, 3), round(w, 3), cls])
        res[t] = {"log": li, "boxes": bx}
miss = sorted(want - set(res))
json.dump(res, open(out, "w"))
print(f"ZZLAB scenes {len(res)} of {len(want)} missing {len(miss)} boxes {sum(len(v['boxes']) for v in res.values())}")
