"""det_labels2.py -- MM 4a3d05 2026-12-21 (lever 1, PREREG_DETFIT.md sha256 55a84590). CPU, on Thor. det_labels.py's conversion unchanged
(gt_boxes (cx, cy, cz, l, w, h, yaw), ego frame; vehicle -> automobile, pedestrian -> person, bicycle -> rider; others dropped), but it opens
ONLY the logs that hold a wanted token (the token file's `token_log`), because trainval has 1,310 logs. The log index is still the position
in the sorted list of ALL logs, so it is comparable with det_labels.py's.
usage: det_labels2.py <logs dir> <out.json> <tokens.json with tokens + token_log>
Output: {token: {"log": <log index>, "boxes": [[cx, cy, yaw, l, w, cls], ...]}} -- log indices, never log names.
"""
import glob
import json
import math
import os
import pickle
import sys

CLASS_MAP = {"vehicle": "automobile", "pedestrian": "person", "bicycle": "rider"}
logs, out, tf = sys.argv[1], sys.argv[2], sys.argv[3]
T = json.load(open(tf))
want = set(T["tokens"])
need = {str(v) for v in T["token_log"].values()}
res = {}
allp = sorted(glob.glob(os.path.join(logs, "*.pkl")))
opened = 0
for li, p in enumerate(allp):
    if os.path.splitext(os.path.basename(p))[0] not in need:
        continue
    opened += 1
    frames = pickle.load(open(p, "rb"))
    for fr in frames:
        t = fr.get("token")
        if t not in want:
            continue
        an = fr.get("anns") or {}
        boxes, names = an.get("gt_boxes", []), list(an.get("gt_names", []))
        if len(boxes) != len(names):
            sys.exit(f"[det-labels2] anns length mismatch at log {li}")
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
print(f"ZZLAB2 logs_opened {opened} of {len(need)} scenes {len(res)} of {len(want)} missing {len(miss)} boxes {sum(len(v['boxes']) for v in res.values())}")
