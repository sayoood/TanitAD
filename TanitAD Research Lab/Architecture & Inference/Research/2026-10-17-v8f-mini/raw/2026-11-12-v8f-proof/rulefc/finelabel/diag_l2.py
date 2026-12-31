"""diag_l2.py -- card PREREG_V8F_PROOF_ADD172: why control l2 (eval presence agreement) fails. Names nothing; label side only.
  python -I diag_l2.py <lead_eval139.npz> <join_eval141.npz> <STORE_MANIFEST.jsonl> <out.json>"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "leadspeed"), HERE):
    sys.path.insert(0, os.path.abspath(_p))
import finelabel as FL  # noqa: E402
import leadspeed as L  # noqa: E402

ze = np.load(sys.argv[1], allow_pickle=True)
J = np.load(sys.argv[2], allow_pickle=True)
man = [json.loads(x) for x in open(sys.argv[3], encoding="utf-8") if x.strip()]
rows_e = FL.rows_by_clip(ze["sha12"])
jclip = [str(c) for c in J["clip"]]
out = {"join_only": 0, "fine_only": 0, "both": 0, "neither": 0, "fine_only_join_has0": 0, "fine_only_join_lead_valid": {}, "fine_only_gap_m": [],
       "join_only_reason": {}, "clips_with_fine_only": 0, "fine_only_by_clip_top": []}
per_clip = []
for r in man:
    if r["split"] != "eval":
        continue
    ix = rows_e.get(r["sha12"])
    if ix is None:
        continue
    T = int(r["T"])
    ci = jclip.index(r["clip"])
    o, n = int(J["off"][ci]), int(J["n"][ci])
    lvr = np.asarray(J["lead_valid"][o:o + n])
    hv = np.asarray(J["has"][o:o + n]).astype(int)
    lg = np.asarray(J["lead_gap"][o:o + n], np.float64)
    pc, gc, _ = L.token_labels(2 * np.arange(n), hv, (lvr == 1).astype(int), lg, T)
    pf, gf, _ = FL.fine_labels(ze["k"][ix], ze["has"][ix], ze["lead"][ix], ze["gap"][ix], T)
    fo = pf & ~pc
    jo = pc & ~pf
    out["both"] += int((pc & pf).sum()); out["neither"] += int((~pc & ~pf).sum())
    out["fine_only"] += int(fo.sum()); out["join_only"] += int(jo.sum())
    out["fine_only_join_has0"] += int((fo & (hv[:T] == 0)).sum())
    for v in lvr[:T][fo]:
        out["fine_only_join_lead_valid"][str(int(v))] = out["fine_only_join_lead_valid"].get(str(int(v)), 0) + 1
    out["fine_only_gap_m"] += [float(x) for x in gf[fo]]
    out["fine_only_join_gap_finite"] = out.get("fine_only_join_gap_finite", 0) + int(np.isfinite(lg[:T][fo]).sum())
    out["fine_only_gap_equal_001"] = out.get("fine_only_gap_equal_001", 0) + int((np.abs(lg[:T][fo] - gf[fo]) <= 0.01).sum())
    if fo.any():
        out["clips_with_fine_only"] += 1
        per_clip.append((int(fo.sum()), r["clip"]))
gm = np.asarray(out.pop("fine_only_gap_m"))
out["fine_only_gap_quantiles_m"] = [float(np.quantile(gm, q)) for q in (0, 0.1, 0.5, 0.9, 1.0)] if len(gm) else []
out["fine_only_by_clip_top"] = sorted(per_clip, reverse=True)[:10]
json.dump(out, open(sys.argv[4], "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))
