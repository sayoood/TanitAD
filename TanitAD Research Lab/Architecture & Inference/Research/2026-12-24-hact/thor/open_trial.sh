#!/bin/bash
# open_trial.sh: planner step and packing of open_chain.sh once on the rehearsal's 58 recorded moments, whose plans and true scores are stored (pack2_r1s0.npz). Waits for the machine's lock, about two minutes of GPU, no download. Last line ZZOPEN_TRIAL OK or NOT OK; the chain does not run its planner step without the OK.
. /home/nvidia/hact/env.sh; S=$H/open; R=$S/reh; o=$R/w/run/cam_902; mkdir -p $R/keep; export Q=95 PYTHONDONTWRITEBYTECODE=1
bash $S/open_fan.sh $o 2 || { echo "ZZOPEN_TRIAL NOT OK planner step"; exit 1; }; bash $H/sim/sim_keep.sh cam_902 $o $R/keep || { echo "ZZOPEN_TRIAL NOT OK packing"; exit 1; }
CUDA_VISIBLE_DEVICES= $PY - <<'PY' || echo "ZZOPEN_TRIAL NOT OK comparison"
import numpy as np
a, b = np.load("/home/nvidia/hact/open/reh/keep/cam_902.pack.npz"), np.load("/home/nvidia/hact/work2/pack2_r1s0.npz"); at = {t: i for i, t in enumerate(b["token"].astype(str).tolist())}; t = a["token"].astype(str).tolist(); j = np.array([at[x] for x in t]); out = {}
for k in a.files:
    if k in b.files and a[k].shape[:1] == (len(t),) and k not in ("frames",):
        x, y = a[k], b[k][j]
        out[k] = "other shape" if x.shape != y.shape else round(float(np.abs(x.astype(float) - y.astype(float)).max()), 5) if x.dtype.kind in "fiub" and not np.isnan(x.astype(float)).any() else bool(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))
print("largest difference to the stored scenes:", out); T, U = a["terms"][..., -1].astype(float), b["terms"][j][..., -1].astype(float); same = float((np.abs(T - U) < .005).mean()); ok = len(t) >= 57 and T.shape == U.shape and same > .98 and abs(T.max(1) - U.max(1)).mean() < .005
print("ZZOPEN_TRIAL", "OK" if ok else "NOT OK", len(t), "moments; true scores of all plans equal in %.4f of the cases; best plan %.4f against %.4f" % (same, T.max(1).mean(), U.max(1).mean()))
PY
