"""Is the reel's 'finds almost nothing' a gate-calibration effect? Pooled recall@2m and FP/frame vs the post-NMS gate,
on the same 8 reel episodes, scopes and matching as v2/analysis/box_nms_eval.py (centre <= 2 m). T0 open loop, E3 K2DC02 EMA 73,280.
Also: presence-p quantiles of NMS-kept slots matched to a GT object vs unmatched."""
import sys, json, numpy as np
sys.path.insert(0, "C:/Users/Admin/e3video_work/package/code"); sys.path.insert(0, "C:/Users/Admin/e3video_work/work/tree/stack")
import r9v_data as D9, r8v_data as D
from tanitad.eval.detection_nms import centre_nms_keep
B = D9.R9Bank(load_agents=True)
SCOPES = {"range_all": lambda a: (-5 <= a[0] <= 70 and abs(a[1]) <= 25), "visible_front": lambda a: (0 <= a[0] <= 60 and abs(a[1]) <= 12 and a[5] < 0.5)}
EPS = [91, 102, 0, 122, 136, 100, 60, 103]
GATES = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.2165]
out = {}
for SC in ("visible_front", "range_all"):
    acc = {g: [0, 0, 0, 0] for g in GATES}  # gt, det, fp, frames
    pm, pu = [], []
    for ci in EPS:
        H = np.load(f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}/heads_ep{ci:03d}.npz")
        ws = H["ws"].astype(int); p = 1 / (1 + np.exp(-H["perc_box_slots_presence_logit"].astype(np.float64))); b3 = H["perc_box_slots_box3d"].astype(np.float64)
        for j, w in enumerate(ws):
            ag = B.agents_at(ci, int(w) + D.K)
            if ag is None:
                continue
            arr, _ = ag
            G = arr[[i for i in range(len(arr)) if SCOPES[SC](arr[i])]]
            keep = centre_nms_keep(p[j], b3[j][:, :2], 2.5, 0.005)
            kept = [s for s in np.where(keep)[0] if SCOPES[SC](np.r_[b3[j][s, 0], b3[j][s, 1], 0, 0, 0, 0])]
            for s in kept:
                dmin = np.hypot(G[:, 0] - b3[j][s, 0], G[:, 1] - b3[j][s, 1]).min() if len(G) else 99.0
                (pm if dmin <= 2.0 else pu).append(p[j][s])
            for g in GATES:
                sel = [s for s in kept if p[j][s] >= g]
                P = b3[j][sel] if sel else np.zeros((0, 7))
                a = acc[g]; a[3] += 1; a[0] += len(G)
                for gi in range(len(G)):
                    if len(P) and np.hypot(P[:, 0] - G[gi, 0], P[:, 1] - G[gi, 1]).min() <= 2.0:
                        a[1] += 1
                for s in range(len(P)):
                    if len(G) == 0 or np.hypot(G[:, 0] - P[s, 0], G[:, 1] - P[s, 1]).min() > 2.0:
                        a[2] += 1
    q = lambda v: [round(float(x), 4) for x in np.quantile(v, [0.1, 0.5, 0.9])] if len(v) else None
    out[SC] = {"gates": {str(g): {"gt": a[0], "recall_2m": round(a[1] / max(1, a[0]), 4), "fp_per_frame": round(a[2] / max(1, a[3]), 3), "frames": a[3]} for g, a in acc.items()},
               "presence_p_q10_50_90_matched": q(pm), "presence_p_q10_50_90_unmatched": q(pu), "n_matched_slots": len(pm), "n_unmatched_slots": len(pu)}
    print(SC, json.dumps(out[SC]))
json.dump(out, open(sys.argv[1], "w"), indent=1)
