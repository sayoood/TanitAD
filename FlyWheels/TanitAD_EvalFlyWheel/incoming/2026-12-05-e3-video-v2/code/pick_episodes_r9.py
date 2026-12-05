"""pick_episodes_r9.py -- apply EPISODE_RULE.md to the E3 per-window dump (numpy only).  python pick_episodes_r9.py <dump_s0 dir> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np

def per_episode(dump):
    d = Path(dump); A, T, S = {}, {}, {}
    for p in sorted(d.glob("ep*.npz")):
        i = int(p.stem[2:])
        z = np.load(p, allow_pickle=True); dz = np.load(d / "decisions" / p.name, allow_pickle=True)
        A[i] = float(np.linalg.norm(z["os"] - z["g"], axis=-1).mean())
        g = dz["gt_future_ext"]; ok = dz["gt_future_valid_ext"][:, 59].astype(bool)
        v0 = z["v0"]
        pl = dz["pose_last"]                       # gt_future_ext is WORLD-frame: rotate the displacement into the ego frame at t0 (the rule says ego frame)
        dx, dy = g[:, 59, 0] - pl[:, 0], g[:, 59, 1] - pl[:, 1]
        lat = -np.sin(pl[:, 2]) * dx + np.cos(pl[:, 2]) * dy
        T[i] = float(np.abs(lat[ok]).max()) if ok.any() else -1.0
        S[i] = float((v0[ok] - g[ok, 59, 3]).max()) if ok.any() else -1.0
    return A, T, S

def pick(A, T, S):
    order_lo = sorted(A, key=lambda i: (A[i], i)); med = float(np.median(list(A.values())))
    order_med = sorted(A, key=lambda i: (abs(A[i] - med), i)); order_hi = sorted(A, key=lambda i: (-A[i], i))
    order_t = sorted(T, key=lambda i: (-T[i], i)); order_s = sorted(S, key=lambda i: (-S[i], i))
    out = []
    for lab, order, n in (("LOW", order_lo, 2), ("MEDIAN", order_med, 2), ("HIGH", order_hi, 2), ("TURN", order_t, 1), ("STOP", order_s, 1)):
        k = 0
        for i in order:
            if i in [e for e, _ in out]: continue
            out.append((i, lab)); k += 1
            if k == n: break
    return out, med

if __name__ == "__main__":
    A, T, S = per_episode(sys.argv[1]); out, med = pick(A, T, S)
    rec = {"rule": "EPISODE_RULE.md", "n_episodes": len(A), "median_ade_0_2s_m": med,
           "picks": [{"ep": i, "role": r, "ade_0_2s_m": A[i], "max_abs_lat_6s_m": T[i], "max_decel_6s_ms": S[i]} for i, r in out]}
    Path(sys.argv[2]).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
