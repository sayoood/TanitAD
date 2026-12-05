"""vcommon.py -- shared loaders for the v8proof visuals. Definitions follow HEADWAY_DEFS.md (D1-D6) of card ADD25 exactly.
Tier T1-kin/hb0.2. Reads dumps `ep*.npz` (g, cl, ws, eid, clip_index, v0) and the label join `join_eval141.npz`."""
import glob, os, sys
import numpy as np

RC = "F:/TanitAD-scratch/v8proof/rulefc"
JOIN = "F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz"
DT = 0.2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_join():
    J = np.load(JOIN, allow_pickle=True)
    return {k: J[k] for k in J.files}

def load_dump(folder):
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "ep*.npz"))):
        d = np.load(f)
        for i in range(len(d["ws"])):
            out[(int(d["eid"][i]), int(d["ws"][i]))] = dict(g=d["g"][i], cl=d["cl"][i], v0=float(d["v0"][i]), ci=int(d["clip_index"][i]))
    return out

def dump_dir(root, arm, seed):
    return glob.glob(f"{RC}/{root}/{arm}_s{seed}/dump_*")[0]

def _arc_progress(g, pts):
    from distrule_path import logged_arc, progress
    return logged_arc(g[None])[0], progress(g[None], pts[None])[0]

def lead_track(J, ci, ws):
    """valid frames k=0..30 per D3 -> (gap_l[0..30] with NaN after track end, n_s) ; None if not a lead window."""
    off = int(J["off"][ci]); rows = off + ws + np.arange(31)
    nclip = int(J["n"][ci])
    ok = (ws + np.arange(31) < nclip)
    gap = np.where(ok, J["lead_gap"][np.minimum(rows, len(J["lead_gap"]) - 1)].astype(float), np.nan)
    val = ok & (J["lead_valid"][np.minimum(rows, len(J["lead_valid"]) - 1)] == 1) & np.isfinite(gap) & (gap >= 0) & (gap <= 60)
    last = -1
    for k in range(31):
        if not val[k]: break
        if k > 0 and abs(gap[k] - gap[k - 1]) > 3.0: break
        last = k
    if last < 10 or not val[0]: return None
    out = np.full(31, np.nan); out[:last + 1] = gap[:last + 1]
    return out, min(30, last)

def window_metrics(J, w, ci, ws):
    """per lead window: dict with gap_l, g_m, tau, unsafe/contact flags; None if not a lead window."""
    lt = lead_track(J, ci, ws)
    if lt is None: return None
    gap_l, n_s = lt
    g, cl = w["g"], w["cl"]
    from distrule_path import logged_arc, progress
    a_l = np.concatenate([[0.0], logged_arc(g[None])[0]])
    a_m = np.concatenate([[0.0], progress(g[None], cl[None])[0]])
    gm = gap_l + a_l - a_m
    P = np.vstack([[0, 0], g]); Q = np.vstack([[0, 0], cl])
    v_l = np.r_[np.nan, np.linalg.norm(np.diff(P, axis=0), axis=1) / DT]
    v_m = np.r_[np.nan, np.linalg.norm(np.diff(Q, axis=0), axis=1) / DT]
    tau_m = gm / np.maximum(v_m, 0.5); tau_l = gap_l / np.maximum(v_l, 0.5)
    ks = np.arange(1, n_s + 1)
    unsafe_m = bool(((gm[ks] < 2.0) | (tau_m[ks] < 1.0)).any())
    unsafe_l = bool(((gap_l[ks] < 2.0) | (tau_l[ks] < 1.0)).any())
    return dict(gap_l=gap_l, n_s=n_s, a_l=a_l, a_m=a_m, gm=gm, v_l=v_l, v_m=v_m, tau_m=tau_m, tau_l=tau_l,
                unsafe_m=unsafe_m, unsafe_l=unsafe_l, contact_m=bool((gm[ks] <= 0).any()), fall=bool(gm[n_s] - gap_l[n_s] > 10.0),
                min_gm=float(np.nanmin(gm[ks])), g=g, cl=cl)
