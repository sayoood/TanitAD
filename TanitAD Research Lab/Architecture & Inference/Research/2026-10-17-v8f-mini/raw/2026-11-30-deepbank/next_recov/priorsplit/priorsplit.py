"""priorsplit.py -- PREREG_PRIORSPLIT.md (H-ST-PRIORSPLIT-1, frozen sha256 e637f496...).  CPU only, zero training, no GPU, no mint.
Where is the own speed carried: the frozen P10 prior, or O's residual?

THE OBJECT (how the prereg's "plan" is made concrete -- see HANDOFF.md, section "Reading of the prereg"):
  the dump array `cl` (what statepart4 reads, and what C1 pins: beta 0.946182076837039) is the 30-step EXECUTED path of the T1-kin rollout: knots 10 n .. 10 n + 9 are the first 10 knots of the plan
  the model issued at tick n (n = 0, 1, 2; replan every 10 steps), put into the frame of the logged pose at t0 (the executed positions at the 5 Hz knots ARE the plan knots, the kappa bound changes headings only).
  The tick dump carries, per (window, tick), the plan the model issued (`plan`: after the lead rule), O's plan before the rule (`tau` = P + O's residual) and the prior (`P` = upsample_prior(p30) on its knots).
  So the split is made TICK BY TICK on the actual path, with the very mapping that built `cl`:
        plan_track_k  = F_n(plan_n[k - 10 n])         (== cl_k)
        prior_track_k = F_n(P_n[k - 10 n])            (the prior's part: the same tick, the same inputs, the same frame)
        res_track_k   = plan_track_k - prior_track_k  (= R_n (plan_n - P_n): O's residual plus the lead rule's change, both)
  F_n = to the logged frame at t0 through the executed pose of tick n.  beta_plan is statepart4's beta() on `cl` itself (C1); beta_prior is the SAME function on prior_track.
Primary G = beta_prior - beta_plan, episode-cluster bootstrap (both slopes refit per resample, B 2000, rng 0, seeds pooled).
usage: python -I priorsplit.py --dev [--rerun DIR]   (the development read: banked dumps, plus the controls C2-C4 on a small rerun when DIR is given)   |   called by run_priorsplit.py for the full run"""
import glob
import hashlib
import json
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
for _p in (NR + "/statepart4", NR + "/statepart2", NR + "/statepart"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402
import statepart4 as S4  # noqa: E402

PREREG = NR + "/PREREG_PRIORSPLIT.md"
PREREG_SHA = "e637f4962607de07210e53fb98ed925644f94744fcb112c1f9fa46ef76a8d250"
CKPT_SHA = DB + "/run_logs/t6_train/CKPT_SHA256.txt"
CKPT = {0: "C:/Users/Admin/lever3/runs/T6_s0/train/ckpt_last.pt", 1: "C:/Users/Admin/lever3/runs/T6_s1/train/ckpt_last.pt"}
DT, K, P, BAND, KB = S4.DT, S4.K, S4.P, S4.BAND, S4.KB
B_BOOT, SEED = SP.B, SP.SEED
BETA_C1 = 0.946182076837039
N_AGED, N_EXCL = 2542, 34
TOL = {"C1": 1e-9, "C2": 1e-3, "C3": 1e-5, "C4": 1e-6}
TIER = "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim"
ESTIMATOR = ("episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, the same episode resample for both slopes (both refit on each resample); "
             "answers the episode question only (H-ESTIM-SEED-1)")
SP.DUMP_ROOT["T9"] = NR + "/dose/out/t1"
SP.REC["T9"] = [NR + f"/dose/replay/REC_T9_s{k}.npz" for k in (0, 1)]
SP.DUMP_ROOT["T8"] = NR + "/speeddb/out/t1"
SP.REC["T8"] = [NR + f"/speeddb/replay/REC_T8_s{k}.npz" for k in (0, 1)]
NEED = ("tau", "P", "plan", "pose", "pose_w0", "tick", "ci", "t0")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ geometry (the arithmetic of v8f_t1_eval.plan_to_world and the wrapper's to_frame, vectorised)
def to_logged(x, pose, w0, linear=False):
    """x [N, M, 2] knots in the frame of the executed pose of the tick (pose [N, >=3] = world x, y, yaw) -> the frame of the logged pose at t0 (w0 [N, >=3]).
    Per row: world = pose_xy + R(yaw) x   (plan_to_world), then d = world - w0_xy, out = R(-yaw0) d   (to_frame).  linear=True drops both translations: the map of a DIFFERENCE of two tracks."""
    x = np.asarray(x, np.float64)
    pose, w0 = np.asarray(pose, np.float64), np.asarray(w0, np.float64)
    c, s = np.cos(pose[:, 2])[:, None], np.sin(pose[:, 2])[:, None]
    wx = c * x[..., 0] - s * x[..., 1]
    wy = s * x[..., 0] + c * x[..., 1]
    if not linear:
        wx, wy = pose[:, 0:1] + wx, pose[:, 1:2] + wy
        wx, wy = wx - w0[:, 0:1], wy - w0[:, 1:2]
    c0, s0 = np.cos(-w0[:, 2])[:, None], np.sin(-w0[:, 2])[:, None]
    return np.stack([wx * c0 - wy * s0, wx * s0 + wy * c0], -1)


def row_index(z, ci, ws, n_ticks=3):
    """per tick n: the row of the tick file for each window (ci, ws) in the given order.  A missing (window, tick) raises KeyError."""
    out = []
    for tk in range(n_ticks):
        m = np.flatnonzero(np.asarray(z["tick"]) == tk)
        d = {(int(c), int(t)): int(i) for c, t, i in zip(np.asarray(z["ci"])[m], np.asarray(z["t0"])[m], m)}
        out.append(np.array([d[(int(c), int(t))] for c, t in zip(ci, ws)], dtype=np.int64))
    return out


def tracks_of(x_rows, z, rows, linear=False, seg=10):
    """x_rows [Nrows, 30, 2] (any per-row plan-like array, tick-file order) -> the executed-path track [n, 30, 2]: window w, knot 10 n + i from tick n's row, knot i, through that tick's executed pose"""
    n = len(rows[0])
    out = np.zeros((n, K, 2))
    for tk, r in enumerate(rows):
        out[:, seg * tk:seg * tk + seg] = to_logged(np.asarray(x_rows)[r][:, :seg], np.asarray(z["pose"])[r], np.asarray(z["pose_w0"])[r], linear=linear)
    return out


def load_ticks(path):
    with np.load(path) as f:
        return {k: np.asarray(f[k]) for k in NEED}


def ticks_path(kind, k, root=None):
    key = f"I10{kind}_{SP.FORM['aged']}_s{k}"
    return f"{root or SP.DUMP_ROOT[kind]}/{key}/ticks/ticks_{key}_m10_causal_heads.npz"


# ------------------------------------------------------------------------------------------------ the split (pure arrays)
def split_arrays(zt, ci, ws):
    """the three tracks of one run on its windows (dump order): plan (== cl), prior, O's plan before the rule (tau); and the per-tick rule change share"""
    rows = row_index(zt, ci, ws)
    tr = {nm: tracks_of(zt[nm], zt, rows) for nm in ("plan", "P", "tau")}
    rule_rows = np.concatenate([np.abs(zt["plan"][r] - zt["tau"][r]).max((1, 2)) > 1e-3 for r in rows])
    tr["rule_acted_share_of_ticks"] = float(rule_rows.mean())
    tr["rows"] = rows
    return tr


def seed_block(kind, k, extra_tracks=True):
    """statepart4's block (dv, valid, ref, group, a_sig = along error of the dumped `cl`) plus the along error of the prior's track and of O's pre-rule plan"""
    b = S4.block(kind, k)
    A = SP.load_run(kind, "aged", k)
    zt = load_ticks(ticks_path(kind, k))
    tr = split_arrays(zt, A["clip_index"], A["ws"])
    b["a_plan"] = b["a_sig"]
    b["a_prior"] = S2.decompose(tr["P"], b["ref"])[4]
    b["a_tau"] = S2.decompose(tr["tau"], b["ref"])[4]
    b["a_plan_re"] = S2.decompose(tr["plan"], b["ref"])[4]
    b["cl"], b["tr"], b["zt"] = A["cl"], tr, zt
    b["ci_arr"], b["ws_arr"] = np.asarray(A["clip_index"]), np.asarray(A["ws"])
    return b


# ------------------------------------------------------------------------------------------------ beta from per-episode sums, and the bootstrap
def episode_sums(bl, keys):
    """per-episode sufficient statistics of the pooled regression of each `key` (signed along error, knots 10..29) on x = dv * t_k, valid windows only.
    The regression is statepart4.beta's (statepart2.r2: y on [x, 1]), so slope = (n Sxy - Sx Sy) / (n Sxx - Sx^2)."""
    tk = (np.array(KB) + 1) * DT
    xs, grp, ys = [], [], {k: [] for k in keys}
    for b in bl:
        v = b["valid"]
        xs.append((b["dv"][:, None] * tk[None])[v])
        grp.append(np.asarray(b["group"])[v])
        for k in keys:
            ys[k].append(b[k][:, BAND][v])
    x, g = np.concatenate(xs), np.concatenate(grp)
    u, inv = np.unique(g, return_inverse=True)
    nk = len(u)
    cnt = x.shape[1]
    out = {"episodes": u, "n": np.bincount(inv, minlength=nk).astype(np.float64) * cnt, "sx": np.bincount(inv, weights=x.sum(1), minlength=nk), "sxx": np.bincount(inv, weights=(x * x).sum(1), minlength=nk)}
    for k in keys:
        y = np.concatenate(ys[k])
        out["sy_" + k] = np.bincount(inv, weights=y.sum(1), minlength=nk)
        out["sxy_" + k] = np.bincount(inv, weights=(x * y).sum(1), minlength=nk)
    return out


def slope(S, key, w=None):
    """slope from the per-episode sums, with episode weights w (default 1 each); w [B, k] gives one slope per resample"""
    if w is None:
        w = np.ones((1, len(S["n"])))
    n, sx, sxx = w @ S["n"], w @ S["sx"], w @ S["sxx"]
    sy, sxy = w @ S["sy_" + key], w @ S["sxy_" + key]
    return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def draws(k, B=B_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)


def pct(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def beta_block(bl, keys=("a_plan", "a_prior", "a_tau")):
    """point betas, bootstrap betas and G, from ONE set of episode resamples"""
    S = episode_sums(bl, keys)
    w = draws(len(S["n"]))
    pt = {k: float(slope(S, k)[0]) for k in keys}
    bs = {k: slope(S, k, w) for k in keys}
    res = {"n_points": int(S["n"].sum()), "n_episodes": int(len(S["n"])), "point": pt}
    res["beta_plan"] = {"value": pt["a_plan"], "ci95": pct(bs["a_plan"])}
    res["beta_prior"] = {"value": pt["a_prior"], "ci95": pct(bs["a_prior"])}
    res["G"] = {"value": pt["a_prior"] - pt["a_plan"], "ci95": pct(bs["a_prior"] - bs["a_plan"])}
    if "a_tau" in keys:   # beside: O's residual alone (before the rule) and the rule's change
        res["beta_O_plan_before_rule"] = {"value": pt["a_tau"], "ci95": pct(bs["a_tau"])}
        res["G_O_only"] = {"value": pt["a_prior"] - pt["a_tau"], "ci95": pct(bs["a_prior"] - bs["a_tau"])}
        res["G_rule_only"] = {"value": pt["a_tau"] - pt["a_plan"], "ci95": pct(bs["a_tau"] - bs["a_plan"])}
    res["_S"] = S
    return res


def per_seed(bl):
    out = []
    for b in bl:
        bp = dict(b, a_sig=b["a_prior"])
        bq = dict(b, a_sig=b["a_plan"])
        out.append({"beta_plan": S4.beta([bq])["beta"], "beta_prior": S4.beta([bp])["beta"], "G": S4.beta([bp])["beta"] - S4.beta([bq])["beta"], "n_valid": int(b["valid"].sum())})
    return out


def name_of(beta_prior_ci, G_ci, controls_ok):
    """the prereg's table, checked in its order"""
    if not controls_ok:
        return "BLOCKED"
    if beta_prior_ci[1] < 0.85:
        return "PRIOR-NOT-OWN"
    if beta_prior_ci[0] >= 0.85 and G_ci[1] < 0.15:
        return "PRIOR-BOUND"
    if G_ci[0] > 0.15:
        return "RESIDUAL-CORRECTS"
    return "UNRESOLVED"


# ------------------------------------------------------------------------------------------------ controls
def check_split(plan_tr, prior_tr, res_tr):
    """C3 on tracks: plan - prior - res, max abs (m).  A mutant that puts the plan where the prior belongs makes this equal max |res| (not 0)."""
    return float(np.abs(np.asarray(plan_tr) - np.asarray(prior_tr) - np.asarray(res_tr)).max())


def zero_control(b):
    """C4 on arrays: O's residual forced to zero.  The plan the model would issue is then the prior itself: build the executed-path track from (P + 0) and read beta on it -> G must be EXACTLY 0.0.
    (the identity is by construction of the split: the only way it fails is a prior_track that is not the track of P.)"""
    z = b["zt"]
    rows = b["tr"]["rows"]
    res0 = np.zeros_like(z["P"])
    plan0 = tracks_of(z["P"] + res0, z, rows)                       # the track of (prior + zero residual)
    a_plan0 = S2.decompose(plan0, b["ref"])[4]
    return a_plan0


def controls_banked(bl6):
    """C1, C3 (banked identity), C5 and the zero control, from the banked T6 dumps alone"""
    ctl = {}
    bq = [dict(b, a_sig=b["a_plan"]) for b in bl6]
    bt = S4.beta(bq)
    ctl["C1"] = {"beta_plan_statepart4_path": bt["beta"], "pinned": BETA_C1, "abs_diff": abs(bt["beta"] - BETA_C1), "tol": TOL["C1"], "pass": bool(abs(bt["beta"] - BETA_C1) <= TOL["C1"])}
    # the plan track rebuilt tick by tick equals the dumped cl (the split's frame mapping is the dump's)
    d_cl = max(float(np.abs(b["tr"]["plan"] - b["cl"])[b["valid"]].max()) for b in bl6)
    # C3 (banked form): plan - prior - res, res taken as the tick-wise (plan - P) mapped linearly (translation drops out of a difference)
    c3 = []
    for b in bl6:
        z, rows = b["zt"], b["tr"]["rows"]
        res = tracks_of(z["plan"] - z["P"], z, rows, linear=True)
        c3.append(float(np.abs(b["tr"]["plan"] - b["tr"]["P"] - res)[b["valid"]].max()))
    ctl["C3_banked_identity"] = {"max_abs_plan_minus_prior_minus_res_m": max(c3), "max_abs_dumped_cl_minus_plan_track_m": d_cl, "tol": TOL["C3"],
                                 "pass": bool(max(c3) <= TOL["C3"] and d_cl <= TOL["C2"])}
    # C4 on arrays (zero residual -> the plan IS the prior -> G reads exactly 0.0)
    a0 = [zero_control(b) for b in bl6]
    b0 = [dict(b, a_plan=a) for b, a in zip(bl6, a0)]
    r = beta_block(b0, keys=("a_plan", "a_prior"))
    ctl["C4_arrays"] = {"G_value": r["G"]["value"], "G_ci95": r["G"]["ci95"], "pass": bool(r["G"]["value"] == 0.0 and r["G"]["ci95"] == [0.0, 0.0])}
    n_valid = [int(b["valid"].sum()) for b in bl6]
    n_aged = [int(len(b["valid"])) for b in bl6]
    ctl["C5"] = {"n_aged": sum(n_aged), "n_excluded": sum(n_aged) - sum(n_valid), "want": [N_AGED, N_EXCL],
                 "pass": bool(sum(n_aged) == N_AGED and sum(n_aged) - sum(n_valid) == N_EXCL)}
    return ctl


def rerun_controls(bl6, rerun_dirs):
    """C2, C3 (recomputed) and C4 (recomputed, forced zero residual) from a rerun of the aged rollout with the read-only hook (priorsplit_roll.py).
    rerun_dirs: {seed: DIR}, each holding ticks/ticks_<tag>.npz (the tool's own tick dump of the rerun), dump_<tag>/ep*.npz (its cl) and ps_extra.npz (the hook's recomputed prior / O residual / zero-residual plan).
    Windows compared = those of the rerun (all valid aged windows in the full run, a subset in the dev run), in the planner's dtype (float32)."""
    c2, c3, c4, c3b, n_cmp, per = [], [], [], [], 0, {}
    f32 = lambda a: np.asarray(a, np.float64).astype(np.float32).astype(np.float64)  # noqa: E731
    for b in bl6:
        k = b["seed"]
        if k not in rerun_dirs:
            continue
        d = rerun_dirs[k]
        key = f"I10T6_{SP.FORM['aged']}_s{k}"
        zr = load_ticks(f"{d}/ticks/ticks_{key}_m10_causal_heads.npz")
        with np.load(f"{d}/ps_extra.npz") as f:
            ex = {n: np.asarray(f[n]) for n in f.files}
        fs = sorted(glob.glob(f"{d}/dump_{key}_m10_causal_heads/ep*.npz"))
        cl_r = {}
        for fn in fs:
            with np.load(fn) as f:
                for c, t, x in zip(f["clip_index"], f["ws"], f["cl"]):
                    cl_r[(int(c), int(t))] = x
        # alignment of the hook's rows with the tick file rows
        assert np.array_equal(ex["ci"], zr["ci"]) and np.array_equal(ex["t0"], zr["t0"]) and np.array_equal(ex["tick"], zr["tick"]), "hook rows are not aligned with the tick dump"
        sel = [i for i, (c, t) in enumerate(zip(b["ci_arr"], b["ws_arr"])) if (int(c), int(t)) in cl_r and b["valid"][i]]
        ci, ws = b["ci_arr"][sel], b["ws_arr"][sel]
        rows_b, rows_r = row_index(b["zt"], ci, ws), row_index(zr, ci, ws)
        # C2: recomputed plan (every tick, own frame) and recomputed executed path vs the dumped ones, float32
        d_tick = max(float(np.abs(f32(zr["plan"][r_r]) - f32(b["zt"]["plan"][r_b])).max()) for r_b, r_r in zip(rows_b, rows_r))
        d_path = max(float(np.abs(f32(cl_r[(int(c), int(t))]) - f32(b["cl"][i])).max()) for i, c, t in zip(sel, ci, ws))
        c2.append(max(d_tick, d_path))
        # prior recomputed on the same inputs (model.prior(p10f, base)) vs the dumped P
        d_prior = max(float(np.abs(f32(ex["P_direct"][r_r]) - f32(b["zt"]["P"][r_b])).max()) for r_b, r_r in zip(rows_b, rows_r))
        # C3: tau (O's plan before the rule, recomputed) = P_direct + O's residual (basis . coefficients, recomputed independently), every row, 30 knots
        d3 = max(float(np.abs(zr["tau"][r_r].astype(np.float32) - (ex["P_direct"][r_r].astype(np.float32) + ex["res_O30"][r_r].astype(np.float32))).astype(np.float64).max()) for r_r in rows_r)   # float32 sum, as the model adds
        c3.append(d3)
        # C3 on the executed-path tracks: plan_track - prior_track(P_direct) - res_track, res = (plan - tau) + res_O30 (the rule's change plus O's residual), mapped linearly
        pr_tr = tracks_of(ex["P_direct"].astype(np.float64), zr, rows_r)
        res_all = (zr["plan"] - zr["tau"]) + ex["res_O30"].astype(np.float64)
        res_tr = tracks_of(res_all, zr, rows_r, linear=True)
        pl_tr = tracks_of(zr["plan"], zr, rows_r)
        c3b.append(float(np.abs(pl_tr - pr_tr - res_tr).max()))
        # C4: residual coefficients forced to zero -> the recomputed plan (before the rule) equals the prior, every row
        c4.append(max(float(np.abs(f32(ex["tau_zero"][r_r]) - f32(ex["P_direct"][r_r])).max()) for r_r in rows_r))
        n_cmp += len(sel)
        per[f"T6_s{k}"] = {"n_windows_compared": len(sel), "max_abs_C2_tick_plan_m": d_tick, "max_abs_C2_executed_path_m": d_path, "max_abs_prior_recomputed_vs_dumped_m": d_prior,
                           "max_abs_C3_tau_minus_prior_minus_resO_m": d3, "max_abs_C3_track_split_m": c3b[-1], "max_abs_C4_zero_plan_minus_prior_m": c4[-1]}
    ok2, ok3, ok4 = max(c2) <= TOL["C2"], max(c3 + c3b) <= TOL["C3"], max(c4) <= TOL["C4"]
    return {"C2": {"max_abs_m": max(c2), "tol": TOL["C2"], "dtype": "float32", "pass": bool(ok2)},
            "C3_recomputed": {"max_abs_m": max(c3 + c3b), "tol": TOL["C3"], "pass": bool(ok3)},
            "C4_recomputed": {"max_abs_m": max(c4), "tol": TOL["C4"], "pass": bool(ok4)},
            "n_windows_compared": n_cmp, "per_seed": per}


# ------------------------------------------------------------------------------------------------ beside
def beside_resid_6s(bl):
    """mean (plan - prior) along contribution at knot 29 (6.0 s), m, with the episode-cluster interval"""
    x = np.concatenate([(b["a_plan"] - b["a_prior"])[:, 29][b["valid"]] for b in bl])
    g = np.concatenate([np.asarray(b["group"])[b["valid"]] for b in bl])
    return {"mean_m": float(x.mean()), "ci95": SP.boot_mean(x, g), "n": int(len(x)), "sign": "plan minus prior, along the reference tangent; negative = the residual pulls the plan back along the track (slower)"}


def beside_arm(kind):
    """the same split on T8 / T9: available only when both seeds' dumps, tick files and replay records exist; never guessed"""
    miss = []
    for k in (0, 1):
        key = f"I10{kind}_{SP.FORM['aged']}_s{k}"
        keyf = f"I10{kind}_{SP.FORM['fresh']}_s{k}"
        for p in (f"{SP.DUMP_ROOT[kind]}/{key}/T1_DONE", ticks_path(kind, k), SP.REC[kind][k], f"{SP.DUMP_ROOT[kind]}/{keyf}/T1_DONE"):
            if not os.path.isfile(p):
                miss.append(p)
    if miss:
        return {"available": False, "reason": "not yet available (missing: " + "; ".join(miss) + ")"}
    bl = [seed_block(kind, k) for k in (0, 1)]
    r = beta_block(bl)
    r.pop("_S")
    return {"available": True, "beta_plan": r["beta_plan"], "beta_prior": r["beta_prior"], "G": r["G"], "per_seed": per_seed(bl), "n_valid": int(sum(b["valid"].sum() for b in bl)),
            "_blocks": bl}


def paired_G_vs_T6(bl_arm, bl_t6):
    """G(arm) - G(T6), episode-cluster bootstrap over the episodes both arms share (same resample for both)"""
    keys = ("a_plan", "a_prior")
    Sa, St = episode_sums(bl_arm, keys), episode_sums(bl_t6, keys)
    common = np.intersect1d(Sa["episodes"], St["episodes"])
    ia, it = np.isin(Sa["episodes"], common), np.isin(St["episodes"], common)
    sub = lambda S, m: {k: (v[m] if k != "episodes" else v[m]) for k, v in S.items()}  # noqa: E731
    Sa, St = sub(Sa, ia), sub(St, it)
    w = draws(len(common))

    def g(S):
        return slope(S, "a_prior", w) - slope(S, "a_plan", w), float(slope(S, "a_prior")[0] - slope(S, "a_plan")[0])
    ba, pa = g(Sa)
    bt, pt = g(St)
    return {"G_arm_minus_G_T6": pa - pt, "ci95": pct(ba - bt), "n_common_episodes": int(len(common))}


# ------------------------------------------------------------------------------------------------ the run
def verify_inputs():
    """prereg sha and the T6 checkpoint hashes; REFUSES (raises) on a mismatch"""
    assert sha256_file(PREREG) == PREREG_SHA, "PREREG_PRIORSPLIT.md changed"
    want = [ln.strip() for ln in open(CKPT_SHA, encoding="utf-8") if ln.strip()]
    got = [sha256_file(CKPT[0]), sha256_file(CKPT[1])]
    assert got == want, ("T6 checkpoint sha256 differs from CKPT_SHA256.txt", got, want)
    return {"prereg_sha256": PREREG_SHA, "ckpt_sha256": got}


def read(rerun_dirs=None, with_beside=True, t0=None, verify=True):
    """the full read.  rerun_dirs {seed: DIR} supplies C2 / C3 / C4 (recomputed); without it those controls are 'not run' and the name is BLOCKED"""
    t0 = t0 or time.time()
    prov = verify_inputs() if verify else {"prereg_sha256": sha256_file(PREREG), "ckpt_sha256": None}
    bl = [seed_block("T6", k) for k in (0, 1)]
    for k, b in enumerate(bl):
        b["seed"] = k
    ctl = controls_banked(bl)
    if rerun_dirs:
        rc = rerun_controls(bl, rerun_dirs)
        ctl["C2"], ctl["C3_recomputed"], ctl["C4_recomputed"] = rc["C2"], rc["C3_recomputed"], rc["C4_recomputed"]
        rerun_info = {"n_windows_compared": rc["n_windows_compared"], "per_seed": rc["per_seed"]}
    else:
        for c in ("C2", "C3_recomputed", "C4_recomputed"):
            ctl[c] = {"pass": False, "reason": "not run: no rerun directory given"}
        rerun_info = None
    ok = all(v["pass"] for v in ctl.values())
    r = beta_block(bl)
    S = r.pop("_S")
    cross = float(slope(S, "a_plan")[0])
    ctl["C1_bootstrap_point_equals_statepart4"] = {"abs_diff": abs(cross - ctl["C1"]["beta_plan_statepart4_path"]), "tol": 1e-9, "pass": bool(abs(cross - ctl["C1"]["beta_plan_statepart4_path"]) <= 1e-9)}
    ok = ok and ctl["C1_bootstrap_point_equals_statepart4"]["pass"]
    name = name_of(r["beta_prior"]["ci95"], r["G"]["ci95"], ok)
    res = {"name": name, "hypothesis": "H-ST-PRIORSPLIT-1", "G": r["G"], "G_per_seed": [s["G"] for s in per_seed(bl)], "beta_plan": r["beta_plan"], "beta_prior": r["beta_prior"],
           "per_seed": per_seed(bl), "controls": ctl, "controls_all_pass": bool(ok),
           "counts": {"n_aged": ctl["C5"]["n_aged"], "n_excluded": ctl["C5"]["n_excluded"], "n_valid_windows": int(sum(b["valid"].sum() for b in bl)), "n_points": r["n_points"], "n_episodes": r["n_episodes"]},
           "beside": {"residual_along_contribution_at_6s": beside_resid_6s(bl), "O_only_before_rule": {k: r[k] for k in ("beta_O_plan_before_rule", "G_O_only", "G_rule_only")},
                      "lead_rule_changed_the_plan_share_of_ticks": [b["tr"]["rule_acted_share_of_ticks"] for b in bl]},
           "tier": TIER, "estimator": ESTIMATOR, "evidence_class": "MEASURED, priorsplit.py", "prereg": PREREG, "prereg_sha256": prov["prereg_sha256"], "ckpt_sha256": prov["ckpt_sha256"],
           "band": "knots 10-29 (t = 2.2-6.0 s), own-pose reference, statepart4's validity mask",
           "object": "beta_plan = statepart4.beta on the dumped `cl` (the executed 30-step path, its knots 10 n..10 n+9 = the first 10 knots of tick n's plan); beta_prior = the same function on the track "
                     "of the prior P of the same ticks through the same frame mapping (see priorsplit.py docstring)",
           "rerun": rerun_info}
    if with_beside:
        bs = {}
        for kind in ("T8", "T9"):
            a = beside_arm(kind)
            blocks = a.pop("_blocks", None)
            if blocks is not None:
                a["G_minus_T6_paired"] = paired_G_vs_T6(blocks, bl)
            bs[kind] = a
        res["beside"]["T8_T9_same_split"] = bs
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--rerun", default="", help="DIR of a small dev rerun of T6_s0 (priorsplit_roll.py output)")
    ap.add_argument("--out", default=HERE + "/tmp/DEV_READ.json")
    a = ap.parse_args(argv)
    rr = {0: a.rerun} if a.rerun else None
    res = read(rerun_dirs=rr, with_beside=False)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("name", "G", "beta_plan", "beta_prior", "controls_all_pass", "wall_s")}, indent=1))
    print(json.dumps({c: v.get("pass") for c, v in res["controls"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
