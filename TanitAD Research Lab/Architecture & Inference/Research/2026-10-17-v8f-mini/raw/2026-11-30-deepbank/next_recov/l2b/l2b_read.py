"""l2b_read.py -- PREREG_L2_B.md (H-ST-L2B-1: L2B = T6's argv + `--along-head on`, vs the control T6) as amended by PREREG_L2_B_AM1.md, implemented as written.  CPU only.  Port of next_recov/dose/dose_read.py.
usage: python -I l2b_read.py [--c1-only] [--runs DIR] [--out-root DIR]      (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_B = mean_w (along_excess_w(L2B) - along_excess_w(T6)), aged P30, readout K, own-pose cells (statepart2.decompose over knots 10-29: REL_along_aged - F_along_fresh), paired by (seed, window), seeds pooled;
episode-cluster bootstrap over the episodes (clip_index; 141), B 2000, rng seed 0, 95 % percentile (statepart.boot_mean).  Floor F = 0.248 m.  Names: B-LOWERS / B-NO-EFFECT / B-RAISES / UNRESOLVED / BLOCKED.
BLIND READS (AM1; zero training; reported with every name): D_B^cam (--scene frozen) and D_B^off (--limit off), aged P30 only, both arms, both seeds: the primary's statistic under the mode; the F_along fresh term of an arm is
that arm's primary fresh rollout (the blind runs are aged only), the aged term and the own-pose reference are the blind run's own (its own record).  S_X = 1 - D_B^X / D_B, interval from the SAME episode resamples
(paired by resample index).  Wording rule of AM1 in `wording()`.
CONTROLS: C1 read_tree_l2b with T6_s0's checkpoint reproduces T6_s0's banked aged-P30 dump on the 64 windows of the tool's --max-windows 64 selection (recomputed here from the dumps); C2 each arm's selfcheck
along_head_probe numbers (recomputed, never the record's own pass); C3 the checkpoint's along_head.2.weight is non-zero, every along_head.* parameter has optimiser state, strict load into read_tree_l2b; C4 the rollouts'
window keys equal T6's.  Any failed control = BLOCKED (rc 2).  P0 (integrity): the two prereg files carry their frozen sha256.
AM3 (PREREG_L2_B_AM3.md): C1 FAILED as registered (cl 3.763e-3 > 1e-3) and is REPORTED, not gating; C1_full (T6_s0 aged re-rolled in full through read_tree_l2b, c1full_diag.py, vs the banked dump over all 1,271 windows on AM2's bar) GATES in its place.
BESIDE (never decisive): four families L2B - T6 aged and fresh (l2b_engine.py), STRATEGIC in full, route read, beta on dv * t_k, cross-track delta, the fresh guard (every fresh cell where L2B is separated worse than T6).
Evidence class of every number written here: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); the interval answers the EPISODE question only (H-ESTIM-SEED-1)."""
import glob
import hashlib
import json
import math
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE).replace("\\", "/")
DB = os.path.dirname(NR).replace("\\", "/")
sys.dont_write_bytecode = True
for _p in (NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import statepart as SP  # noqa: E402
import statepart2 as S2  # noqa: E402

OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/replay"
RUNS = "C:/Users/Admin/lever3/runs"
READ_TREE = DB + "/read_tree_l2b"
BANKED_T1 = DB + "/read/out/t1"
C1_DIR = HERE + "/c1/I10T6c1_RR50E1P30_s0"
PREREG = {NR + "/l2/PREREG_L2_B.md": "6244b05ca4c55b9dc2fc755e5938c59260ef227296df514d66d9ff9babf7352f",
          NR + "/l2/PREREG_L2_B_AM1.md": "0563778e43a1579b65b25806eec77b214257ed124423d48a0a8d308076e7dde3",
          NR + "/l2/PREREG_L2_B_AM2.md": "83e8ddc217ddfa5cc5596cfda1fdf426585cfb39c8c8a9acef34fbadb6416fc2",
          NR + "/l2/PREREG_L2_B_AM3.md": "c04f0eccfb60dc7a0ccd1b5e5c7d98b16c3db5e0aed750827f7365bdadee890c"}
C1FULL_DUMP = HERE + "/c1diag/T6full/dump_I10T6full_RR50E1P30_s0_m10_causal_heads"      # PREREG_L2_B_AM3 section 3 (c1full_diag.py)
BANKED_T6_S0_AGED = BANKED_T1 + "/I10T6_RR50E1P30_s0/dump_I10T6_RR50E1P30_s0_m10_causal_heads"
NOT_GATING = ("C1",)                # AM3: C1 is reported (FAILED as registered), C1_full gates in its place
C1_TOL = 1e-3                     # PREREG_L2_B_AM2 section 1: float arrays equal, or max |diff| <= 1e-3 (m or m/s); eid exactly equal
C1_EXACT = ("eid",)
BAR = 1.0
F_CARD = 0.248
B_BOOT = 2000
DT = 0.2
KB = list(range(10, 30))
N_AGED = 2542
N_WIN_SEED = 1271
BLIND_KINDS = ("L2Bcam", "L2Boff", "T6cam", "T6off")
for _kd in ("L2B",) + BLIND_KINDS:
    SP.DUMP_ROOT[_kd] = OUT_T1
    SP.REC[_kd] = [f"{REPLAY}/REC_{_kd}_s{k}.npz" for k in (0, 1)]
FRESH_PAIR = "fresh:L2B_minus_T6"
STATED_GUESS = "D_B between -0.5 and -2.5 m, S_band above S_cam (HYPOTHESIS, PREREG_L2_B)"
MEANING = {"B-LOWERS": "the lever is found; wording per the blind reads; then the fresh guard and a camera-only head (B-v) as the admissibility check",
           "B-NO-EFFECT": "the head's linear speed offset does not move the excess: next a constant-acceleration form (0.5 a t^2) or a per-knot head",
           "B-RAISES": "report it; next the constant-acceleration form",
           "UNRESOLVED": "a third seed for both arms (needs a PI go)"}
MEANING_TABLE = [{"primary": k, "next": v} for k, v in MEANING.items()]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ blocks, primary
def seed_block_x(aged_kind, fresh_kind, k):
    """statepart2.seed_block2 with the aged run and the fresh run of different kinds (a blind read pairs the blind aged run with the arm's primary fresh run, and takes the own-pose reference from the blind run's record).
    For aged_kind == fresh_kind it is statepart2.seed_block2 exactly (a test compares them on T6's real data)."""
    A, F = SP.load_run(aged_kind, "aged", k), SP.load_run(fresh_kind, "fresh", k)
    z = np.load(SP.REC[aged_kind][k], allow_pickle=True)
    ka, kf = SP.keyed(A), SP.keyed(F)
    kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
    ri = np.array([kr[key] for key in ka], dtype=np.int64)
    own, lg, gt = z["own"][ri], z["logged"][ri], z["gt"][ri]
    ref = SP.ref_track(SP.targets(own, lg), A["g"])
    fi = np.array([kf.get(key, -1) for key in ka], dtype=np.int64)
    pair = fi >= 0
    fic = np.clip(fi, 0, None)
    ra, rc, va, c1a, _, _ = S2.decompose(A["cl"], ref)
    fa_all, fc_all, vf, c1f, _, _ = S2.decompose(F["cl"], F["g"])
    ade_fresh = np.where(pair, SP.ade(F["cl"], F["g"])[fic], np.nan)
    rel = SP.ade(A["cl"], ref)
    return {"ra": ra, "rc": rc, "fa": np.where(pair, fa_all[fic], np.nan), "fc": np.where(pair, fc_all[fic], np.nan),
            "valid": va & np.where(pair, vf[fic], False), "pair": pair, "S_eucl": np.where(pair, rel - ade_fresh, np.nan),
            "dv": own[:, SP.P, 3] - lg[:, SP.P, 3], "dv_rec": z["dv"][ri], "group": np.asarray(A["clip_index"]), "c1": max(c1a, c1f), "n_aged": len(ka)}


def blk(aged_kind, k, fresh_kind=None):
    b = seed_block_x(aged_kind, fresh_kind or aged_kind, k)
    A = SP.load_run(aged_kind, "aged", k)
    b["keys"] = list(SP.keyed(A))
    b["ex_a"], b["ex_c"] = b["ra"] - b["fa"], b["rc"] - b["fc"]
    return b


def paired(bx, by, fam):
    """per-seed paired window differences X - Y of the excess (fam 'ex_a' or 'ex_c'), over windows valid in both.  -> (d pooled, groups pooled, per-seed means, n per seed)"""
    ds, gs, per, ns = [], [], [], []
    for x, y in zip(bx, by):
        iy = {key: i for i, key in enumerate(y["keys"])}
        sel = [(i, iy[key]) for i, key in enumerate(x["keys"]) if key in iy and x["valid"][i] and y["valid"][iy[key]]]
        ix, jy = np.array([s[0] for s in sel], dtype=np.int64), np.array([s[1] for s in sel], dtype=np.int64)
        d = x[fam][ix] - y[fam][jy]
        assert (x["group"][ix] == y["group"][jy]).all()
        ds.append(d), gs.append(x["group"][ix]), per.append(float(d.mean())), ns.append(int(len(d)))
    return np.concatenate(ds), np.concatenate(gs), per, ns


def delta(bx, by, fam):
    d, g, per, ns = paired(bx, by, fam)
    return {"D": float(d.mean()), "ci95": SP.boot_mean(d, g), "per_seed_D": per, "n_windows_per_seed": ns, "n_episodes": int(len(np.unique(g)))}


def controls_ok(ctl):
    """AM3: every control passes except the ones in NOT_GATING (C1, reported FAILED as registered); C1_full must be present and pass"""
    return bool("C1_full" in ctl and all(v["pass"] for k, v in ctl.items() if k not in NOT_GATING))


def name_of(D, ok, F=F_CARD):
    """the card's table, in its order: BLOCKED (a control fails) / B-LOWERS / B-RAISES / B-NO-EFFECT / UNRESOLVED"""
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):
        return "B-LOWERS"
    if lo > BAR:
        return "B-RAISES"
    if lo > -BAR and hi < BAR:
        return "B-NO-EFFECT"
    return "UNRESOLVED"


# ------------------------------------------------------------------ blind reads: S_X on the same resamples
def draws(k, B=B_BOOT, seed=0):
    """the episode-resample count matrix [B, k] of statepart.boot_mean (rng seed 0, k episodes drawn with replacement B times)"""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)


def boot_stats(d, g, eps, cnt):
    """the resampled window mean of d under the count matrix cnt over the episode universe eps (ratio of cluster sums, as statepart.boot_mean)"""
    idx = np.searchsorted(eps, g)
    assert (eps[idx] == g).all()
    n_c = np.bincount(idx, minlength=len(eps)).astype(np.float64)
    sx = np.bincount(idx, weights=d, minlength=len(eps))
    return (cnt @ sx) / (cnt @ n_c)


def s_stat(dB, gB, dX, gX, B=B_BOOT, seed=0, tiny=1e-9):
    """S_X = 1 - D_B^X / D_B (point estimate) with its interval from the SAME episode resamples: one draw matrix over the union of the episodes, resample b of D_B^X over resample b of D_B (paired by resample index).
    A resample whose D_B is within `tiny` of 0 gives no ratio: counted in n_unstable, left out of the percentile."""
    eps = np.unique(np.concatenate([gB, gX]))
    cnt = draws(len(eps), B, seed)
    mB, mX = boot_stats(dB, gB, eps, cnt), boot_stats(dX, gX, eps, cnt)
    ok = np.abs(mB) > tiny
    s = 1.0 - mX[ok] / mB[ok]
    pt = float("nan") if abs(dB.mean()) <= tiny else float(1.0 - dX.mean() / dB.mean())
    lo, hi = (float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))) if len(s) else (float("nan"), float("nan"))
    return {"S": pt, "ci95": [lo, hi], "n_resamples": int(B), "n_unstable": int((~ok).sum()), "n_episodes_union": int(len(eps)),
            "D_B_ci_same_draws": [float(np.percentile(mB, 2.5)), float(np.percentile(mB, 97.5))], "D_X_ci_same_draws": [float(np.percentile(mX, 2.5)), float(np.percentile(mX, 97.5))]}


def blind_read(mode, B=B_BOOT, runs_ok=True):
    """D_B^X and S_X for mode in ('cam', 'off').  An error (a missing dump or record, window keys that differ) is the read's status BLOCKED with the reason: never replaced, never a pass."""
    try:
        kl, kt = "L2B" + mode, "T6" + mode
        bL = [blk(kl, k, fresh_kind="L2B") for k in (0, 1)]
        bT = [blk(kt, k, fresh_kind="T6") for k in (0, 1)]
        D = delta(bL, bT, "ex_a")
        dX, gX, _, _ = paired(bL, bT, "ex_a")
        return {"status": "READ", "mode_flag": {"cam": "--scene frozen", "off": "--limit off"}[mode], "D": D, "_pooled": (dX, gX)}
    except Exception as e:  # noqa: BLE001
        return {"status": "BLOCKED", "why": repr(e)[:400], "note": "the blind read could not be made; it is reported as BLOCKED and not replaced (PREREG)"}


def wording(name, s_cam, s_off, d_off, F=F_CARD):
    """AM1 wording rule for a B-LOWERS (replaces the prereg's band clause).  s_cam / s_off: {'S', 'ci95'} or None (blind read BLOCKED); d_off: the band-off read's D dict or None.
    Returns a list of statements; for any other name no wording rule applies."""
    if name != "B-LOWERS":
        return ["no wording rule applies: the name is not B-LOWERS"]
    out = ["the head was TRAINED with the logged (future-derived) band and route as inputs (PI 2026-10-27); at evaluation the primary reads a causal band (--limit causal) and a dead-reckoned route (--nav deadreckon), so the gain is not carried at evaluation by the future-derived band or the future route (AM1)"]
    if s_cam is None:
        out.append("camera-frozen read BLOCKED: the gain is NOT reported as camera-carried")
    elif s_cam["ci95"][0] > 0.5:
        out.append(f"camera-carried: S_cam lower CI {s_cam['ci95'][0]:.3f} > 0.5")
    else:
        out.append(f"NOT reported as camera-carried: S_cam lower CI {s_cam['ci95'][0]:.3f} is not above 0.5")
    if s_off is None:
        out.append("band-off read BLOCKED: nothing is said about the band channel")
    elif s_off["ci95"][0] > 0.5:
        out.append(f"the gain needs the band channel (causal at evaluation): S_band lower CI {s_off['ci95'][0]:.3f} > 0.5")
    else:
        out.append(f"the gain is not stated to need the band channel: S_band lower CI {s_off['ci95'][0]:.3f} is not above 0.5")
    if d_off is not None:
        out.append(f"D_B^off (band zeroed) upper CI {d_off['ci95'][1]:.3f} m vs -F = {-F:.3f} m: " + ("a separated gain remains with the band zeroed" if d_off["ci95"][1] < -F else "no separated gain remains with the band zeroed") + " (information; the primary's own band is causal)")
    return out


# ------------------------------------------------------------------ route read
def plan_speed(tr):
    """mean over knots 10..29 of |tr[k]-tr[k-1]|/0.2 per window; tr [n,30,2]"""
    step = np.hypot(tr[:, 1:, 0] - tr[:, :-1, 0], tr[:, 1:, 1] - tr[:, :-1, 1]) / DT
    return step[:, [k - 1 for k in KB]].mean(1)


def route_data(kind, age):
    """pooled over seeds 0,1: y = plan speed, v_own, v_cam (aged only), v_scene, group"""
    ys, vo, vc, vs, gr = [], [], [], [], []
    for k in (0, 1):
        A = SP.load_run(kind, age, k)
        y, vsc = plan_speed(A["cl"]), plan_speed(A["g"])
        if age == "aged":
            z = np.load(SP.REC[kind][k], allow_pickle=True)
            kr = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(z["ci"], z["t0"]))}
            ri = np.array([kr[key] for key in SP.keyed(A)], dtype=np.int64)
            own, lg = z["own"][ri][:, SP.P, 3], z["logged"][ri][:, SP.P, 3]
        else:
            fs = sorted(glob.glob(f"{SP.DUMP_ROOT[kind]}/I10{kind}_{SP.FORM[age]}_s{k}/dump_I10{kind}_{SP.FORM[age]}_s{k}_m10_causal_heads/ep*.npz"))
            own = lg = np.concatenate([np.load(f)["v0"] for f in fs])
        ys.append(y), vo.append(own), vc.append(lg), vs.append(vsc), gr.append(np.asarray(A["clip_index"]))
    c = np.concatenate
    return {"y": c(ys), "v_own": c(vo), "v_cam": c(vc), "v_scene": c(vs), "group": c(gr)}


def design(d, names):
    return np.stack([d[n] for n in names] + [np.ones_like(d["y"])], 1)


def episode_sums(X, y, grp, eps):
    idx = np.searchsorted(eps, grp)
    assert (eps[idx] == grp).all()
    p = X.shape[1]
    xtx, xty = np.zeros((len(eps), p, p)), np.zeros((len(eps), p))
    np.add.at(xtx, idx, X[:, :, None] * X[:, None, :])
    np.add.at(xty, idx, X * y[:, None])
    return xtx, xty


def solve(xtx, xty):
    return np.einsum("...ij,...j->...i", np.linalg.pinv(xtx), xty)


def route_read(arms, names, B=2000, seed=0):
    """arms ordered (control, lever).  Least squares with intercept of y on `names` per arm, episode-cluster bootstrap (one set of draws shared by all arms), and the difference lever - control under the same resampling."""
    eps = np.unique(np.concatenate([d["group"] for d in arms.values()]))
    k = len(eps)
    rng = np.random.default_rng(seed)
    cnt = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(B)]).astype(np.float64)
    out, boots = {}, {}
    for lab, d in arms.items():
        X, y = design(d, names), d["y"]
        xtx, xty = episode_sums(X, y, d["group"], eps)
        beta = solve(xtx.sum(0), xty.sum(0))
        bb = solve(np.einsum("be,eij->bij", cnt, xtx), cnt @ xty)
        boots[lab] = bb
        cn = names + ["intercept"]
        out[lab] = {"n_windows": int(len(y)), "n_episodes": int(len(np.unique(d["group"]))),
                    "coef": {c: {"b": float(beta[i]), "ci95": [float(np.percentile(bb[:, i], 2.5)), float(np.percentile(bb[:, i], 97.5))]} for i, c in enumerate(cn)},
                    "corr_regressors": np.corrcoef(np.stack([d[n] for n in names], 0)).tolist(), "regressors": list(names)}
    labs = list(arms)
    if len(labs) == 2:
        a, b = labs[1], labs[0]
        cn = names + ["intercept"]
        diff = {}
        for i, c in enumerate(cn):
            pt = out[a]["coef"][c]["b"] - out[b]["coef"][c]["b"]
            bd = boots[a][:, i] - boots[b][:, i]
            diff[c] = {"b": float(pt), "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}
        out["difference_%s_minus_%s" % (a, b)] = diff
    return out


# ------------------------------------------------------------------ controls
def load_dump(d):
    fs = sorted(glob.glob(f"{d}/ep*.npz"))
    acc = {}
    for f in fs:
        with np.load(f) as z:
            for n in z.files:
                acc.setdefault(n, []).append(np.asarray(z[n]))
    return {n: np.concatenate(v) for n, v in acc.items()}, len(fs)


C1_ARRAYS = ("g", "v0", "cl", "ol", "fl", "ha0", "eid")


def c1_compare(cand_dir, banked_dir, n_expected=64, arrays=C1_ARRAYS):
    """C1 comparator (recomputed from the two dump folders): every window of the candidate (the tool's --max-windows 64 subset) is found in the banked dump by (clip_index, ws); PREREG_L2_B_AM2 section 1: `eid` is EQUAL
    exactly and every float array is equal or within max |diff| <= C1_TOL (1e-3; NaN equals NaN, a NaN against a number fails).  max_abs_diff and the number of exactly equal windows are recorded beside.
    pass needs n == n_expected."""
    if not os.path.isdir(cand_dir) or not glob.glob(f"{cand_dir}/ep*.npz"):
        return {"pass": False, "problem": f"no candidate dump under {cand_dir}"}
    C, nc = load_dump(cand_dir)
    Bk, nb = load_dump(banked_dir)
    kb = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(Bk["clip_index"], Bk["ws"]))}
    kc = [(int(c), int(t)) for c, t in zip(C["clip_index"], C["ws"])]
    miss = [k for k in kc if k not in kb]
    res = {"n_candidate_windows": len(kc), "n_expected": n_expected, "n_banked_windows": len(kb), "n_candidate_files": nc, "n_banked_files": nb, "keys_missing_in_banked": len(miss), "duplicate_candidate_keys": len(kc) - len(set(kc)), "arrays": {}}
    if miss or not kc:
        res.update({"pass": False, "problem": "candidate windows not found in the banked dump" if miss else "empty candidate"})
        return res
    ri = np.array([kb[k] for k in kc], dtype=np.int64)
    all_eq, n_exact = True, np.ones(len(kc), bool)
    for n in arrays:
        if n not in C or n not in Bk:
            res["arrays"][n] = {"equal": False, "problem": "array missing"}
            all_eq = False
            continue
        a, b = C[n], Bk[n][ri]
        exact = a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))
        if n in C1_EXACT or not (a.shape == b.shape):
            eq = exact
        else:
            af, bf = a.astype(np.float64), b.astype(np.float64)
            nan_ok = bool(np.array_equal(np.isnan(af), np.isnan(bf)))
            fin = ~np.isnan(af)
            eq = exact or (nan_ok and (not fin.any() or float(np.abs(af[fin] - bf[fin]).max()) <= C1_TOL))
        w = (a == b) | (np.isnan(a.astype(np.float64)) & np.isnan(b.astype(np.float64))) if a.shape == b.shape else np.zeros(len(kc), bool)
        n_exact &= w.reshape(len(kc), -1).all(1) if a.shape == b.shape else False
        mx = float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.shape == b.shape and a.size else None
        res["arrays"][n] = {"equal": eq, "exactly_equal": exact, "max_abs_diff": mx, "bar": "exact" if n in C1_EXACT else f"exact or max|diff| <= {C1_TOL}"}
        all_eq &= eq
    res["n_windows_exactly_equal"] = int(np.asarray(n_exact).sum())
    res["pass"] = bool(all_eq and len(kc) == n_expected and res["duplicate_candidate_keys"] == 0)
    if not res["pass"]:
        res["problem"] = "arrays differ" if not all_eq else f"{len(kc)} candidate windows, expected {n_expected}"
    return res


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def c2_probe(sc):
    """C2 on one selfcheck dict: along_head_probe numbers recomputed against PREREG's bars (identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0);
    the record's own `pass` is reported beside and never used."""
    p = (sc or {}).get("along_head_probe") if isinstance(sc, dict) else None
    if not isinstance(p, dict):
        return {"pass": False, "problems": ["no along_head_probe in the selfcheck"]}
    bad = []
    for key in ("identity_max_abs", "bias_x_err", "loss_grad_last_layer", "control_y_head_grad", "control_prior_grad"):
        if not _num(p.get(key)):
            bad.append(f"{key} reads {p.get(key)!r}: not a finite number")
    if not bad:
        if not p["identity_max_abs"] == 0.0:
            bad.append(f"identity_max_abs {p['identity_max_abs']!r} != 0.0")
        if not p["bias_x_err"] <= 1e-4:
            bad.append(f"bias_x_err {p['bias_x_err']!r} > 1e-4")
        if not p["loss_grad_last_layer"] > 0:
            bad.append(f"loss_grad_last_layer {p['loss_grad_last_layer']!r} is not > 0")
        if not p["control_y_head_grad"] == 0.0:
            bad.append(f"control_y_head_grad {p['control_y_head_grad']!r} != 0.0")
        if not p["control_prior_grad"] == 0.0:
            bad.append(f"control_prior_grad {p['control_prior_grad']!r} != 0.0")
    return {"pass": not bad, "problems": bad, "numbers": {k: p.get(k) for k in ("identity_max_abs", "bias_x_err", "bias_x_at_6s", "loss_grad_last_layer", "control_y_head_grad", "control_prior_grad")},
            "record_own_pass_field_NOT_USED": p.get("pass"), "levers_along_head": ((sc.get("levers") or {}).get("along_head") if isinstance(sc.get("levers"), dict) else None)}


def selfcheck_path(arm, runs=RUNS):
    for c in [f"{runs}/{arm}/selfcheck/selfcheck.json"] + sorted(glob.glob(f"{runs}/{arm}/gpu_smoke/**/selfcheck.json", recursive=True)) + [f"{runs}/{arm}/train/selfcheck.json"]:
        if os.path.isfile(c):
            return c
    return None


def c2_check(runs=RUNS, arms=("L2B_s0", "L2B_s1")):
    rows = {}
    for a in arms:
        p = selfcheck_path(a, runs)
        if p is None:
            rows[a] = {"pass": False, "problems": [f"no selfcheck.json under {runs}/{a} (selfcheck/, gpu_smoke/**, train/)"]}
            continue
        try:
            r = c2_probe(json.load(open(p, encoding="utf-8")))
        except (OSError, ValueError) as e:
            r = {"pass": False, "problems": [f"selfcheck unreadable: {e!r}"]}
        r["path"] = p
        rows[a] = r
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}


def c3_ckpt(path, tree=READ_TREE, prefix="along_head.", weight_key="along_head.2.weight", require_prefix=True):
    """C3 on one checkpoint: (a) <weight_key> in the model state is non-zero, (b) every parameter named <prefix>* has optimiser state (Adam allocates state lazily: a registered parameter with no entry never got a gradient), the
    index -> name map rebuilt from the BUILT model the way the trainer's optimiser was (decay = named_parameters with requires_grad and ndim >= 2, then no-decay), its group sizes and the shapes of the stored state checked against it
    (a map that cannot be verified is a FAIL, never a guess), (c) the checkpoint loads STRICT into read_tree_l2b's model (cfg.along_head 'on' builds the head; no missing or unexpected key)."""
    import torch
    for p_ in (tree + "/stack", tree + "/taniteval"):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    from tanitad.models import v8f_mini as M
    bad = []
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = M.V8FMiniConfig(**ck["cfg"])
    model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    try:
        model.load_state_dict(ck["model"], strict=True)
        strict_ok = True
    except Exception as e:  # noqa: BLE001
        strict_ok = False
        bad.append("strict load into read_tree_l2b failed: " + repr(e)[:200])
    w = ck["model"].get(weight_key)
    wsum = float(w.abs().sum()) if w is not None else None
    if w is None or not wsum > 0.0:
        bad.append(f"{weight_key} is {'absent' if w is None else 'all zero'} in the checkpoint")
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    order = [(n, p) for n, p in named if p.ndim >= 2] + [(n, p) for n, p in named if p.ndim < 2]
    opt = ck.get("opt") or {}
    groups = opt.get("param_groups") or []
    n_reg = sum(len(g["params"]) for g in groups)
    state = opt.get("state") or {}
    mapped_ok = n_reg == len(order) and [len(g["params"]) for g in groups][:2] == [sum(p.ndim >= 2 for _, p in named), sum(p.ndim < 2 for _, p in named)]
    if not mapped_ok:
        bad.append(f"optimiser registers {n_reg} parameters in groups {[len(g['params']) for g in groups]}, the built model has {len(order)} trainable ({sum(p.ndim >= 2 for _, p in named)} decay): the index map cannot be verified")
    idx_of = {}
    if mapped_ok:
        flat = [i for g in groups[:2] for i in g["params"]]
        idx_of = {n: i for (n, _), i in zip(order, flat)}
        shape_bad = [n for n, p in order if idx_of[n] in state and "exp_avg" in state[idx_of[n]] and tuple(state[idx_of[n]]["exp_avg"].shape) != tuple(p.shape)]
        if shape_bad:
            mapped_ok = False
            bad.append(f"stored optimiser state shapes disagree with the rebuilt map for {shape_bad[:3]}: the map is wrong")
    heads = [n for n, _ in order if n.startswith(prefix)]
    if require_prefix and not heads:
        bad.append(f"the built model has no trainable {prefix}* parameter (head off?)")
    no_state = [n for n in heads if mapped_ok and not (idx_of.get(n) in state and "exp_avg" in state[idx_of[n]])]
    if no_state:
        bad.append(f"{prefix}* parameters with NO optimiser state (never received a gradient): {no_state}")
    return {"path": path, "pass": not bad and mapped_ok and strict_ok, "problems": bad, "weight_key": weight_key, "weight_abs_sum": wsum, "head_params": heads, "head_params_without_state": no_state,
            "n_registered": n_reg, "n_trainable_built": len(order), "map_verified": bool(mapped_ok), "strict_load_ok": strict_ok, "cfg_along_head": getattr(cfg, "along_head", None),
            "sha256": sha256_file(path), "bytes": os.path.getsize(path)}


def c3_check(runs=RUNS, arms=("L2B_s0", "L2B_s1"), tree=READ_TREE):
    rows = {}
    for a in arms:
        p = f"{runs}/{a}/train/ckpt_last.pt"
        try:
            rows[a] = c3_ckpt(p, tree)
        except Exception as e:  # noqa: BLE001
            rows[a] = {"path": p, "pass": False, "problems": ["checkpoint check raised: " + repr(e)[:300]]}
    return {"pass": all(r["pass"] for r in rows.values()), "arms": rows}


def window_keys(kind, age, k):
    A = SP.load_run(kind, age, k)
    return set(SP.keyed(A))


def c4_keys(arm_kind="L2B", ctl_kind="T6", blind=True):
    """C4: every rollout's window keys equal T6's (the same banked grids): the primary aged and fresh runs per seed (gating); the blind aged runs per seed (reported, and a mismatch makes that blind read BLOCKED)"""
    rows, ok = {}, True
    for age in ("aged", "fresh"):
        for k in (0, 1):
            try:
                a, c = window_keys(arm_kind, age, k), window_keys(ctl_kind, age, k)
                r = {"n_arm": len(a), "n_T6": len(c), "equal": a == c, "n_only_arm": len(a - c), "n_only_T6": len(c - a)}
            except Exception as e:  # noqa: BLE001
                r = {"equal": False, "problem": repr(e)[:200]}
            rows[f"{age}_s{k}"] = r
            ok &= bool(r["equal"])
    bl = {}
    if blind:
        for kd in BLIND_KINDS:
            for k in (0, 1):
                try:
                    a, c = window_keys(kd, "aged", k), window_keys(ctl_kind, "aged", k)
                    bl[f"{kd}_s{k}"] = {"n": len(a), "equal_to_T6_aged": a == c}
                except Exception as e:  # noqa: BLE001
                    bl[f"{kd}_s{k}"] = {"equal_to_T6_aged": None, "problem": repr(e)[:160]}
    return {"pass": bool(ok), "primary": rows, "blind_reported": bl}


def c4_share(blocks):
    n = sum(len(b["valid"]) for b in blocks)
    ex = sum(int((~b["valid"]).sum()) for b in blocks)
    return {"n_aged": int(n), "n_excluded": int(ex), "share": ex / n, "per_seed_share": [float((~b["valid"]).mean()) for b in blocks]}


def prereg_pins(pins=PREREG):
    rows = {p: {"expected": s, "found": (sha256_file(p) if os.path.isfile(p) else None)} for p, s in pins.items()}
    for r in rows.values():
        r["pass"] = r["found"] == r["expected"]
    return {"pass": all(r["pass"] for r in rows.values()), "files": rows}


def replay_fidelity(out_dir, rec_path):
    """beside (not a PREREG control): the replay record's own-vs-logged offsets against the run's own preroll_offsets file (kind 'model'): pearson >= 0.99, median |d| <= 0.01 m, same window count"""
    fs = sorted(glob.glob(f"{out_dir}/ticks/preroll_offsets_*.npz"))
    if not fs or not os.path.isfile(rec_path):
        return {"pass": False, "problem": "offsets file or record missing"}
    z = np.load(rec_path, allow_pickle=True)
    o = np.load(fs[0])
    m = o["kind"] == "model"
    b = {(int(c), int(t)): float(d) for c, t, d in zip(o["ci"][m], o["t0"][m], o["dpos"][m])}
    try:
        bd = np.array([b[(int(c), int(t))] for c, t in zip(z["ci"], z["t0"])])
    except KeyError as e:
        return {"pass": False, "problem": f"record window {e} not in the offsets file"}
    ad = np.abs(bd - z["dpos"])
    pr = float(np.corrcoef(bd, z["dpos"])[0, 1])
    return {"n": int(len(bd)), "n_banked_model": len(b), "pearson": pr, "median_abs_d_m": float(np.median(ad)), "max_abs_d_m": float(ad.max()), "pass": bool(pr >= 0.99 and np.median(ad) <= 0.01 and len(bd) == len(b))}


# ------------------------------------------------------------------ fresh guard
def fresh_guard(beside):
    """every FRESH four-family cell where L2B is separated worse than T6 (verdict WORSE: interval above 0, both seeds above 0, |D| > the T6 seed-spread floor), with value, interval, per-seed, floor; cells whose interval excludes 0
    with |D| <= F in the worse direction, and cells not computable, are listed apart (never dropped); STRATEGIC fresh cells with value and interval when the engine kept them, else the family string.  A missing or errored
    engine reads NOT-COMPUTABLE, never a pass.  Pure."""
    if not isinstance(beside, dict) or not isinstance(beside.get("frozen_decide"), dict) or FRESH_PAIR not in beside["frozen_decide"]:
        return {"status": "NOT-COMPUTABLE", "why": "BESIDE_FAMILIES.json has no frozen_decide for " + FRESH_PAIR + " (engine failed or not run)", "worse_cells": []}
    pr = beside["frozen_decide"][FRESH_PAIR]
    worse, straddle_worse, n = [], [], 0
    for name, c in (pr.get("cells") or {}).items():
        n += 1
        row = {"cell": name, "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": c.get("verdict")}
        if c.get("verdict") == "WORSE":
            worse.append(row)
        elif c.get("straddle_sign_verdict") == "WORSE":
            straddle_worse.append(row)
        elif c.get("verdict") == "NOT-COMPUTABLE":
            row["note"] = "NOT-COMPUTABLE: " + str(c.get("why"))
            straddle_worse.append(dict(row, listed_because="not computable"))
    ae = beside.get("aged_engine") or {}
    sc = (ae.get("fresh_strategic_cells") or {}).get(FRESH_PAIR)
    fam = (ae.get("fresh_strategic_families") or {}).get(FRESH_PAIR)
    strat = {"family": fam, "cells": sc}
    if isinstance(sc, list):
        for c in sc:
            n += 1
            if c.get("verdict") == "WORSE":
                worse.append({"cell": f"STRATEGIC:pos_{c.get('arc_m')}m", "D": c.get("D"), "interval": c.get("interval"), "per_seed": c.get("per_seed"), "F": c.get("F"), "verdict": "WORSE"})
    elif fam in ("WORSE", "MIXED"):
        worse.append({"cell": "STRATEGIC (family only: the engine kept no cell values)", "D": None, "interval": None, "verdict": fam})
    elif fam is None:
        strat["note"] = "fresh STRATEGIC not read (engine failed): NOT-COMPUTABLE"
    status = "WORSE-CELLS-LISTED" if worse else ("NOT-COMPUTABLE-PART" if strat.get("note") else "NONE-SEPARATED-WORSE")
    return {"status": status, "pair": FRESH_PAIR, "n_cells_read": n, "worse_cells": worse, "straddle_or_uncomputable_listed_apart": straddle_worse, "strategic_fresh": strat,
            "families_fresh": pr.get("families"), "note": "reported with every name; estimator: episode-cluster bootstrap, seeds pooled; a separated cell answers the episode question only (H-ESTIM-SEED-1)"}


# ------------------------------------------------------------------ main
def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    runs = a[a.index("--runs") + 1] if "--runs" in a else RUNS
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    c1 = c1_compare(C1_DIR + "/dump_I10T6c1_RR50E1P30_s0_m10_causal_heads", BANKED_T6_S0_AGED, 64)
    json.dump(c1, open(HERE + "/C1_L2B.json", "w", encoding="utf-8"), indent=1)
    print("C1", c1["pass"], "(reported, not gating: AM3)", flush=True)
    c1full = c1_compare(C1FULL_DUMP, BANKED_T6_S0_AGED, N_WIN_SEED)
    json.dump(c1full, open(HERE + "/C1FULL_L2B.json", "w", encoding="utf-8"), indent=1)
    print("C1_full", c1full["pass"], flush=True)
    if "--c1-only" in a:
        return 0 if c1full["pass"] else 2
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim", "prereg": list(PREREG), "bar_m": BAR,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, same resampling of episodes for both seeds; episode question only (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, l2b_read.py"}
    ctl = {"P0": prereg_pins(), "C1": dict(c1, gating=False, note="FAILED as registered (AM2 bar); reported, not gating (PREREG_L2_B_AM3 section 3)"), "C1_full": c1full}
    ctl["C2"] = c2_check(runs)
    ctl["C3"] = c3_check(runs)
    ctl["C4"] = c4_keys()
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    bL, bT = [blk("L2B", k) for k in (0, 1)], [blk("T6", k) for k in (0, 1)]
    ctl["C4"]["share_beside"] = {"L2B": c4_share(bL), "T6": c4_share(bT), "limit_of_the_dose_read": 0.02, "n_aged_expected": N_AGED}
    D = delta(bL, bT, "ex_a")
    res["F_card_m"] = F_CARD
    res["D_B"] = D
    res["name"] = name_of(D, ok, F_CARD)
    res["meaning_committed"] = MEANING_TABLE
    res["meaning_of_this_name"] = MEANING.get(res["name"])
    res["stated_guess_before_data"] = STATED_GUESS
    json.dump(res, open(HERE + "/RESULT_L2B.json", "w", encoding="utf-8"), indent=1)         # primary banked before the blind reads and the beside block
    dB, gB, _, _ = paired(bL, bT, "ex_a")
    blind = {}
    for mode in ("cam", "off"):
        r = blind_read(mode)
        if r["status"] == "READ":
            dX, gX = r.pop("_pooled")
            r["S"] = s_stat(dB, gB, dX, gX)
            kb = ctl["C4"]["blind_reported"]
            if not all(kb.get(f"{kd}_s{k}", {}).get("equal_to_T6_aged") for kd in (("L2B" + mode), ("T6" + mode)) for k in (0, 1)):
                r = {"status": "BLOCKED", "why": "a blind run's window keys differ from T6's (C4 blind)", "detail": {kd: kb.get(kd) for kd in kb if kd.endswith(("_s0", "_s1")) and mode in kd}}
        blind[mode] = r
    res["blind_reads"] = blind
    s_cam = blind["cam"].get("S") if blind["cam"].get("status") == "READ" else None
    s_off = blind["off"].get("S") if blind["off"].get("status") == "READ" else None
    d_off = blind["off"].get("D") if blind["off"].get("status") == "READ" else None
    res["wording"] = wording(res["name"], s_cam, s_off, d_off, F_CARD)
    json.dump(res, open(HERE + "/RESULT_L2B.json", "w", encoding="utf-8"), indent=1)
    try:
        ra = {"T6": route_data("T6", "aged"), "L2B": route_data("L2B", "aged")}
        rf = {"T6": route_data("T6", "fresh"), "L2B": route_data("L2B", "fresh")}
        res["route_read_names_nothing"] = {"aged": route_read(ra, ["v_own", "v_cam", "v_scene"]), "fresh_beside": route_read(rf, ["v_own", "v_scene"]),
                                          "reading": "a gain carried by v_cam uses the frame/odometry mismatch (T1-kin-only), not transferable driving; carried by v_scene = the scene route. Reported, not a name."}
    except Exception as e:  # noqa: BLE001
        res["route_read_names_nothing"] = {"error": repr(e)}
    json.dump(res, open(HERE + "/RESULT_L2B.json", "w", encoding="utf-8"), indent=1)
    bs = {"note": "names nothing"}
    try:
        bs["cross_track_delta_L2B_minus_T6"] = delta(bL, bT, "ex_c")
    except Exception as e:  # noqa: BLE001
        bs["cross_error"] = repr(e)
    try:
        import statepart4 as SP4
        bs["beta_on_dv_times_t_k"] = {"L2B": SP4.beta([SP4.block("L2B", k) for k in (0, 1)]), "T6": SP4.beta([SP4.block("T6", k) for k in (0, 1)])}
    except Exception as e:  # noqa: BLE001
        bs["beta_error"] = repr(e)
    bs["dv_hat_of_the_trained_head"] = "NOT READ: the replay record carries no dv_hat (keys ci, t0, own, logged, gt, dpos, dpsi_deg, dv)"
    rf_ = {}
    for kd in ("L2B",) + BLIND_KINDS:
        for k in (0, 1):
            rf_[f"{kd}_s{k}"] = replay_fidelity(f"{OUT_T1}/I10{kd}_{SP.FORM['aged']}_s{k}", f"{REPLAY}/REC_{kd}_s{k}.npz")
    bs["replay_fidelity_beside_not_a_control"] = rf_
    try:
        bs["four_families_L2B_minus_T6"] = json.load(open(HERE + "/BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_L2B_minus_T6"] = {"error": repr(e)}
    res["beside_names_nothing"] = bs
    res["fresh_guard"] = fresh_guard(bs["four_families_L2B_minus_T6"] if isinstance(bs.get("four_families_L2B_minus_T6"), dict) else None)
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE + "/RESULT_L2B.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "controls": {c: ctl[c]["pass"] for c in ctl}, "D_B": D, "wording": res["wording"], "fresh_guard": res["fresh_guard"]["status"], "fresh_worse_cells": res["fresh_guard"]["worse_cells"]}, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
