#!/usr/bin/env python3
"""scr_core -- SCR-REWEIGHT (PREREG_SCR_REWEIGHT.md, DRAFT): can a <= 8-weight re-weighting of (A1X-C's `blended` rank key + R10-SCR's trained per-term heads),
FITTED on the held-out navtrain selection sample, pick better candidates than the `blended` key alone?  ZERO TRAINING of any network.  CPU / numpy / scipy only
(imports no torch, so it can run next to a launch gate).

Pure parts (unit-tested, no I/O): the e9 survivor rule in numpy, the seven-feature table, the expected-regret listwise loss + gradient, the linear (M1) and
tiny-MLP (M2) fitters, leave-one-log-out / leave-one-drive-out folds, the controls, the outcome rule.  I/O parts: `fit-eval` (the sample read),
`freeze` (all-30-logs weights file), `pick` (navtest picks -> seam), `confirm-read` (navtest paired read).  The navtest parts REFUSE to run without
`$GO_FILE` (a file the MM writes; no script of this kit writes it) and, for `pick`, a frozen weights file whose sha256 equals the one pinned on the command line.

    python -I scr_core.py fit-eval --sample-inputs navtrain_sample_inputs.json.gz --fan-s0 fan_R8_LEGAL.npz --fan-s1 fan_R8_LEGAL_s1.npz
        --scores-s0 DIR --scores-s1 DIR --seam-s0 seam_R8_LEGAL.npz --seam-s1 seam_R8_LEGAL_s1.npz --navsim-ci navsim_ci.py --bridge-py bridge.py
        --nt-heldout nt_heldout.json --nt-heldout-sha256 4b5b1aee... --out-dir OUT [--n-boot 2000] [--shuffles 10]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

SCHEMA = "tanitad.scr_reweight/1"
PREREG = "PREREG_SCR_REWEIGHT.md"
N_CAND = 149
TERMS = ("nc", "dac", "ttc", "c", "ep")          # == refcv10_scorer.TERMS (the heads' output order)
FEATURES = ("blended", "logit_nc", "logit_dac", "logit_ttc", "logit_c", "logit_ep", "rel_len")   # the ONLY features (PREREG sec. 2); 7 weights
#: everything a feature may be computed from: keys of the model's own output at inference. Nothing else is admissible (no GT, no PDM label, no ego future).
ADMISSIBLE_SOURCES = ("sel_score_v3", "r10_term_logits", "anchor_traj")
EP_FLOOR_M = 5.0                                  # NAVSIM progress_distance_threshold (MEASURED, selfix results/read/sp/progress_threshold.json: 5.0 in all four hydra configs)
SEEDS = {"s0": "R8_LEGAL", "s1": "R8_LEGAL_s1"}
# ---- fixed hyper-parameters (PREREG sec. 3; none is tuned on any data) ------------------------------------------------------------------------------------
LAMBDA = 1e-2                                     # ridge on the weights, in PDMS x100 points of regret per unit w^2
W_START_SCALE = 3.0                               # M1 starts at 3 * e_blended (so the start reproduces the blended pick)
MAXITER = 200
MLP_HIDDEN = 8
MLP_SEEDS = (0, 1, 2)
N_BOOT = 2000
BOOT_SEED = 0
BAR_G = 1.0                                       # PASS: mean gain over the two seeds >= +1.0 PDMS (x100 units)
BAR_G_SEED = 0.5                                  # and every seed >= +0.5, and the leave-drive-out point >= +0.5 at both seeds
BAR_H_MIN = 3.0                                   # ceiling gate: the oracle headroom over the blended pick must be >= 3.0 (E-NS-HEAD's PARTIAL floor)
SHUFFLE_MEAN_MAX = 0.2                            # control C4: mean gain of a shuffled-label fit <= +0.2 ...
SHUFFLE_ANY_MAX = 0.5                             #            ... and no shuffle seed reaches +0.5
LEAK_RECOVERY_MIN = 0.90                          # control C5: the leak arm recovers >= 90 % of H
NT_BAR_D = 0.15                                   # navtest confirm PASS bar (== SELFIX: ~2 x F_inf 0.0709)
ID_TOL = 5e-4                                     # navtest: own seam scores equal the banked attr scores within 5e-4 per seed (as the SELFIX card)


class ScrRefused(RuntimeError):
    """An input is missing, mis-shaped or inadmissible; the read is refused rather than guessed."""


# ======================================================================================================================================================
# pure: the e9 survivor rule (numpy replica of refc_v3.e9_rank, refc_v3.py:1176-1203) and the feature table
# ======================================================================================================================================================
def e9_rank_np(key, reach=None, ceil=None, emit=None):
    """The rank key AFTER e9_rank's masks; -inf = cannot win.  Exactly the torch function's three steps, dead-row rules included."""
    key = np.asarray(key, np.float64)
    rank = key.copy()
    if reach is not None:
        rank = np.where(np.asarray(reach, bool), rank, -np.inf)
    if ceil is not None:
        both = np.where(np.asarray(ceil, bool), rank, -np.inf)
        dead = ~np.isfinite(both).any(axis=1)
        rank = np.where(dead[:, None], rank, both)
    if emit is not None:
        ek = np.asarray(emit, bool)
        r2 = np.where(ek, rank, -np.inf)
        dead = ~np.isfinite(r2).any(axis=1)
        rank = np.where(dead[:, None], np.where(ek, key, -np.inf), r2)
    return rank


def allowed_set(fan: dict):
    """[U, 149] bool: the candidates e9_rank lets win (the survivor set S).  Built by ranking a constant key through the same rule."""
    n = fan["anchor_traj"].shape[0]
    z = np.zeros((n, fan["anchor_traj"].shape[1]))
    return np.isfinite(e9_rank_np(z, fan.get("reach_keep"), fan.get("ceil_keep"), fan.get("r8_emit_keep")))


def pick_by_key(key, fan: dict):
    """argmax of `key` after the e9 masks (first maximum on ties, as torch.argmax)."""
    return np.argmax(e9_rank_np(key, fan.get("reach_keep"), fan.get("ceil_keep"), fan.get("r8_emit_keep")), axis=1).astype(np.int64)


def path_len(anchor_traj):
    """[U, N] candidate path length: sum of segment lengths from the origin over its 8 poses (refcv8_conditioning._path_len)."""
    p = np.asarray(anchor_traj, np.float64)
    q = np.concatenate([np.zeros(p.shape[:-2] + (1, 2)), p], axis=-2)
    return np.linalg.norm(q[..., 1:, :] - q[..., :-1, :], axis=-1).sum(-1)


def rel_len(anchor_traj, floor_m: float = EP_FLOOR_M):
    """EP_geom of refcv10_scorer.ep_geom: L / max_c' L over the FULL fan; 1 for the whole row when the row's longest path is below `floor_m`."""
    L = path_len(anchor_traj)
    mx = L.max(axis=1, keepdims=True)
    return np.where(mx < floor_m, 1.0, L / np.maximum(mx, 1e-9))


def assert_feature_whitelist(names, sources=ADMISSIBLE_SOURCES):
    """The guard of PREREG sec. 2: the feature list must be exactly FEATURES, every one computed from the model's own output keys."""
    if tuple(names) != FEATURES:
        extra = [n for n in names if n not in FEATURES]
        raise ScrRefused(f"feature list {tuple(names)} != the registered {FEATURES} (inadmissible / unregistered: {extra}); a feature derived from the future, "
                         f"a PDM label or the GT human path is refused; adding one needs a new card")
    return True


def build_features(fan: dict, names=FEATURES):
    """[U, 149, 7] float64 from the dump alone (sel_score_v3, r10_term_logits, anchor_traj)."""
    assert_feature_whitelist(names)
    for k in ADMISSIBLE_SOURCES:
        if k not in fan:
            raise ScrRefused(f"dump lacks {k!r}: the roll did not export the per-candidate key / heads (keys: {sorted(fan)[:30]})")
    lg = np.asarray(fan["r10_term_logits"], np.float64)
    if lg.ndim != 3 or lg.shape[1:] != (N_CAND, len(TERMS)):
        raise ScrRefused(f"r10_term_logits {lg.shape} != (U, {N_CAND}, {len(TERMS)})")
    cols = [np.asarray(fan["sel_score_v3"], np.float64)] + [lg[..., i] for i in range(len(TERMS))] + [rel_len(fan["anchor_traj"])]
    X = np.stack(cols, axis=-1)
    if not np.isfinite(X).all():
        raise ScrRefused("a non-finite feature in the dump")
    return X


def standardise_stats(X, A):
    """Fit-fold statistics: per-feature std of the row-centred feature over allowed entries.  Row-centring is a no-op for a softmax / argmax."""
    Xc = X - _row_mean(X, A)
    m = A[..., None]
    n = max(int(A.sum()), 1)
    sd = np.sqrt(((Xc * m) ** 2).sum((0, 1)) / n)
    return np.where(sd < 1e-9, 1.0, sd)


def _row_mean(X, A):
    m = A[..., None].astype(np.float64)
    return (X * m).sum(1, keepdims=True) / np.maximum(m.sum(1, keepdims=True), 1.0)


def to_z(X, A, sd):
    return (X - _row_mean(X, A)) / sd


# ======================================================================================================================================================
# pure: the loss (expected regret of a softmax over the survivors) and the two fitters
# ======================================================================================================================================================
def regret(pdms, A):
    """[U, N] regret in PDMS x100 points against the best survivor (0 outside S)."""
    p = np.where(A, pdms, -np.inf)
    best = p.max(axis=1, keepdims=True)
    return np.where(A, 100.0 * (best - pdms), 0.0)


def _softmax_masked(s, A):
    s = np.where(A, s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    e = np.where(A, np.exp(s), 0.0)
    return e / e.sum(axis=1, keepdims=True)


def softmax_regret(s, R, A):
    """(loss, dL/ds): mean_i sum_c p_ic R_ic and its gradient wrt the scores (temperature folded into the scores)."""
    p = _softmax_masked(s, A)
    er = (p * R).sum(1, keepdims=True)
    return float((p * R).sum(1).mean()), p * (R - er) / s.shape[0]


def fit_linear(Z, R, A, w0=None, lam: float = LAMBDA, maxiter: int = MAXITER):
    """M1: scores s = Z @ w; minimise softmax-regret + lam * ||w||^2 with L-BFGS-B from w0 (default W_START_SCALE * e_blended)."""
    from scipy.optimize import minimize
    k = Z.shape[-1]
    if w0 is None:
        w0 = np.zeros(k)
        w0[0] = W_START_SCALE

    def fun(w):
        loss, ds = softmax_regret(Z @ w, R, A)
        return loss + lam * float(w @ w), np.einsum("ic,ick->k", ds, Z) + 2.0 * lam * w

    r = minimize(fun, np.asarray(w0, np.float64), jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x, {"loss": float(r.fun), "nit": int(r.nit), "success": bool(r.success)}


def _mlp_unpack(th, k, h):
    i = 0
    W1 = th[i:i + k * h].reshape(k, h); i += k * h
    b1 = th[i:i + h]; i += h
    w2 = th[i:i + h]; i += h
    return W1, b1, w2


def mlp_n_params(k=len(FEATURES), h=MLP_HIDDEN):
    return k * h + h + h


def mlp_scores(th, Z, h=MLP_HIDDEN):
    W1, b1, w2 = _mlp_unpack(th, Z.shape[-1], h)
    return np.tanh(Z @ W1 + b1) @ w2


def fit_mlp(Z, R, A, seed: int, lam: float = LAMBDA, maxiter: int = MAXITER, h: int = MLP_HIDDEN):
    """M2 (secondary, beside only): 7 -> 8 tanh -> 1, 80 parameters, no output bias (a shift cannot change a softmax); same loss, same ridge."""
    from scipy.optimize import minimize
    k = Z.shape[-1]
    rng = np.random.default_rng(1_300_000 + int(seed))
    th0 = np.concatenate([rng.normal(0, 0.3, k * h), np.zeros(h), rng.normal(0, 0.3, h)])
    th0[(k * h + h):] += 0.0

    def fun(th):
        W1, b1, w2 = _mlp_unpack(th, k, h)
        a = np.tanh(Z @ W1 + b1)
        s = a @ w2
        loss, ds = softmax_regret(s, R, A)
        gw2 = np.einsum("ic,ich->h", ds, a)
        da = ds[..., None] * w2
        dp = da * (1.0 - a ** 2)
        gW1 = np.einsum("ick,ich->kh", Z, dp)
        gb1 = dp.sum((0, 1))
        g = np.concatenate([gW1.ravel(), gb1, gw2]) + 2.0 * lam * th
        return loss + lam * float(th @ th), g

    r = minimize(fun, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    return r.x, {"loss": float(r.fun), "nit": int(r.nit), "success": bool(r.success)}


# ======================================================================================================================================================
# pure: folds, cross-validated picks, controls
# ======================================================================================================================================================
def drive_of(log_name: str) -> str:
    """nuPlan drive = '<date>_<vehicle>' (the log name up to its second '_'): same rule as navsim_ci.drive_of."""
    return "_".join(str(log_name).split("_")[:2])


def make_folds(logs, unit: str = "log"):
    """List of (held_out_group, eval_token_indices, fit_token_indices); `unit` = 'log' (leave-one-log-out) or 'drive' (leave-one-drive-out)."""
    logs = [str(x) for x in logs]
    grp = logs if unit == "log" else [drive_of(x) for x in logs]
    out = []
    for g in sorted(set(grp)):
        ev = np.asarray([i for i, x in enumerate(grp) if x == g], np.int64)
        fi = np.asarray([i for i, x in enumerate(grp) if x != g], np.int64)
        out.append((g, ev, fi))
    return out


def check_folds(folds, logs, n_tokens: int) -> dict:
    """C3: every token is evaluated exactly once and no log is in both the fit and the eval side of any fold."""
    logs = [str(x) for x in logs]
    seen = np.zeros(n_tokens, int)
    overlap = 0
    for g, ev, fi in folds:
        seen[ev] += 1
        overlap += len({logs[i] for i in ev} & {logs[i] for i in fi})
    ok = bool((seen == 1).all()) and overlap == 0
    return {"n_folds": len(folds), "every_token_once": bool((seen == 1).all()), "fit_eval_log_overlap": int(overlap), "pass": ok}


def _pool(seed_data, idx):
    """Stack the rows `idx` of both seeds' (X, A, P) for fitting."""
    X = np.concatenate([d["X"][idx] for d in seed_data.values()])
    A = np.concatenate([d["A"][idx] for d in seed_data.values()])
    P = np.concatenate([d["P"][idx] for d in seed_data.values()])
    return X, A, P


def shuffle_labels(P, A, rng, mode: str):
    """C4's label shuffles.  'within' (the CONTROL): each row's survivor labels are permuted among that row's survivors, so a label says nothing about its candidate
    while the row's own label multiset (and its oracle headroom) is unchanged.  'rows' (C4b, beside only): whole label rows move across tokens; a candidate SLOT keeps its average
    label there (the vocabulary order is fixed), so a fit can still learn a slot / length prior: that is a finding about the prior, never a broken fit."""
    if mode == "rows":
        return P[rng.permutation(P.shape[0])]
    if mode != "within":
        raise ScrRefused(f"unknown shuffle mode {mode!r}")
    out = np.array(P, np.float64, copy=True)
    for i in range(P.shape[0]):
        idx = np.flatnonzero(A[i])
        out[i, idx] = P[i, rng.permutation(idx)]
    return out


def cv_picks(seed_data: dict, logs, *, model: str = "linear", unit: str = "log", shuffle_seed=None, shuffle_mode: str = "", mlp_seed: int = 0, extra_w0=None, maxiter: int = MAXITER):
    """Cross-validated picks.  seed_data[sd] = {X [U,N,K], A [U,N], P [U,N] per-candidate PDMS in 0..1, sel [U]}.  For each fold: fit on BOTH seeds' rows of
    the fit logs, pick on the held-out logs of each seed.  `shuffle_seed` destroys the fit rows' labels (``shuffle_labels``, mode `shuffle_mode`):
    the shuffled-label control.  Returns ({sd: idx [U]}, {fold stats})."""
    folds = make_folds(logs, unit)
    picks = {sd: np.full(d["X"].shape[0], -1, np.int64) for sd, d in seed_data.items()}
    stats = {"train_gain_x100": [], "nit": [], "w": []}
    rng = np.random.default_rng(None if shuffle_seed is None else 9_000_000 + int(shuffle_seed))
    for g, ev, fi in folds:
        X, A, P = _pool(seed_data, fi)
        if shuffle_seed is not None:
            P = shuffle_labels(P, A, rng, shuffle_mode)
        sd_ = standardise_stats(X, A)
        Z = to_z(X, A, sd_)
        R = regret(P, A)
        if model == "linear":
            w, info = fit_linear(Z, R, A, w0=extra_w0, maxiter=maxiter)
            score = lambda Zx, w=w: Zx @ w       # noqa: E731
            stats["w"].append(w.tolist())
        else:
            th, info = fit_mlp(Z, R, A, mlp_seed, maxiter=maxiter)
            score = lambda Zx, th=th: mlp_scores(th, Zx)    # noqa: E731
        stats["nit"].append(info["nit"])
        for sd, d in seed_data.items():
            Ze = to_z(d["X"][ev], d["A"][ev], sd_)
            s = np.where(d["A"][ev], score(Ze), -np.inf)
            picks[sd][ev] = np.argmax(s, axis=1)
    for sd, p in picks.items():
        if (p < 0).any():
            raise ScrRefused(f"fold coverage hole at {sd}")
    return picks, stats


def gains(P, sel_blended, picks):
    """per-token (PDMS(pick) - PDMS(blended pick)) x 100."""
    n = P.shape[0]
    ar = np.arange(n)
    return 100.0 * (P[ar, picks] - P[ar, sel_blended])


def oracle_picks(P, A):
    return np.argmax(np.where(A, P, -np.inf), axis=1).astype(np.int64)


def outcome(g: dict, ceiling_H: float, drive_g: dict, boots: dict):
    """PREREG sec. 5.  g = {sd: mean gain}, drive_g = {sd: mean gain, leave-drive-out}, boots = {sd: {lo, hi}} (log-cluster).  Returns (label, reasons)."""
    if ceiling_H < BAR_H_MIN:
        return "NULL_NO_HEADROOM", [f"oracle headroom H {ceiling_H:.3f} < {BAR_H_MIN}: no selector can plausibly reach +{BAR_G}"]
    mean_g = float(np.mean([g["s0"], g["s1"]]))
    clauses = {
        "a_mean_gain>=+1.0": mean_g >= BAR_G,
        "b_ci_lo>0_both_seeds": boots["s0"]["lo"] > 0 and boots["s1"]["lo"] > 0,
        "c_each_seed>=+0.5": min(g["s0"], g["s1"]) >= BAR_G_SEED,
        "d_leave_drive_out>=+0.5_both_seeds": min(drive_g["s0"], drive_g["s1"]) >= BAR_G_SEED,
    }
    if all(clauses.values()):
        return "PASS", [k for k, v in clauses.items() if v]
    if boots["s0"]["hi"] < 0 and boots["s1"]["hi"] < 0:
        return "ADVERSE", ["log-cluster CI entirely below 0 at both seeds"]
    return "NULL", [f"failed: {k}" for k, v in clauses.items() if not v]


# ======================================================================================================================================================
# I/O helpers (shared with the fanhead kit's loaders; re-implemented to stay dependency-free)
# ======================================================================================================================================================
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_npz(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    if "token" in d:
        d["token"] = np.asarray([str(t) for t in d["token"]])
    return d


def load_sample_inputs(path: str) -> dict:
    import gzip
    op = gzip.open if path.endswith(".gz") else open
    return {t: r["log_name"] for t, r in json.load(op(path, "rt", encoding="utf-8"))["tokens"].items()}


def load_scores(scores_dir: str, tokens):
    """{sub: [n, 149]} from <token>.npz files (written by fan_headroom.py score)."""
    subs = ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")
    cols = {s: [] for s in subs}
    for t in tokens:
        p = os.path.join(scores_dir, f"{t}.npz")
        if not os.path.exists(p):
            raise ScrRefused(f"missing per-candidate score file {p}")
        z = np.load(p, allow_pickle=False)
        for s in subs:
            cols[s].append(np.asarray(z[s], np.float64))
    return {s: np.stack(v) for s, v in cols.items()}


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_navsim_ci(path: str):
    if not path or not os.path.exists(path):
        raise ScrRefused(f"navsim_ci.py not found at {path!r}")
    # navsim_ci imports `taniteval.ci`.  In the repo the package root is two levels up (taniteval/adapters/ -> taniteval/taniteval); in tests/_ref three levels up.  Put the root that HOLDS
    # taniteval/ci.py first (under `python -I` nothing else does, and the venv's editable install may point at a stale tree), then check the loaded bytes are that file's.
    up = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    root = next((r for r in (up, os.path.dirname(up)) if os.path.isfile(os.path.join(r, "taniteval", "ci.py"))), None)
    if root is None:
        raise ScrRefused(f"no taniteval/ci.py beside {path!r}: the registered estimator cannot be loaded")
    sys.path.insert(0, root)
    mod = load_module(path, "navsim_ci_scr")
    got = sys.modules["taniteval.ci"].__file__
    if sha256_file(got) != sha256_file(os.path.join(root, "taniteval", "ci.py")):
        raise ScrRefused(f"taniteval.ci was loaded from {got}, whose bytes differ from the one beside {path}")
    if (mod.ESTIMATOR, mod.CLUSTER_UNIT, mod.N_BOOT, mod.MIN_CLUSTERS) != ("navsim_log_cluster_bootstrap", "log_name", 2000, 8):
        raise ScrRefused(f"navsim_ci at {path} is not the registered estimator")
    return mod


def paired_gain(ci, new100, base100, logs, n_boot=N_BOOT, seed=BOOT_SEED):
    """Paired log-cluster bootstrap of mean(new) - mean(base) (x100 units, same tokens, same resampled logs)."""
    r = ci.paired_log_cluster_bootstrap(np.asarray(new100, np.float64), np.asarray(base100, np.float64), [str(x) for x in logs],
                                        aggregation=ci.AGG_SINGLE_STAGE, n_boot=n_boot, seed=seed)
    if r.get("status") != "OK":
        return {"status": "UNAVAILABLE", "reason": r.get("reason"), "delta": float(np.mean(new100) - np.mean(base100)), "lo": float("nan"), "hi": float("nan"),
                "separated": False}
    return {"status": "OK", "delta": r["delta"], "lo": r["lo"], "hi": r["hi"], "separated": bool(r["separated"]), "n_clusters": r["n_clusters"],
            "sensitivity_drive": r.get("sensitivity_nuplan_drive"), "estimator": r["estimator"], "n_boot": n_boot, "seed": seed}


def load_converter(bridge_py: str):
    """`knots_to_navsim` of taniteval/bench/navsim/bridge.py, loaded by path (what the bridge SUBMITS; needs scipy)."""
    return load_module(bridge_py, "taniteval_navsim_bridge_scr").knots_to_navsim


def write_pick_seam(path: str, seam: dict, fan: dict, pick_idx, converter, label: str = "SCRPICK") -> dict:
    """The bridge's seam schema (token, fingerprint, source, poses (n,8,3), knots (n,8,2), sampling, arm) with the candidate `pick_idx` in place of the model's own
    pick, in the OWN seam's token order.  Arm label `<label>_<arm>` (never `ORACLE_`: this is a deployable rule, not a ceiling)."""
    fidx = {str(t): i for i, t in enumerate(fan["token"])}
    pidx = {str(t): int(k) for t, k in zip(fan["token"], pick_idx)}
    toks, fps, poses, knots = [], [], [], []
    for i, t in enumerate(seam["token"]):
        t = str(t)
        if str(seam["source"][i]) == "cv_standin":
            raise ScrRefused(f"seam token {t} is a cv_standin; the pick seam is built over model rows only")
        if t not in fidx:
            raise ScrRefused(f"seam token {t} has no fan row")
        k = np.asarray(fan["anchor_traj"][fidx[t], pidx[t]], np.float32)
        toks.append(t)
        fps.append(str(seam["fingerprint"][i]))
        knots.append(k)
        poses.append(np.asarray(converter(np.asarray(k, np.float64)), np.float32))
    arm = f"{label}_" + str(seam["arm"])
    np.savez(path, token=np.asarray(toks), fingerprint=np.asarray(fps), source=np.asarray(["precomputed"] * len(toks)), poses=np.stack(poses), knots=np.stack(knots),
             sampling=np.asarray([8, 0.5]), arm=np.asarray(arm))
    return {"path": path, "arm": arm, "n": len(toks), "sha256": sha256_file(path)}


def dump_check(a) -> int:
    """Pod-side smoke gate on a small dump: every key present, 149 candidates, finite, e_blended reproduces the dumped pick on every token."""
    fan = load_npz(a.fan)
    try:
        X = build_features(fan)
        pk = pick_by_key(X[..., 0], fan)
        ok = bool(np.array_equal(pk, np.asarray(fan["sel_idx"], np.int64)))
        rec = {"n": int(len(pk)), "n_equal": int((pk == fan["sel_idx"]).sum()), "keys": sorted(k for k in fan if k not in ("arm",)), "pass": ok}
    except ScrRefused as e:
        rec = {"pass": False, "reason": str(e)}
    print("ZZSCRDUMPCHECK " + json.dumps(rec))
    return 0 if rec["pass"] else 4


# ======================================================================================================================================================
# fit-eval: the sample read
# ======================================================================================================================================================
def prepare_seed(fan_path: str, scores_dir: str, sample: dict) -> dict:
    fan = load_npz(fan_path)
    toks = [str(t) for t in fan["token"]]
    X = build_features(fan)
    A = allowed_set(fan)
    sub = load_scores(scores_dir, toks)
    P = sub["pdms"]
    if P.shape != (len(toks), N_CAND) or not np.isfinite(P).all():
        raise ScrRefused(f"per-candidate PDMS shape/finite check failed: {P.shape}")
    missing = [t for t in toks if t not in sample]
    if missing:
        raise ScrRefused(f"{len(missing)} dumped tokens are not in the registered sample inputs")
    return {"fan": fan, "token": toks, "X": X, "A": A, "P": P, "sub": sub, "sel": np.asarray(fan["sel_idx"], np.int64),
            "logs": [sample[t] for t in toks]}


def control_identity(d: dict, mutate: bool = False) -> dict:
    """C1: weights e_blended (== the blended key) reproduce the dumped pick on every token; the mutation (the EP-head logit alone as the key) must NOT."""
    key = d["X"][..., 0] if not mutate else d["X"][..., FEATURES.index("logit_ep")]
    pk = pick_by_key(key, d["fan"])
    n_eq = int((pk == d["sel"]).sum())
    return {"n": len(pk), "n_equal": n_eq, "pass": n_eq == len(pk)}


def control_oracle(d: dict) -> dict:
    """C2: the oracle key (true PDMS) gives gain == H (H = mean best-of-survivors minus blended pick)."""
    ar = np.arange(len(d["sel"]))
    orc = oracle_picks(d["P"], d["A"])
    H = float(100.0 * (d["P"][ar, orc] - d["P"][ar, d["sel"]]).mean())
    own_ok = bool(d["A"][ar, d["sel"]].all())
    return {"H": H, "blended_pick_inside_survivors": own_ok, "pass": own_ok and H >= -1e-9}


def control_counts(d: dict, sample: dict, expected_n: int) -> dict:
    ok = len(d["token"]) == expected_n and set(d["token"]) == set(sample) and d["X"].shape[1] == N_CAND and bool(np.isfinite(d["P"]).all())
    return {"n_tokens": len(d["token"]), "expected": expected_n, "token_set_equals_sample": set(d["token"]) == set(sample), "pass": bool(ok)}


def control_train_disjoint(sample_logs, heldout_path: str, expect_sha: str) -> dict:
    """C7: the sample's logs are all in R10-SCR's training-exclusion list (nt_heldout.json, sha-pinned by the launch gate argv)."""
    sha = sha256_file(heldout_path)
    if expect_sha and sha != expect_sha:
        return {"pass": False, "reason": f"nt_heldout sha256 {sha} != pinned {expect_sha}"}
    held = set(json.load(open(heldout_path, encoding="utf-8"))["heldout_logs"])
    inside = sorted(set(sample_logs) & held)
    return {"pass": len(inside) == len(set(sample_logs)), "n_sample_logs": len(set(sample_logs)), "n_in_heldout": len(inside), "sha256": sha}


def fit_eval(a) -> int:
    sample = load_sample_inputs(a.sample_inputs)
    ci = load_navsim_ci(a.navsim_ci)
    seed_data = {"s0": prepare_seed(a.fan_s0, a.scores_s0, sample), "s1": prepare_seed(a.fan_s1, a.scores_s1, sample)}
    if seed_data["s0"]["token"] != seed_data["s1"]["token"]:
        raise ScrRefused("the two seeds dump different token orders (the pooled fit needs aligned rows)")
    logs = seed_data["s0"]["logs"]
    res = {"schema": SCHEMA, "prereg": PREREG, "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop, navtrain held-out sample (30 logs); NOT navtest",
           "estimator": "paired navsim_log_cluster_bootstrap over the sample logs (B %d, seed %d): answers 'another draw of LOGS', blind to training-seed and inference-seed variance"
                        % (a.n_boot, BOOT_SEED), "features": list(FEATURES), "controls": {}, "seeds": {}, "beside": {}}
    C = res["controls"]
    for sd, d in seed_data.items():
        C[f"C1_identity_{sd}"] = control_identity(d)
        m = control_identity(d, mutate=True)
        C[f"C1_MUT_{sd}"] = {"mutated_n_equal": m["n_equal"], "n": m["n"], "must_fail": True, "pass": not m["pass"]}
        C[f"C2_oracle_{sd}"] = control_oracle(d)
        C[f"C6_counts_{sd}"] = control_counts(d, sample, a.expected_n)
    C["C3_folds_log"] = check_folds(make_folds(logs, "log"), logs, len(logs))
    C["C3_folds_drive"] = check_folds(make_folds(logs, "drive"), logs, len(logs))
    C["C7_train_disjoint"] = control_train_disjoint(logs, a.nt_heldout, a.nt_heldout_sha256) if a.nt_heldout else {"pass": False, "reason": "no --nt-heldout supplied (a control not supplied is a failure)"}
    H = {sd: C[f"C2_oracle_{sd}"]["H"] for sd in seed_data}
    # ---- primary: M1, leave-one-log-out ----
    picks, st = cv_picks(seed_data, logs, model="linear", unit="log")
    picks_drive, _ = cv_picks(seed_data, logs, model="linear", unit="drive")
    g, gd, boots = {}, {}, {}
    for sd, d in seed_data.items():
        ar = np.arange(len(d["sel"]))
        base100 = 100.0 * d["P"][ar, d["sel"]]
        new100 = 100.0 * d["P"][ar, picks[sd]]
        boots[sd] = paired_gain(ci, new100, base100, d["logs"], a.n_boot)
        g[sd] = float(new100.mean() - base100.mean())
        gd[sd] = float((100.0 * d["P"][ar, picks_drive[sd]]).mean() - base100.mean())
        res["seeds"][sd] = {"G_log_out": g[sd], "interval": boots[sd], "G_drive_out_point": gd[sd], "H_ceiling": H[sd], "own_pdms_x100": float(base100.mean()),
                            "n_picks_changed": int((picks[sd] != d["sel"]).sum()), "n_tokens": int(len(ar)), "captured_share_of_H": g[sd] / H[sd] if H[sd] > 0 else None}
        sub_gain = {}
        for s in ("nc", "dac", "ttc", "ep", "c"):
            Ssub = d["sub"][s]
            sub_gain[s] = float(100.0 * (Ssub[ar, picks[sd]] - Ssub[ar, d["sel"]]).mean())
        res["beside"][f"{sd}_sub_score_gain_x100"] = sub_gain
    # ---- C4 shuffled-label arm ----
    sh = []
    for k in range(a.shuffles):
        pk, _ = cv_picks(seed_data, logs, model="linear", unit="log", shuffle_seed=k, shuffle_mode="within")
        sh.append({sd: float(gains(seed_data[sd]["P"], seed_data[sd]["sel"], pk[sd]).mean()) for sd in seed_data})
    if sh:
        allg = [v for r in sh for v in r.values()]
        C["C4_shuffled_label"] = {"n_shuffles": len(sh), "mean_gain": float(np.mean(allg)), "max_gain": float(np.max(allg)),
                                  "pass": bool(np.mean(allg) <= SHUFFLE_MEAN_MAX and np.max(allg) < SHUFFLE_ANY_MAX), "per_shuffle": sh}
    else:
        C["C4_shuffled_label"] = {"pass": False, "reason": "no shuffles run (a control not supplied is a failure)"}
    # ---- C4b (beside, decides nothing): the cross-token row shuffle keeps each candidate slot's average label; its gain = what a slot / length prior alone buys ----
    sb = []
    for k in range(a.shuffles):
        pk, _ = cv_picks(seed_data, logs, model="linear", unit="log", shuffle_seed=k, shuffle_mode="rows")
        sb.append({sd: float(gains(seed_data[sd]["P"], seed_data[sd]["sel"], pk[sd]).mean()) for sd in seed_data})
    res["beside"]["C4b_slot_prior_gain_x100"] = {"per_shuffle": sb, "mean": float(np.mean([v for r in sb for v in r.values()])) if sb else None}
    # ---- C5 leak arm: add the true PDMS as an 8th feature; the whitelist must REFUSE it, and forced through it must find the signal ----
    refused = False
    try:
        assert_feature_whitelist(FEATURES + ("true_pdms",))
    except ScrRefused:
        refused = True
    leak = {}
    for sd, d in seed_data.items():
        leak[sd] = {"X": np.concatenate([d["X"], (100.0 * d["P"])[..., None]], axis=-1), "A": d["A"], "P": d["P"], "sel": d["sel"]}
    w0 = np.zeros(len(FEATURES) + 1)
    w0[0] = W_START_SCALE
    lp, _ = cv_picks(leak, logs, model="linear", unit="log", extra_w0=w0)
    lg_ = {sd: float(gains(seed_data[sd]["P"], seed_data[sd]["sel"], lp[sd]).mean()) for sd in seed_data}
    rec = float(np.mean([lg_[sd] / H[sd] for sd in seed_data if H[sd] > 0])) if all(H[sd] > 0 for sd in seed_data) else 0.0
    C["C5_leak_arm"] = {"whitelist_refuses_future_feature": refused, "leak_gain": lg_, "recovery_of_H": rec, "pass": bool(refused and rec >= LEAK_RECOVERY_MIN)}
    # ---- secondary M2 (beside only) ----
    m2 = {}
    if a.mlp:
        for ms in MLP_SEEDS:
            pk, _ = cv_picks(seed_data, logs, model="mlp", unit="log", mlp_seed=ms)
            m2[f"mlp_seed{ms}"] = {sd: float(gains(seed_data[sd]["P"], seed_data[sd]["sel"], pk[sd]).mean()) for sd in seed_data}
    res["beside"]["M2_mlp_gain_x100"] = m2
    res["beside"]["w_per_fold_median"] = np.median(np.asarray(st["w"]), axis=0).tolist() if st["w"] else None
    res["beside"]["fit_nit_max"] = int(max(st["nit"])) if st["nit"] else None
    # ---- outcome ----
    res["controls_all_pass"] = bool(all(v.get("pass") for v in C.values()))
    H_mean = float(np.mean(list(H.values())))
    lab, why = outcome(g, H_mean, gd, boots)
    res["H_two_seed_mean"] = H_mean
    res["G_two_seed_mean"] = float(np.mean(list(g.values())))
    res["outcome"] = lab if res["controls_all_pass"] else "NO_OUTCOME_DRAWN_CONTROL_FAILED"
    res["outcome_if_controls_had_passed_UNADMISSIBLE"] = None if res["controls_all_pass"] else lab
    res["outcome_reasons"] = why
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "SCR_FIT_VERDICT.json")
    _dump(res, out)
    print("ZZSCRFIT " + json.dumps({"outcome": res["outcome"], "G": res["G_two_seed_mean"], "H": H_mean, "controls_all_pass": res["controls_all_pass"]}))
    # the picks as seams, so the four metric families can be read beside (paired_families_navsim.py), per seed
    if a.seam_s0 and a.seam_s1 and a.bridge_py:
        conv = load_converter(a.bridge_py)
        for sd, sp in (("s0", a.seam_s0), ("s1", a.seam_s1)):
            write_pick_seam(os.path.join(a.out_dir, f"seam_SCRPICK_{SEEDS[sd]}.npz"), load_npz(sp), seed_data[sd]["fan"], picks[sd], conv)
    return 0 if res["outcome"] != "NO_OUTCOME_DRAWN_CONTROL_FAILED" else 3


def _dump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=1, default=conv)


# ======================================================================================================================================================
# freeze / pick / confirm-read: the navtest confirm (ONE read, needs the PI's go -> $GO_FILE; no script of this kit writes it)
# ======================================================================================================================================================
def require_go(path: str, what: str):
    if not path or not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise ScrRefused(f"ZZREFUSE_no_go {what}: the go file {path!r} is missing or empty (the MM writes it with the PI's go; this kit never does)")


def freeze(a) -> int:
    """Fit M1 on ALL 30 logs of both seeds (one fit, no CV) and write the frozen weights file.  CPU, navtrain sample only; reads no navtest token."""
    sample = load_sample_inputs(a.sample_inputs)
    seed_data = {"s0": prepare_seed(a.fan_s0, a.scores_s0, sample), "s1": prepare_seed(a.fan_s1, a.scores_s1, sample)}
    X, A, P = _pool(seed_data, np.arange(len(seed_data["s0"]["token"])))
    sd_ = standardise_stats(X, A)
    w, info = fit_linear(to_z(X, A, sd_), regret(P, A), A)
    doc = {"schema": SCHEMA + "/frozen_weights", "features": list(FEATURES), "w": w.tolist(), "std": sd_.tolist(), "lambda": LAMBDA, "w_start_scale": W_START_SCALE,
           "fit": info, "n_fit_rows": int(X.shape[0]), "fan_s0_sha256": sha256_file(a.fan_s0), "fan_s1_sha256": sha256_file(a.fan_s1),
           "scr_core_sha256": sha256_file(os.path.abspath(__file__)), "navtest_tokens_read": 0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    _dump(doc, a.out)
    print(f"ZZSCRFROZEN sha256={sha256_file(a.out)} w={np.round(w, 4).tolist()}")
    return 0


def apply_frozen(doc: dict, fan: dict):
    """The frozen rule on one navtest fan: argmax over the e9 survivors of the fixed linear score."""
    if tuple(doc["features"]) != FEATURES:
        raise ScrRefused("frozen weights carry a different feature list")
    X = build_features(fan)
    A = allowed_set(fan)
    Z = to_z(X, A, np.asarray(doc["std"], np.float64))
    s = np.where(A, Z @ np.asarray(doc["w"], np.float64), -np.inf)
    return np.argmax(s, axis=1).astype(np.int64)


def pick_main(a) -> int:
    require_go(a.go_file, "pick (navtest)")
    if sha256_file(a.weights) != a.weights_sha256:
        raise ScrRefused(f"ZZREFUSE_weights_sha {a.weights}: sha256 {sha256_file(a.weights)} != the pinned {a.weights_sha256}")
    doc = json.load(open(a.weights, encoding="utf-8"))
    fan = load_npz(a.fan)
    idx = apply_frozen(doc, fan)
    e = pick_by_key(np.asarray(fan["sel_score_v3"], np.float64), fan)
    if not np.array_equal(e, np.asarray(fan["sel_idx"], np.int64)):
        raise ScrRefused(f"ZZREFUSE_identity: e_blended does not reproduce the dumped pick on {int((e != fan['sel_idx']).sum())} navtest tokens")
    conv = load_converter(a.bridge_py)
    write_pick_seam(a.out_seam, load_npz(a.seam), fan, idx, conv)
    print(f"ZZSCRPICK n={len(idx)} changed={int((idx != fan['sel_idx']).sum())} out={a.out_seam}")
    return 0


def read_scores_csv(path: str) -> dict:
    import csv
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            t = r.get("token", "")
            if t in ("average", "") or t.startswith("extended_pdm_score"):
                continue
            out[t] = float(r["score"]) if str(r.get("valid", "True")).lower() == "true" else float("nan")
    return out


def confirm_read(a) -> int:
    """The navtest read: per seed, D = PDMS(frozen reweighting) - PDMS(attr = blended), x100, paired on 12,146 tokens, log AND drive level."""
    require_go(a.go_file, "confirm-read (navtest)")
    ci = load_navsim_ci(a.navsim_ci)
    inp = load_sample_inputs(a.inputs)                               # same schema: tokens -> {log_name}
    res = {"schema": SCHEMA + "/confirm", "prereg": PREREG, "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop, navtest 12,146 tokens, B_POD", "seeds": {},
           "controls": {}}
    D, sep = {}, {}
    for sd in ("s0", "s1"):
        new = read_scores_csv(getattr(a, f"new_{sd}"))
        base = read_scores_csv(getattr(a, f"attr_{sd}"))
        own = read_scores_csv(getattr(a, f"own_{sd}"))
        toks = sorted(base)
        if sorted(new) != toks or sorted(own) != toks or len(toks) != a.expect_n:
            raise ScrRefused(f"{sd}: token sets differ or n != {a.expect_n}")
        logs = [inp[t] for t in toks]
        n100 = 100.0 * np.asarray([new[t] for t in toks])
        b100 = 100.0 * np.asarray([base[t] for t in toks])
        o100 = 100.0 * np.asarray([own[t] for t in toks])
        res["controls"][f"own_equals_banked_attr_{sd}"] = {"max_abs_x100": float(np.abs(o100 - b100).max()), "pass": bool(np.abs(o100 - b100).max() <= 100 * ID_TOL)}
        res["controls"][f"K6_self_pair_{sd}"] = _self_pair(ci, b100, logs)
        blk = paired_gain(ci, n100, b100, logs, a.n_boot)
        D[sd] = blk["delta"]
        sd_blk = blk.get("sensitivity_drive") or {}
        sep[sd] = {"log": bool(blk.get("lo", float("nan")) > 0), "drive": bool(sd_blk.get("status") == "OK" and sd_blk.get("lo", -1) > 0),
                   "log_below": bool(blk.get("hi", float("nan")) < 0)}
        res["seeds"][sd] = {"D_x100": blk["delta"], "interval": blk, "new_pdms_x100": float(n100.mean()), "attr_pdms_x100": float(b100.mean())}
    mean_d = float(np.mean(list(D.values())))
    passed = mean_d >= NT_BAR_D and all(s["log"] and s["drive"] for s in sep.values())
    adverse = all(s["log_below"] for s in sep.values())
    res["mean_D"] = mean_d
    res["controls_all_pass"] = bool(all(c["pass"] for c in res["controls"].values()))
    lab = "PASS" if passed else ("ADVERSE" if adverse else "NULL")
    res["outcome"] = lab if res["controls_all_pass"] else "NO_OUTCOME_DRAWN_CONTROL_FAILED"
    os.makedirs(a.out_dir, exist_ok=True)
    _dump(res, os.path.join(a.out_dir, "SCR_CONFIRM_VERDICT.json"))
    print("ZZSCRCONFIRM " + json.dumps({"outcome": res["outcome"], "mean_D": mean_d}))
    return 0


def _self_pair(ci, b100, logs):
    r = paired_gain(ci, b100, b100, logs, 200)
    return {"delta": r["delta"], "lo": r["lo"], "hi": r["hi"], "pass": r["delta"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit-eval")
    for k in ("sample-inputs", "fan-s0", "fan-s1", "scores-s0", "scores-s1", "navsim-ci", "out-dir"):
        f.add_argument(f"--{k}", required=True)
    for k in ("seam-s0", "seam-s1", "bridge-py", "nt-heldout", "nt-heldout-sha256"):
        f.add_argument(f"--{k}", default="")
    f.add_argument("--n-boot", type=int, default=N_BOOT)
    f.add_argument("--shuffles", type=int, default=10)
    f.add_argument("--expected-n", type=int, default=2089)
    f.add_argument("--mlp", action="store_true", help="also fit M2 (beside only)")
    d = sub.add_parser("dump-check")
    d.add_argument("--fan", required=True)
    z = sub.add_parser("freeze")
    for k in ("sample-inputs", "fan-s0", "fan-s1", "scores-s0", "scores-s1", "out"):
        z.add_argument(f"--{k}", required=True)
    p = sub.add_parser("pick")
    for k in ("fan", "seam", "weights", "weights-sha256", "go-file", "bridge-py", "out-seam"):
        p.add_argument(f"--{k}", required=True)
    c = sub.add_parser("confirm-read")
    for k in ("inputs", "new-s0", "new-s1", "attr-s0", "attr-s1", "own-s0", "own-s1", "navsim-ci", "out-dir", "go-file"):
        c.add_argument(f"--{k}", required=True)
    c.add_argument("--n-boot", type=int, default=N_BOOT)
    c.add_argument("--expect-n", type=int, default=12146)
    a = ap.parse_args(argv)
    try:
        return {"fit-eval": fit_eval, "freeze": freeze, "pick": pick_main, "confirm-read": confirm_read, "dump-check": dump_check}[a.cmd](a)
    except ScrRefused as e:
        print(str(e))
        return 9


if __name__ == "__main__":
    sys.exit(main())
