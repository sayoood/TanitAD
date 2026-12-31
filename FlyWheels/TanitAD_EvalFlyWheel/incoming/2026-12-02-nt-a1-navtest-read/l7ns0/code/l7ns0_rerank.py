#!/usr/bin/env python3
"""l7ns0_rerank -- L7-NS-0 Stage A (PREREG_L7NS0_RERANK.md, sealed in commit ddcd7a63): can a re-ranker over A1's OWN fan outputs (no scene
input, no A1 training) recover part of E-NS-HEAD's fan headroom?  CPU only.  One command, one verdict JSON.

  python l7ns0_rerank.py --fan-s0 F0 --fan-s1 F1 --scores-s0 D0 --scores-s1 D1 --tokens-json T.json --navsim-ci navsim_ci.py \
      --banked-verdict FANHEAD_VERDICT.json --out OUT [--smoke]

Reuses (does not re-implement) the E-NS-HEAD reader ``fan_headroom`` (load_fan, load_scores, bootstrap_H, load_navsim_ci, own_and_oracle).
Everything numeric below that the prereg fixes (features, model, folds, pick, statistic, outcome rules) is fixed here; nothing is tuned.
All controls are computed BEFORE the outcome; on any control failure the outcome is NO_OUTCOME_DRAWN_CONTROL_FAILED and everything is still written.
"""
from __future__ import annotations

import os as _os

# fan_headroom does os.environ.setdefault(<BLAS/OMP threads>, "1") at import; the HistGradientBoosting fit wants the cores, so set first.
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_k, str(max(1, (_os.cpu_count() or 4) - 1)))

import argparse
import inspect
import json
import sys
import time

import numpy as np

HERE = _os.path.dirname(_os.path.abspath(__file__))
FANHEAD_CODE = _os.environ.get("FANHEAD_CODE", "")
for _p in (HERE, FANHEAD_CODE, _os.path.join(HERE, "..", "..", "fanhead_build", "code")):
    if _p and _os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import fan_headroom as FH  # noqa: E402  (the E-NS-HEAD reader)

PREREG = "PREREG_L7NS0_RERANK.md"
PREREG_COMMIT = "ddcd7a63"
AMENDMENT = "PREREG_L7NS0_RERANK.AMENDMENT-1.md"   # MM 2026-12-03: C1's predictor = one_hot(sel_idx); landed before the full read
N_CAND = FH.N_CAND                    # 149
N_FOLDS = 5
N_LOGS = 30
TRAIN_SEEDS = (0, 1)
INF_SEEDS = ("s0", "s1")
DT = 0.5                              # knot spacing, s
PASS_G_MIN = 1.0                      # PASS: G >= +1.0 (x100 PDMS) in every cell
PASS_FLOOR_MULT = 2.0                 # PASS: G > 2 x max(F_train, F_inf)
LEAK_FRAC = 0.8                       # C4 leak arm: G >= 0.8 x H
C1MUT_FRAC = 0.95                     # C1-MUT: pick != sel_idx on >= 95 % of tokens
C2_TOL = 1e-4
HGB_PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0)

FEATURE_NAMES = [
    "sel_score", "refined_logits", "reach_keep", "sel_rank", "sel_score_minus_max", "cand_idx",                       # 1-6
    "end_x", "end_y", "progress", "max_abs_y", "mean_speed", "final_seg_speed", "max_abs_long_accel", "end_heading",  # 7-14
    "max_abs_heading_change", "mean_abs_lat_offset",                                                                 # 15-16
    "d_end_x_vs_own", "d_end_y_vs_own", "d_progress_vs_own", "mean_l2_vs_own",                                       # 17-20
    "own_progress", "max_progress_reach_keep", "frac_reach_keep",                                                    # 21-23
]
LEAK_NAME = "LEAK_true_pdms"
FAN_KEYS_USED = ("anchor_traj", "sel_score", "refined_logits", "reach_keep", "sel_idx")


# =====================================================================================================================
# features (fan arrays ONLY; the signature takes the fan dict and nothing else)
# =====================================================================================================================
def _carry_heading(seg: np.ndarray) -> np.ndarray:
    """Heading of each of the 8 segments, atan2(dy, dx); a (near-)zero-length segment has no heading and carries the previous valid one (0 before any)."""
    h = np.arctan2(seg[..., 1], seg[..., 0])
    valid = np.hypot(seg[..., 0], seg[..., 1]) > 1e-6
    k = seg.shape[-2]
    idx = np.where(valid, np.arange(k), -1)
    idx = np.maximum.accumulate(idx, axis=-1)
    out = np.take_along_axis(h, np.maximum(idx, 0), axis=-1)
    return np.where(idx >= 0, out, 0.0)


def build_features(fan: dict) -> tuple:
    """(X [n*149, 23] float64, FEATURE_NAMES) from the fan arrays ONLY, rows token-major (row = token_i * 149 + candidate).  Reads exactly
    FAN_KEYS_USED; any other key in ``fan`` (there must be none that carries a score) is ignored.  PREREG sec. 2, 1-23 in order."""
    a = np.asarray(fan["anchor_traj"], np.float64)               # (n,149,8,2)
    ss = np.asarray(fan["sel_score"], np.float64)                # (n,149)
    rl = np.asarray(fan["refined_logits"], np.float64)
    rk = np.asarray(fan["reach_keep"]).astype(bool)
    sel = np.asarray(fan["sel_idx"], np.int64)
    n, c = ss.shape
    ar = np.arange(n)
    # 1-6
    order = np.argsort(-ss, axis=1, kind="stable")               # best first; ties -> lower candidate index
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(c), (n, c)), axis=1)
    f_sel, f_ref, f_rk = ss, rl, rk.astype(np.float64)
    f_rank = rank.astype(np.float64)
    f_dmax = ss - ss.max(1, keepdims=True)
    f_idx = np.broadcast_to(np.arange(c, dtype=np.float64), (n, c))
    # 7-16 geometry (origin = ego at t=0 prepended: knots are at 0.5 s .. 4.0 s)
    pts = np.concatenate([np.zeros((n, c, 1, 2)), a], axis=2)     # (n,149,9,2)
    seg = np.diff(pts, axis=2)                                    # (n,149,8,2)
    seglen = np.hypot(seg[..., 0], seg[..., 1])
    speed = seglen / DT
    end_x, end_y = a[:, :, -1, 0], a[:, :, -1, 1]
    progress = seglen.sum(-1)
    max_abs_y = np.abs(a[..., 1]).max(-1)
    mean_speed = speed.mean(-1)
    final_speed = speed[..., -1]
    max_acc = np.abs(np.diff(speed, axis=-1) / DT).max(-1)
    head = _carry_heading(seg)
    end_head = head[..., -1]
    dh = np.diff(head, axis=-1)
    dh = (dh + np.pi) % (2 * np.pi) - np.pi
    max_dh = np.abs(dh).max(-1)
    mean_lat = np.abs(a[..., 1]).mean(-1)
    # 17-20 relative to A1's own pick
    own_a = a[ar, sel]                                            # (n,8,2)
    d_x = end_x - end_x[ar, sel][:, None]
    d_y = end_y - end_y[ar, sel][:, None]
    d_prog = progress - progress[ar, sel][:, None]
    mean_l2 = np.linalg.norm(a - own_a[:, None], axis=-1).mean(-1)
    # 21-23 fan context
    own_prog = np.broadcast_to(progress[ar, sel][:, None], (n, c))
    pr_keep = np.where(rk, progress, -np.inf).max(1)
    pr_keep = np.where(np.isfinite(pr_keep), pr_keep, progress.max(1))     # no reach_keep candidate at all -> max over the whole fan
    max_prog_keep = np.broadcast_to(pr_keep[:, None], (n, c))
    frac_keep = np.broadcast_to(rk.mean(1)[:, None], (n, c))
    cols = [f_sel, f_ref, f_rk, f_rank, f_dmax, f_idx, end_x, end_y, progress, max_abs_y, mean_speed, final_speed, max_acc, end_head, max_dh,
            mean_lat, d_x, d_y, d_prog, mean_l2, own_prog, max_prog_keep, frac_keep]
    X = np.stack([np.asarray(col, np.float64).reshape(-1) for col in cols], axis=1)
    assert X.shape == (n * c, len(FEATURE_NAMES)), X.shape
    return X, list(FEATURE_NAMES)


# =====================================================================================================================
# folds, pick, statistic
# =====================================================================================================================
def make_folds(tokens, token_log: dict) -> dict:
    """PREREG sec. 3: the logs sorted by name, fold = position mod 5.  Returns {fold: {"test_logs", "train_logs", "test_idx", "train_idx"}}."""
    logs = sorted({token_log[str(t)] for t in tokens})
    pos = {lg: i for i, lg in enumerate(logs)}
    tl = np.asarray([pos[token_log[str(t)]] for t in tokens])
    out = {}
    for k in range(N_FOLDS):
        te = (tl % N_FOLDS) == k
        out[k] = {"test_logs": [lg for lg in logs if pos[lg] % N_FOLDS == k], "train_logs": [lg for lg in logs if pos[lg] % N_FOLDS != k],
                  "test_idx": np.where(te)[0], "train_idx": np.where(~te)[0]}
    return out


def pick_from_pred(pred: np.ndarray, sel_score: np.ndarray) -> np.ndarray:
    """argmax of the prediction over the 149 candidates; ties -> the better sel_score rank (higher sel_score; equal sel_score -> lower index)."""
    pred = np.asarray(pred, np.float64)
    top = pred.max(1, keepdims=True)
    masked = np.where(pred == top, np.asarray(sel_score, np.float64), -np.inf)
    return masked.argmax(1).astype(np.int64)


def gap100(pdms: np.ndarray, pick: np.ndarray, sel: np.ndarray) -> np.ndarray:
    ar = np.arange(len(pick))
    return 100.0 * (pdms[ar, pick] - pdms[ar, np.asarray(sel, np.int64)])


def draw_outcome(G: dict, lo: dict, f_train: dict, f_inf: dict, cells: list) -> dict:
    """PREREG sec. 5.  G, lo: {cell: value}; cell = (train_seed, inf_seed); f_train[inf_seed], f_inf[train_seed].  The floor test uses, per cell, the
    max of THAT cell's F_train (its inference seed) and F_inf (its training seed) (resolution of an ambiguity; BUILD_NOTES.md A3)."""
    g_ok = all(G[c] >= PASS_G_MIN for c in cells)
    lo_ok = all((lo[c] is not None and lo[c] > 0) for c in cells)
    floor = {c: max(f_train[c[1]], f_inf[c[0]]) for c in cells}
    fl_ok = all(G[c] > PASS_FLOOR_MULT * floor[c] for c in cells)
    gmax = max(list(f_train.values()) + list(f_inf.values()))
    fl_global = all(G[c] > PASS_FLOOR_MULT * gmax for c in cells)
    any_nonpos = any(G[c] <= 0 for c in cells)
    any_lo = any((lo[c] is not None and lo[c] > 0) for c in cells)
    if g_ok and lo_ok and fl_ok:
        o = "PASS"
    elif any_nonpos or not any_lo:
        o = "FAIL"
    else:
        o = "WEAK"
    return {"outcome": o, "all_G_ge_1.0": bool(g_ok), "all_lower_gt_0": bool(lo_ok), "all_G_gt_2x_floor_per_cell": bool(fl_ok),
            "all_G_gt_2x_floor_global_max_variant": bool(fl_global), "any_G_le_0": bool(any_nonpos), "any_lower_gt_0": bool(any_lo)}


# =====================================================================================================================
# model
# =====================================================================================================================
def fit_predict(X_train, y_train, X_test, seed: int) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(random_state=int(seed), **HGB_PARAMS)      # sklearn defaults otherwise (incl. early_stopping='auto')
    m.fit(X_train, y_train)
    return m.predict(X_test)


def cv_predictions(X, pdms, folds, seed, *, fold_ids=None, max_train_tokens=0, cols=None, log=None) -> tuple:
    """Fold-wise out-of-fold predictions.  X rows token-major (n*149).  Returns (pred [n,149] with NaN where not held out, held_out_mask [n])."""
    n = pdms.shape[0]
    if cols is not None:
        X = X[:, cols]
    pred = np.full((n, N_CAND), np.nan)
    held = np.zeros(n, bool)
    Xr = X.reshape(n, N_CAND, -1)
    rng = np.random.RandomState(12345)
    for k in (fold_ids if fold_ids is not None else range(N_FOLDS)):
        f = folds[k]
        tr = f["train_idx"]
        if max_train_tokens and len(tr) > max_train_tokens:
            tr = np.sort(rng.choice(tr, max_train_tokens, replace=False))
        te = f["test_idx"]
        t0 = time.time()
        p = fit_predict(Xr[tr].reshape(-1, Xr.shape[-1]), pdms[tr].reshape(-1), Xr[te].reshape(-1, Xr.shape[-1]), seed)
        pred[te] = p.reshape(len(te), N_CAND)
        held[te] = True
        if log:
            log(f"  fit seed={seed} fold={k} train_tok={len(tr)} test_tok={len(te)} {time.time() - t0:.1f}s")
    return pred, held


# =====================================================================================================================
# controls (pure functions; tested on synthetic data)
# =====================================================================================================================
def c1_identity(sel_score, sel_idx, pdms, *, mutate=False, variant="amendment1") -> dict:
    """C1 (AMENDMENT-1, MM 2026-12-03): predictions := one_hot(sel_idx) -> pick == sel_idx on every token and G == 0.0 exactly.
    ``variant="sealed"``: the sealed predictor (predictions := sel_score), kept as a DIAGNOSTIC only -- the dumped sel_score is A1's
    PRE-graft score (refc_v3.py:2151-2165 ranks sel_score_v3), so its argmax is not A1's pick on ~8.5 % of tokens.
    ``mutate`` = C1-MUT (unchanged by the amendment): predictions := -sel_score."""
    sel = np.asarray(sel_idx, np.int64)
    ss = np.asarray(sel_score, np.float64)
    if mutate:
        pred = -ss
    elif variant == "amendment1":
        pred = np.zeros_like(ss)
        pred[np.arange(len(sel)), sel] = 1.0
    elif variant == "sealed":
        pred = ss
    else:
        raise ValueError(f"unknown C1 variant {variant!r}")
    pick = pick_from_pred(pred, sel_score)
    n = len(sel)
    n_eq = int((pick == sel).sum())
    g = float(gap100(pdms, pick, sel).mean())
    if mutate:
        frac_ne = float((pick != sel).mean())
        ok_c1 = (n_eq == n) and g == 0.0
        return {"n_tokens": n, "n_pick_eq_sel_idx": n_eq, "frac_pick_ne_sel_idx": frac_ne, "G": g, "c1_condition_holds": bool(ok_c1),
                "pass": bool(frac_ne >= C1MUT_FRAC and g != 0.0 and not ok_c1), "must_fail_c1": True}
    return {"n_tokens": n, "n_pick_eq_sel_idx": n_eq, "G": g, "pass": bool(n_eq == n and g == 0.0),
            "variant": {"amendment1": "AMENDMENT-1 one_hot(sel_idx)", "sealed": "sealed sel_score (diagnostic)"}[variant]}


def c2_oracle(pdms, sel_idx, sel_score, h_banked) -> dict:
    """C2: predictions := true pdms -> G reproduces E-NS-HEAD's H within 1e-4 (also equals the independently computed mean(oracle - own))."""
    pick = pick_from_pred(pdms, sel_score)
    g = float(gap100(pdms, pick, sel_idx).mean())
    own, orc, _ = FH.own_and_oracle(pdms, sel_idx)
    h_here = float(100.0 * (orc - own).mean())
    ok = abs(g - h_here) <= 1e-9 and (h_banked is None or abs(g - h_banked) <= C2_TOL)
    return {"G_oracle": g, "H_recomputed": h_here, "H_banked": h_banked, "abs_diff_vs_banked": (None if h_banked is None else abs(g - h_banked)),
            "tol": C2_TOL, "pass": bool(ok)}


def c3_folds(folds: dict, tokens, token_log: dict, n_expected_logs=N_LOGS) -> dict:
    tl = np.asarray([token_log[str(t)] for t in tokens])
    cnt = np.zeros(len(tokens), int)
    overlap = 0
    for f in folds.values():
        overlap += len(set(f["train_logs"]) & set(f["test_logs"]))
        overlap += len(set(tl[f["train_idx"]]) & set(tl[f["test_idx"]]))
        cnt[f["test_idx"]] += 1
    nlogs = len({*tl})
    sizes = [len(f["test_logs"]) for f in folds.values()]
    return {"n_folds": len(folds), "n_logs": nlogs, "fold_test_log_counts": sizes, "log_overlap_train_test": int(overlap),
            "every_token_held_out_exactly_once": bool((cnt == 1).all()),
            "pass": bool(len(folds) == N_FOLDS and nlogs == n_expected_logs and overlap == 0 and (cnt == 1).all())}


def c4_features(names, builder=build_features) -> dict:
    params = list(inspect.signature(builder).parameters)
    sig_ok = params == ["fan"]
    return {"names_equal_prereg_list_in_order": bool(list(names) == FEATURE_NAMES), "n_features": len(names), "builder_signature": params,
            "builder_takes_fan_only": bool(sig_ok), "pass": bool(list(names) == FEATURE_NAMES and sig_ok)}


def c5_counts(tokens, sub, expected_n, seed_name) -> dict:
    fin = {s: bool(np.isfinite(v).all()) for s, v in sub.items()}
    shp = {s: list(v.shape) for s, v in sub.items()}
    ok = (len(tokens) == expected_n and all(v.shape == (expected_n, N_CAND) for v in sub.values()) and all(fin.values()) and set(sub) >= set(FH.SUBS))
    return {"seed": seed_name, "n_tokens": len(tokens), "expected_n": expected_n, "n_candidates": N_CAND, "scores_shapes": shp, "scores_finite": fin,
            "pass": bool(ok)}


# =====================================================================================================================
# main read
# =====================================================================================================================
def _ensure_taniteval_importable(navsim_ci_path: str) -> None:
    """navsim_ci.py does ``from taniteval import ci``.  If no ``taniteval`` is importable, add the root that holds the one beside --navsim-ci."""
    import importlib.util
    try:
        if importlib.util.find_spec("taniteval") is not None:
            return
    except Exception:  # noqa: BLE001
        pass
    d = _os.path.dirname(_os.path.abspath(navsim_ci_path))
    for root in (_os.path.dirname(_os.path.dirname(d)), _os.path.dirname(d)):
        if _os.path.isdir(_os.path.join(root, "taniteval")) and root not in sys.path:
            sys.path.append(root)
            return


def run(args) -> dict:
    t_start = time.time()
    out = args.out
    _os.makedirs(out, exist_ok=True)
    log_lines = []

    def log(s):
        line = f"[{time.time() - t_start:7.1f}s] {s}"
        print(line, flush=True)
        log_lines.append(line)

    smoke = bool(args.smoke)
    tj = json.load(open(args.tokens_json, encoding="utf-8"))
    token_log = {str(k): v for k, v in tj["token_log"].items()}
    _ensure_taniteval_importable(args.navsim_ci)
    ci = FH.load_navsim_ci(args.navsim_ci)
    banked = None
    if args.banked_verdict:
        bv = json.load(open(args.banked_verdict, encoding="utf-8"))
        banked = {sd: float(bv["seeds"][sd]["H"]) for sd in INF_SEEDS}
    res = {"prereg": PREREG, "prereg_sealed_in_commit": PREREG_COMMIT, "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop, Stage A pilot on the "
           "navtrain selection sample on which A1 was chosen; not a navtest number", "smoke": smoke,
           "amendment": AMENDMENT, "amendment_sha256": (FH.sha256_file(args.amendment) if args.amendment else None),
           "c1_variant": "AMENDMENT-1 one_hot(sel_idx); the sealed sel_score variant is in diagnostics as C1_as_sealed_<sd>",
           "estimator": "navsim_log_cluster_bootstrap over the sample's logs (B 2000, seed 0, single stage) via fan_headroom.bootstrap_H over taniteval/adapters/"
                        "navsim_ci.py: answers 'would another draw of LOGS say this'; blind to training and inference variance (H-ESTIM-SEED-1)",
           "hgb_params": dict(HGB_PARAMS, random_state="<training seed>"), "feature_names": FEATURE_NAMES}
    # ---- load
    data = {}
    for sd in INF_SEEDS:
        fan = FH.load_fan(getattr(args, f"fan_{sd}"))
        toks = [str(t) for t in fan["token"]]
        missing_log = [t for t in toks if t not in token_log]
        if missing_log:
            raise FH.ReadRefused(f"{len(missing_log)} fan tokens have no log in --tokens-json (e.g. {missing_log[:2]})")
        sub, missing = FH.load_scores(getattr(args, f"scores_{sd}"), toks)
        if sub is None:
            raise FH.ReadRefused(f"{sd}: {len(missing)} fan tokens without a score file (e.g. {missing[:2]})")
        data[sd] = {"fan": fan, "tokens": toks, "sub": sub, "sel": np.asarray(fan["sel_idx"], np.int64),
                    "logs": [token_log[t] for t in toks]}
    log(f"loaded fans+scores; n tokens {[len(d['tokens']) for d in data.values()]}")
    controls, diag = {}, {}
    # ---- controls that need no fit
    for sd in INF_SEEDS:
        d = data[sd]
        controls[f"C5_{sd}"] = c5_counts(d["tokens"], d["sub"], args.expected_n, sd)
        controls[f"C5_{sd}"]["tokens_equal_tokens_json_sample"] = bool(set(d["tokens"]) == set(tj["tokens"]) and len(d["tokens"]) == len(set(d["tokens"])))
        controls[f"C5_{sd}"]["pass"] = bool(controls[f"C5_{sd}"]["pass"] and controls[f"C5_{sd}"]["tokens_equal_tokens_json_sample"])
        X, names = build_features(d["fan"])
        d["X"] = X
        if sd == "s0":
            controls["C4_features"] = c4_features(names)
        pdms, ss = d["sub"]["pdms"], np.asarray(d["fan"]["sel_score"], np.float64)
        d["pdms"], d["ss"] = pdms, ss
        controls[f"C1_{sd}"] = c1_identity(ss, d["sel"], pdms, variant="amendment1")
        controls[f"C1_MUT_{sd}"] = c1_identity(ss, d["sel"], pdms, mutate=True)
        diag[f"C1_as_sealed_{sd}"] = c1_identity(ss, d["sel"], pdms, variant="sealed")   # reported FAIL; AMENDMENT-1 sec. "Why"
        controls[f"C2_{sd}"] = c2_oracle(pdms, d["sel"], ss, None if banked is None else banked[sd])
        if banked is None:
            controls[f"C2_{sd}"]["pass"] = False
            controls[f"C2_{sd}"]["reason"] = "no --banked-verdict given; C2 needs E-NS-HEAD's H"
        # diagnostic regardless of the (sealed) C1 variant
        am = pick_from_pred(ss, ss)
        diag[f"identity_argmax_sel_score_vs_sel_idx_{sd}"] = {
            "n_tokens": int(len(am)), "n_argmax_eq_sel_idx": int((am == d["sel"]).sum()), "frac_eq": float((am == d["sel"]).mean()),
            "mean_gap_x100_argmax_sel_score_minus_own": float(gap100(pdms, am, d["sel"]).mean())}
        d["folds"] = make_folds(d["tokens"], token_log)
    controls["C3_folds_s0"] = c3_folds(data["s0"]["folds"], data["s0"]["tokens"], token_log)
    controls["C3_folds_s1"] = c3_folds(data["s1"]["folds"], data["s1"]["tokens"], token_log)
    log("no-fit controls done: " + ", ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in controls.items()))
    # ---- C4 leak arm (fits)
    fold_ids = [0] if smoke else None
    mtt = args.max_train_tokens if smoke else 0
    d0 = data["s0"]
    held_idx = d0["folds"][0]["test_idx"] if smoke else np.arange(len(d0["tokens"]))
    Xleak = np.concatenate([d0["X"], d0["pdms"].reshape(-1, 1)], axis=1)
    log("C4 leak arm (true pdms appended as feature; training seed 0, s0)")
    pred_l, held_l = cv_predictions(Xleak, d0["pdms"], d0["folds"], 0, fold_ids=fold_ids, max_train_tokens=mtt, log=log)
    pk = pick_from_pred(pred_l[held_l], d0["ss"][held_l])
    g_leak = float(gap100(d0["pdms"][held_l], pk, d0["sel"][held_l]).mean())
    own, orc, _ = FH.own_and_oracle(d0["pdms"][held_l], d0["sel"][held_l])
    h_here = float(100.0 * (orc - own).mean())
    controls["C4_leak_arm"] = {"names": FEATURE_NAMES + [LEAK_NAME], "G_leak": g_leak, "H_on_same_tokens": h_here, "ratio": g_leak / h_here if h_here else None,
                               "bar": LEAK_FRAC, "n_tokens": int(held_l.sum()), "pass": bool(g_leak >= LEAK_FRAC * h_here)}
    log(f"  leak arm G={g_leak:.4f} H={h_here:.4f}")
    res["controls"] = controls
    res["controls_all_pass"] = bool(all(c["pass"] for c in controls.values()))
    res["diagnostics"] = diag
    log(f"CONTROLS BEFORE OUTCOME: all_pass={res['controls_all_pass']}  failing={[k for k, v in controls.items() if not v['pass']]}")
    # ---- cells
    cells = [(ts, sd) for ts in TRAIN_SEEDS for sd in INF_SEEDS]
    G, lo, cellres = {}, {}, {}
    for ts, sd in cells:
        d = data[sd]
        name = f"train{ts}_{sd}"
        log(f"cell {name}: 23-feature re-ranker")
        pred, held = cv_predictions(d["X"], d["pdms"], d["folds"], ts, fold_ids=fold_ids, max_train_tokens=mtt, log=log)
        hi = np.where(held)[0]
        pick = pick_from_pred(pred[hi], d["ss"][hi])
        gp = gap100(d["pdms"][hi], pick, d["sel"][hi])
        bs = FH.bootstrap_H(gp, [d["logs"][i] for i in hi], ci)
        G[(ts, sd)] = float(gp.mean())
        lo[(ts, sd)] = bs.get("lo") if bs["status"] == "OK" else None
        np.savez(_os.path.join(out, f"picks_{name}.npz"), token=np.asarray([d["tokens"][i] for i in hi]), pick_idx=pick, sel_idx=d["sel"][hi])
        sub = d["sub"]
        ar = np.arange(len(hi))
        per_sub = {s: round(float(100.0 * (sub[s][hi][ar, pick] - sub[s][hi][ar, d["sel"][hi]]).mean()), 4) for s in FH.BESIDE_SUBS + ("pdms",)}
        _, orc_h, _ = FH.own_and_oracle(d["pdms"][hi], d["sel"][hi])
        own_h = d["pdms"][hi][ar, d["sel"][hi]]
        H_cell = float(100.0 * (orc_h - own_h).mean())
        # own-score-only baseline: the same regressor on feature 1 (sel_score) alone
        pred_o, held_o = cv_predictions(d["X"], d["pdms"], d["folds"], ts, fold_ids=fold_ids, max_train_tokens=mtt, cols=[0], log=None)
        pko = pick_from_pred(pred_o[hi], d["ss"][hi])
        gpo = gap100(d["pdms"][hi], pko, d["sel"][hi])
        bso = FH.bootstrap_H(gpo, [d["logs"][i] for i in hi], ci)
        cellres[name] = {"training_seed": ts, "inference_seed": sd, "n_tokens": int(len(hi)), "G": G[(ts, sd)], "interval": bs,
                         "H_same_tokens": H_cell, "captured_share_G_over_H": (G[(ts, sd)] / H_cell if H_cell else None),
                         "frac_pick_ne_own": float((pick != d["sel"][hi]).mean()),
                         "per_subscore_gap_pick_minus_own_x100": per_sub,
                         "own_score_only_baseline": {"G": float(gpo.mean()), "interval": bso, "frac_pick_ne_own": float((pko != d["sel"][hi]).mean())}}
        log(f"  G={G[(ts, sd)]:.4f} lo={lo[(ts, sd)]} H={H_cell:.4f} frac_changed={cellres[name]['frac_pick_ne_own']:.3f}")
    res["cells"] = cellres
    f_train = {sd: abs(G[(0, sd)] - G[(1, sd)]) for sd in INF_SEEDS}
    f_inf = {ts: abs(G[(ts, "s0")] - G[(ts, "s1")]) for ts in TRAIN_SEEDS}
    res["F_train_per_inference_seed"] = f_train
    res["F_inf_per_training_seed"] = {str(k): v for k, v in f_inf.items()}
    od = draw_outcome(G, lo, f_train, f_inf, cells)
    res["outcome_rule_detail"] = od
    if smoke:
        res["outcome"] = "SMOKE_NO_OUTCOME"
        res["outcome_if_it_were_a_full_read_UNADMISSIBLE"] = od["outcome"]
    elif res["controls_all_pass"]:
        res["outcome"] = od["outcome"]
    else:
        res["outcome"] = "NO_OUTCOME_DRAWN_CONTROL_FAILED"
        res["outcome_if_controls_had_passed_UNADMISSIBLE"] = od["outcome"]
    res["G"] = {f"train{ts}_{sd}": G[(ts, sd)] for ts, sd in cells}
    res["wall_s"] = round(time.time() - t_start, 1)
    res["inputs"] = {k: getattr(args, k) for k in ("fan_s0", "fan_s1", "scores_s0", "scores_s1", "tokens_json", "navsim_ci", "banked_verdict")}
    res["inputs_sha256"] = {k: FH.sha256_file(getattr(args, k)) for k in ("fan_s0", "fan_s1", "tokens_json", "navsim_ci")}
    res["inputs_sha256"]["fan_headroom.py"] = FH.sha256_file(FH.__file__)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("fan-s0", "fan-s1", "scores-s0", "scores-s1", "tokens-json", "navsim-ci", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--banked-verdict", default="", help="E-NS-HEAD FANHEAD_VERDICT.json (C2 needs its H per seed)")
    ap.add_argument("--smoke", action="store_true", help="fold 0 only, a capped number of training tokens; never an outcome")
    ap.add_argument("--max-train-tokens", type=int, default=500, help="smoke only: training tokens per fit")
    ap.add_argument("--expected-n", type=int, default=2089)
    ap.add_argument("--amendment", default="", help="PREREG_L7NS0_RERANK.AMENDMENT-1.md (its sha256 is recorded in the verdict)")
    args = ap.parse_args(argv)
    try:
        res = run(args)
    except FH.ReadRefused as e:
        _os.makedirs(args.out, exist_ok=True)
        res = {"outcome": "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT", "refused": str(e), "G": {}, "controls_all_pass": False}
        print("ZZL7NS0_REFUSED " + str(e), flush=True)
    with open(_os.path.join(args.out, "L7NS0_VERDICT.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    line = "ZZL7NS0 " + json.dumps({"outcome": res["outcome"], "G": {k: round(v, 4) for k, v in res["G"].items()},
                                    "controls_all_pass": res["controls_all_pass"]})
    with open(_os.path.join(args.out, "read.out"), "w", encoding="utf-8") as fh:
        fh.write(line + "\n")
    print(line, flush=True)
    return 0 if res["outcome"] != "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT" else 2


if __name__ == "__main__":
    sys.exit(main())
