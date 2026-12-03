#!/usr/bin/env python3
"""fan_headroom -- E-NS-HEAD (PREREG_A1_FAN_HEADROOM.md, sha256 713edb4c...): does A1's own 149-candidate fan hold plans that NAVSIM scores
better than A1's own pick?   Two sub-commands, one verdict JSON.

  score   POD ONLY (NAVSIM v1.1 venv + nuplan-devkit + REFe's navsim_pdm_targets):  per token, load NAVSIM's own MetricCache pickle from the
          selection cache dir, build ``parts`` = (trajectory, ego_state, observation, centerline, route_lane_ids, drivable_area_map), push the
          149 candidates through ``taniteval.bench.navsim.bridge.knots_to_navsim`` and REFe's ``score_plans(parts, plans8)`` UNCHANGED.
          Resumable per token (``<out>/<token>.npz``), <= 6 workers, 1 thread each.

        python fan_headroom.py score --fan-npz fan_R8_LEGAL.npz --cache-dir <nsexp>/metric_cache_navtrain_sample \
            --refe-dir <repo>/<...>/2026-09-20-refe-plan/refe --out <scores_dir> [--workers 6] [--limit 5] [--harness-csv H.csv]

  read    CPU, no navsim needed:  the prereg statistics (H per seed, two-seed mean, log-cluster CI B 2000 seed 0, F_H), controls K1, K1-MUT
          (must FAIL), K2 N_SEL, K3, K4, K5, the outcome table, the beside items, and the ORACLE seam npz (E2's seam schema) for the
          families tool.  The outcome is DRAWN only when every control passes.

        python fan_headroom.py read --sample-inputs S.json.gz --fan-s0 F0 --fan-s1 F1 --seam-s0 S0 --seam-s1 S1 --scores-s0 D0 --scores-s1 D1 \
            --harness-s0 H0.csv --harness-s1 H1.csv --navsim-ci <taniteval/adapters/navsim_ci.py> --out-json V.json --oracle-seam-dir DIR

THRESHOLDS ARE THE PREREG'S AND ARE NOT PARAMETERS: HEADROOM H >= 8.0, PARTIAL 3.0 <= H < 8.0, NO-HEADROOM H < 3.0 (x100 PDMS, two-seed mean).
H is a ceiling from an ORACLE selection, never a capability claim.
"""
from __future__ import annotations

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    import os as _os
    _os.environ.setdefault(_k, "1")

import argparse
import csv
import glob
import gzip
import hashlib
import importlib.util
import json
import lzma
import os
import pickle
import sys
import time

import numpy as np

PREREG = "PREREG_A1_FAN_HEADROOM.md"
PREREG_SHA256_PREFIX = "713edb4c"
SUBS = ("nc", "dac", "ep", "ttc", "c", "ddc", "pdms")
BESIDE_SUBS = ("nc", "dac", "ep", "ttc", "c")
N_CAND = 149
H_HEADROOM = 8.0            # PREREG sec. 4 -- fixed, not revisited after the data
H_PARTIAL = 3.0
K1_TOL = 1e-5               # PREREG sec. 5 K1: max abs diff of candidate poses vs the seam's poses
K2_TOL = 1e-3               # K2: per-token |own PDMS - harness PDMS|
K2_FRAC = 0.98              # K2: >= 98 % of tokens within K2_TOL
K2_MEAN_ABS_X100 = 0.5      # K2: mean |diff| <= 0.5 (x100)
N_BOOT = 2000
BOOT_SEED = 0
MAX_WORKERS = 6
SEED_FILES = {"s0": "R8_LEGAL", "s1": "R8_LEGAL_s1"}
METRIC_CACHE_FIELDS = ("trajectory", "ego_state", "observation", "centerline", "route_lane_ids", "drivable_area_map")


class ReadRefused(RuntimeError):
    """An input is missing or malformed; the read is refused rather than guessed."""


# =====================================================================================================================
# loaders (pure)
# =====================================================================================================================
def load_fan(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["token"] = np.asarray([str(t) for t in d["token"]])
    return d


def load_seam(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["token"] = np.asarray([str(t) for t in d["token"]])
    d["source"] = np.asarray([str(s) for s in d["source"]]) if "source" in d else np.asarray(["precomputed"] * len(d["token"]))
    return d


def load_harness_csv(path: str) -> dict:
    """token -> harness PDMS (the ``score`` column, 0..1; NaN when the row is not valid)."""
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                out[r["token"]] = float(r["score"]) if str(r.get("valid", "True")).lower() == "true" else float("nan")
            except (KeyError, ValueError) as e:
                raise ReadRefused(f"{path}: bad harness row {r}: {e}")
    return out


def load_sample_inputs(path: str) -> dict:
    """token -> log_name from the registered sample inputs (``navtrain_sample_inputs.json.gz``)."""
    op = gzip.open if path.endswith(".gz") else open
    doc = json.load(op(path, "rt", encoding="utf-8"))
    return {t: r["log_name"] for t, r in doc["tokens"].items()}


def load_scores(scores_dir: str, tokens) -> tuple:
    """(``{sub: (n,149)}`` in the given token order, missing_tokens).  One ``<token>.npz`` per token (written by ``score``)."""
    cols = {s: [] for s in SUBS}
    missing = []
    for t in tokens:
        p = os.path.join(scores_dir, f"{t}.npz")
        if not os.path.exists(p):
            missing.append(t)
            continue
        z = np.load(p, allow_pickle=False)
        for s in SUBS:
            cols[s].append(np.asarray(z[s], np.float64))
    if missing:
        return None, missing
    return {s: np.stack(v) for s, v in cols.items()}, []


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_navsim_ci(path: str):
    """Import ``taniteval/adapters/navsim_ci.py`` by path and PIN its identity (a silently different estimator is precise about the wrong thing)."""
    if not path or not os.path.exists(path):
        raise ReadRefused(f"navsim_ci.py not found at {path!r} (pass --navsim-ci or set NAVSIM_CI_PATH)")
    spec = importlib.util.spec_from_file_location("navsim_ci_fanhead", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["navsim_ci_fanhead"] = mod
    spec.loader.exec_module(mod)
    pins = (mod.ESTIMATOR, mod.CLUSTER_UNIT, mod.N_BOOT, mod.MIN_CLUSTERS)
    if pins != ("navsim_log_cluster_bootstrap", "log_name", 2000, 8):
        raise ReadRefused(f"navsim_ci at {path} is not the registered estimator: {pins}")
    return mod


def default_converter(bridge_py: str = ""):
    """The conversion the bridge SUBMITS (PREREG sec. 2): ``taniteval.bench.navsim.bridge.knots_to_navsim`` (needs scipy).  With ``bridge_py`` (or
    env FANHEAD_BRIDGE_PY) the SAME file is loaded by path, which avoids importing the ``taniteval`` package (its __init__ pulls ``stack_guard``)
    in a NAVSIM venv that has no tanitad tree on its path."""
    bridge_py = bridge_py or os.environ.get("FANHEAD_BRIDGE_PY", "")
    if bridge_py:
        spec = importlib.util.spec_from_file_location("taniteval_navsim_bridge_fh", bridge_py)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["taniteval_navsim_bridge_fh"] = mod
        spec.loader.exec_module(mod)
        return mod.knots_to_navsim
    from taniteval.bench.navsim.bridge import knots_to_navsim
    return knots_to_navsim


# =====================================================================================================================
# statistics (pure)
# =====================================================================================================================
def own_and_oracle(pdms: np.ndarray, sel: np.ndarray) -> tuple:
    """(own [n], oracle [n], oracle_idx [n]) from per-candidate PDMS [n,149] and the model's own pick."""
    n = pdms.shape[0]
    own = pdms[np.arange(n), np.asarray(sel, np.int64)]
    return own, pdms.max(1), pdms.argmax(1)


def bootstrap_H(gap100: np.ndarray, logs, ci, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """H and its log-cluster interval for ONE seed.  ``gap100`` = (oracle - own) x 100 per token."""
    r = ci.log_cluster_bootstrap(np.asarray(gap100, np.float64), [str(x) for x in logs], aggregation=ci.AGG_SINGLE_STAGE, n_boot=n_boot,
                                 seed=seed, official_value=float(np.mean(gap100)))
    if r.get("status") != "OK":
        return {"status": "UNAVAILABLE", "reason": r.get("reason"), "n_clusters": r.get("n_clusters")}
    return {"status": "OK", "H": r["point"], "lo": r["lo"], "hi": r["hi"], "n_clusters": r["n_clusters"], "n_boot": n_boot, "seed": seed,
            "estimator": r["estimator"]}


def outcome(H: float) -> str:
    """PREREG sec. 4 table, on the two-seed mean H (x100 PDMS)."""
    if not np.isfinite(H):
        return "UNDEFINED"
    if H >= H_HEADROOM:
        return "HEADROOM"
    if H >= H_PARTIAL:
        return "PARTIAL"
    return "NO-HEADROOM"


def average_rank(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties averaged (scipy-free: the pod's system numpy only)."""
    x = np.asarray(x, np.float64)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = csum - (cnt - 1) / 2.0
    return avg[inv]


def spearman_within_token(score: np.ndarray, pdms: np.ndarray) -> dict:
    """Within-token Spearman between a per-candidate model score [n,149] and true PDMS [n,149]; tokens where either side is constant are skipped."""
    rs = []
    for s, p in zip(score, pdms):
        if np.ptp(s) == 0 or np.ptp(p) == 0:
            continue
        a, b = average_rank(s), average_rank(p)
        a, b = a - a.mean(), b - b.mean()
        rs.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())))
    return {"n_tokens_defined": len(rs), "n_tokens": int(len(score)), "mean": (float(np.mean(rs)) if rs else None),
            "median": (float(np.median(rs)) if rs else None)}


def beside(sub: dict, sel: np.ndarray, sel_score=None) -> dict:
    """PREREG sec. 6 beside-items for one seed (never deciding)."""
    pd = sub["pdms"]
    own, orc, oidx = own_and_oracle(pd, sel)
    n = len(sel)
    ar = np.arange(n)
    gap = {s: round(float(100.0 * (sub[s][ar, oidx] - sub[s][ar, np.asarray(sel, np.int64)]).mean()), 4) for s in BESIDE_SUBS}
    gap["pdms"] = round(float(100.0 * (orc - own).mean()), 4)
    out = {"per_subscore_gap_oracle_minus_own_x100": gap,
           "frac_own_is_oracle_value": round(float(np.mean(own >= orc - 1e-12)), 6),
           "frac_own_is_oracle_index": round(float(np.mean(oidx == np.asarray(sel))), 6),
           "mean_pdms_x100": {"own": round(float(100 * own.mean()), 4), "oracle": round(float(100 * orc.mean()), 4),
                              "uniform_random_candidate": round(float(100 * pd.mean()), 4)}}
    if sel_score is not None:
        out["sel_score_vs_pdms_spearman_within_token"] = spearman_within_token(np.asarray(sel_score, np.float64), pd)
    else:
        out["sel_score_vs_pdms_spearman_within_token"] = {"status": "UNAVAILABLE", "reason": "the fan dump carries no sel_score"}
    return out


# =====================================================================================================================
# controls (pure; converter injected)
# =====================================================================================================================
def k1_identity(fan: dict, seam: dict, converter, *, n_expected: int, mutate: bool = False) -> dict:
    """K1: for every token, the dumped candidate at sel_idx through ``converter`` equals the seam's emitted ``poses`` (max abs <= 1e-5) and the
    dumped knots[sel_idx] equals the seam ``knots`` EXACTLY.  ``mutate`` = K1-MUT: own := candidate (sel_idx + 1) mod 149 (must FAIL)."""
    sidx = {t: i for i, t in enumerate(seam["token"]) if seam["source"][i] != "cv_standin"}
    n_pass = n_pose_fail = n_knot_fail = n_absent = 0
    worst = 0.0
    n_c = fan["anchor_traj"].shape[1]
    for i, t in enumerate(fan["token"]):
        j = sidx.get(str(t))
        if j is None:
            n_absent += 1
            continue
        sel = int(fan["sel_idx"][i])
        if mutate:
            sel = (sel + 1) % n_c
        knots = fan["anchor_traj"][i, sel]
        poses = np.asarray(converter(np.asarray(knots, np.float64)), np.float32)
        d = float(np.abs(poses - np.asarray(seam["poses"][j], np.float32)).max())
        worst = max(worst, d)
        pose_ok = d <= K1_TOL
        knot_ok = bool(np.array_equal(np.asarray(knots, np.float32), np.asarray(seam["knots"][j], np.float32)))
        n_pose_fail += not pose_ok
        n_knot_fail += not knot_ok
        n_pass += pose_ok and knot_ok
    return {"n_pass": int(n_pass), "n_expected": int(n_expected), "n_fan_tokens": int(len(fan["token"])), "n_absent_in_seam": int(n_absent),
            "n_pose_fail": int(n_pose_fail), "n_knot_fail": int(n_knot_fail), "max_abs_pose_diff": worst, "tol": K1_TOL, "mutate": bool(mutate),
            "pass": bool(n_pass == n_expected and n_absent == 0)}


def k2_nsel(tokens, own_pdms: np.ndarray, harness: dict) -> dict:
    """K2 N_SEL: score_plans PDMS of the own candidate vs the harness per-token PDMS (seed for seed)."""
    miss = [t for t in tokens if t not in harness]
    h = np.asarray([harness.get(t, np.nan) for t in tokens], np.float64)
    d = np.abs(np.asarray(own_pdms, np.float64) - h)
    d_f = np.where(np.isfinite(d), d, np.inf)
    frac = float(np.mean(d_f <= K2_TOL))
    mean_abs = float(np.mean(d_f)) * 100.0 if np.all(np.isfinite(d_f)) else float("inf")
    return {"n": int(len(tokens)), "n_missing_in_harness": len(miss), "frac_within_1e-3": round(frac, 6), "mean_abs_diff_x100": mean_abs,
            "max_abs_diff": (float(d_f.max()) if len(d_f) else None), "bars": {"frac": K2_FRAC, "mean_abs_x100": K2_MEAN_ABS_X100},
            "pass": bool(not miss and frac >= K2_FRAC and mean_abs <= K2_MEAN_ABS_X100)}


def k3_fan_shape(fan: dict, sub: dict) -> dict:
    a = fan["anchor_traj"]
    shape_ok = a.ndim == 4 and a.shape[1:] == (N_CAND, 8, 2)
    fan_finite = bool(np.isfinite(a).all())
    sub_finite = {s: bool(np.isfinite(v).all()) and v.shape[1:] == (N_CAND,) for s, v in sub.items()}
    return {"fan_shape": list(a.shape), "fan_finite": fan_finite, "sub_scores_finite_149": sub_finite,
            "pass": bool(shape_ok and fan_finite and all(sub_finite.values()) and set(sub) >= set(SUBS))}


def k4_bound(own: np.ndarray, oracle: np.ndarray, sel: np.ndarray) -> dict:
    viol = int(np.sum(oracle < own - 1e-12))
    rng = bool(np.all((np.asarray(sel) >= 0) & (np.asarray(sel) < N_CAND)))
    return {"n_violations": viol, "sel_idx_in_range": rng, "pass": bool(viol == 0 and rng)}


def k5_coverage(sample_tokens, per_seed: dict, expected_n: int) -> dict:
    """per_seed = {seed: {"fan": set, "seam": set, "scores": set, "harness": set}}; every set must equal the sample's, and have ``expected_n`` tokens."""
    want = set(sample_tokens)
    rep = {"expected_n": int(expected_n), "n_sample": len(want), "seeds": {}}
    ok = len(want) == expected_n and set(per_seed) == {"s0", "s1"}
    for sd, sets in per_seed.items():
        r = {}
        for nm, s in sets.items():
            eq = set(s) == want and len(s) == expected_n
            r[nm] = {"n": len(s), "equals_sample": bool(eq), "missing": len(want - set(s)), "unexpected": len(set(s) - want)}
            ok = ok and eq
        rep["seeds"][sd] = r
    rep["pass"] = bool(ok)
    return rep


# =====================================================================================================================
# oracle seam (E2's seam schema)
# =====================================================================================================================
def write_oracle_seam(path: str, seam: dict, fan: dict, oracle_idx: np.ndarray, converter) -> dict:
    """Same schema as the bridge's seam (``token, fingerprint, source, poses (n,8,3), knots (n,8,2), sampling, arm``), the candidate chosen by an
    ORACLE (max PDMS) in place of the model's own pick, in the OWN seam's token order.  Refuses on any seam token without a fan row."""
    fidx = {str(t): i for i, t in enumerate(fan["token"])}
    oidx = {str(t): int(k) for t, k in zip(fan["token"], oracle_idx)}
    toks, fps, srcs, poses, knots = [], [], [], [], []
    for i, t in enumerate(seam["token"]):
        t = str(t)
        if seam["source"][i] == "cv_standin":
            raise ReadRefused(f"seam token {t} is a cv_standin; the oracle seam is built over model rows only")
        if t not in fidx:
            raise ReadRefused(f"seam token {t} has no fan row")
        k = np.asarray(fan["anchor_traj"][fidx[t], oidx[t]], np.float32)
        toks.append(t)
        fps.append(str(seam["fingerprint"][i]))
        srcs.append("precomputed")
        knots.append(k)
        poses.append(np.asarray(converter(np.asarray(k, np.float64)), np.float32))
    arm = "ORACLE_" + str(seam["arm"])
    np.savez(path, token=np.asarray(toks), fingerprint=np.asarray(fps), source=np.asarray(srcs), poses=np.stack(poses), knots=np.stack(knots),
             sampling=np.asarray([8, 0.5]), arm=np.asarray(arm))
    return {"path": path, "arm": arm, "n": len(toks), "sha256": sha256_file(path)}


# =====================================================================================================================
# read
# =====================================================================================================================
def read_verdict(*, sample_inputs: str, fan_paths: dict, seam_paths: dict, scores_dirs: dict, harness_paths: dict, ci, converter,
                 expected_n: int = 2089, oracle_seam_dir: str = "", n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    sample = load_sample_inputs(sample_inputs)
    toks_sorted = sorted(sample)
    res = {"prereg": PREREG, "prereg_sha256_prefix": PREREG_SHA256_PREFIX, "tier": "T1-family NAVSIM v1.1 PDMS, non-reactive open loop; "
           "an ORACLE selection is not a deployable result: H is a ceiling, never a capability claim",
           "thresholds": {"HEADROOM": f"H >= {H_HEADROOM}", "PARTIAL": f"{H_PARTIAL} <= H < {H_HEADROOM}", "NO-HEADROOM": f"H < {H_PARTIAL}"},
           "estimator": "navsim_log_cluster_bootstrap over the sample's logs (B %d, seed %d), per seed; the question answered is 'would another draw "
                        "of LOGS give this H', blind to training / inference variance" % (n_boot, seed),
           "n_sample_tokens": len(sample), "n_sample_logs": len(set(sample.values())), "seeds": {}, "controls": {}, "beside": {}}
    per_seed_cov, controls, H = {}, {}, {}
    for sd in ("s0", "s1"):
        fan, seam = load_fan(fan_paths[sd]), load_seam(seam_paths[sd])
        fan_toks = [str(t) for t in fan["token"]]
        sub, missing = load_scores(scores_dirs[sd], fan_toks)
        harness = load_harness_csv(harness_paths[sd])
        cov = {"fan": set(fan_toks), "seam": {str(t) for t, s in zip(seam["token"], seam["source"]) if s != "cv_standin"},
               "scores": {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(scores_dirs[sd], "*.npz"))}, "harness": set(harness)}
        per_seed_cov[sd] = cov
        if sub is None:
            controls[f"{sd}_scores_missing"] = {"n_missing": len(missing), "pass": False}
            continue
        sel = np.asarray(fan["sel_idx"], np.int64)
        own, orc, oidx = own_and_oracle(sub["pdms"], sel)
        controls[f"K1_{sd}"] = k1_identity(fan, seam, converter, n_expected=expected_n)
        controls[f"K1_MUT_{sd}"] = k1_identity(fan, seam, converter, n_expected=expected_n, mutate=True)
        controls[f"K1_MUT_{sd}"]["must_fail"] = True
        controls[f"K1_MUT_{sd}"]["pass"] = not controls[f"K1_MUT_{sd}"]["pass"]        # the control passes when the mutated check FAILS
        controls[f"K2_{sd}"] = k2_nsel(fan_toks, own, harness)
        controls[f"K3_{sd}"] = k3_fan_shape(fan, sub)
        controls[f"K4_{sd}"] = k4_bound(own, orc, sel)
        logs = [sample.get(t, "") for t in fan_toks]
        gap100 = 100.0 * (orc - own)
        bs = bootstrap_H(gap100, logs, ci, n_boot, seed)
        res["seeds"][sd] = {"n_tokens": len(fan_toks), "H": (bs.get("H") if bs["status"] == "OK" else float(gap100.mean())), "interval": bs,
                            "outcome_this_seed": outcome(float(gap100.mean()))}
        H[sd] = float(gap100.mean())
        res["beside"][sd] = beside(sub, sel, fan.get("sel_score"))
        if oracle_seam_dir:
            os.makedirs(oracle_seam_dir, exist_ok=True)
            res["beside"][sd]["oracle_seam"] = write_oracle_seam(os.path.join(oracle_seam_dir, f"seam_ORACLE_{SEED_FILES[sd]}.npz"), seam, fan,
                                                                  oidx, converter)
    controls["K5"] = k5_coverage(sample_tokens=toks_sorted, per_seed=per_seed_cov, expected_n=expected_n)
    res["controls"] = controls
    res["controls_all_pass"] = bool(controls and all(c.get("pass") for c in controls.values()))
    if set(H) == {"s0", "s1"}:
        Hm = 0.5 * (H["s0"] + H["s1"])
        res["H_two_seed_mean"] = round(Hm, 4)
        res["F_H_inference_floor"] = round(abs(H["s0"] - H["s1"]), 4)
        res["seed_outcomes_agree"] = res["seeds"]["s0"]["outcome_this_seed"] == res["seeds"]["s1"]["outcome_this_seed"]
        res["outcome"] = outcome(Hm) if res["controls_all_pass"] else "NO_OUTCOME_DRAWN_CONTROL_FAILED"
        res["outcome_if_controls_had_passed_UNADMISSIBLE"] = None if res["controls_all_pass"] else outcome(Hm)
    else:
        res["outcome"] = "NO_OUTCOME_DRAWN_INCOMPLETE_INPUT"
    res["families"] = ("NOT PRODUCED HERE: run paired_families_navsim.py on seam_ORACLE_<arm>.npz (seam-b) vs the own seam (seam-a) per seed; "
                       "STRATEGIC and distance-keeping read UNAVAILABLE with the reason, as in X2 (see pod_fanhead.sh)")
    return res


# =====================================================================================================================
# score (POD ONLY: NAVSIM v1.1 venv)
# =====================================================================================================================
def require_navsim_v11() -> None:
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as W
    names = {m.name for m in W}
    if "COMFORTABLE" not in names or "DRIVING_DIRECTION" not in names:
        raise SystemExit(f"[fanhead] REFUSING: this navsim is not v1.1 (WeightedMetricIndex = {sorted(names)}); score_plans reads v1.1's "
                         f"COMFORTABLE / DRIVING_DIRECTION")


def build_cache_index(cache_dir: str) -> dict:
    """token -> metric_cache.pkl path.  NAVSIM v1.1 layout ``<cache>/<log>/<scenario_type>/<token>/metric_cache.pkl`` (``navtrain_cache_score.
    scan_pickles``); the token is the pickle's parent directory, so any depth works."""
    idx = {}
    for p in glob.glob(os.path.join(cache_dir, "**", "metric_cache.pkl"), recursive=True):
        t = os.path.basename(os.path.dirname(p))
        if t in idx:
            raise ReadRefused(f"token {t} has two metric caches: {idx[t]} and {p}")
        idx[t] = p
    return idx


def load_metric_cache(path: str):
    """NAVSIM's own ``MetricCache`` pickle (lzma-compressed by ``MetricCache.dump``; a raw pickle is also accepted)."""
    data = open(path, "rb").read()
    if data[:6] == b"\xfd7zXZ\x00":
        data = lzma.decompress(data)
    return pickle.loads(data)


def parts_from_metric_cache(mc) -> tuple:
    """(pdm_traj, ego, obs, centerline, route_lane_ids, drivable_area_map): the fields ``score_plans`` reads, in ITS order."""
    miss = [f for f in METRIC_CACHE_FIELDS if not hasattr(mc, f)]
    if miss:
        raise ReadRefused(f"MetricCache carries no {miss} (a NAVSIM v2 cache?)")
    return (mc.trajectory, mc.ego_state, mc.observation, mc.centerline, list(mc.route_lane_ids), mc.drivable_area_map)


def to_plans8(knots149: np.ndarray, converter) -> np.ndarray:
    return np.stack([converter(np.asarray(k, np.float64)) for k in knots149]).astype(np.float32)


_W: dict = {}


def _init_worker(refe_dir: str) -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path.insert(0, refe_dir)
    import navsim_pdm_targets as PT                       # REFe, unchanged
    require_navsim_v11()
    PT._setup()
    _W["PT"] = PT
    _W["conv"] = default_converter()


def _score_one(job: tuple) -> dict:
    tok, cache_path, knots, out_path = job
    t0 = time.process_time()
    try:
        parts = parts_from_metric_cache(load_metric_cache(cache_path))
        r = _W["PT"].score_plans(parts, to_plans8(knots, _W["conv"]))
        arrs = {k: np.asarray(r[k], np.float32) for k in SUBS}
        for k, v in arrs.items():
            if v.shape != (N_CAND,):
                raise ReadRefused(f"{k} shape {v.shape}")
        tmp = out_path + ".tmp.npz"
        np.savez(tmp, token=np.asarray(tok), **arrs)
        os.replace(tmp, out_path)
        return {"token": tok, "ok": True, "cpu_s": round(time.process_time() - t0, 3)}
    except Exception as e:                                 # noqa: BLE001  (reported per token; the run goes on)
        return {"token": tok, "ok": False, "err": f"{type(e).__name__}: {e}"[:300]}


def score_main(a) -> int:
    require_navsim_v11()
    if getattr(a, "bridge_py", ""):
        os.environ["FANHEAD_BRIDGE_PY"] = os.path.abspath(a.bridge_py)       # inherited by the pool workers
    fan = load_fan(a.fan_npz)
    toks = [str(t) for t in fan["token"]]
    if a.limit:
        toks = toks[:a.limit]
    os.makedirs(a.out, exist_ok=True)
    idx = build_cache_index(a.cache_dir)
    nw = max(1, min(int(a.workers), MAX_WORKERS))
    jobs, absent = [], []
    for i, t in enumerate(toks):
        op = os.path.join(a.out, f"{t}.npz")
        if os.path.exists(op):
            continue                                       # resumable
        if t not in idx:
            absent.append(t)
            continue
        jobs.append((t, idx[t], fan["anchor_traj"][i], op))
    print(f"[fanhead] {len(toks)} tokens, {len(jobs)} to score, {len(toks) - len(jobs) - len(absent)} already done, "
          f"{len(absent)} without a metric cache, workers {nw}", flush=True)
    errs, cpu = [], []
    t0 = time.time()
    if jobs:
        import multiprocessing as mp
        with mp.Pool(nw, initializer=_init_worker, initargs=(a.refe_dir,), maxtasksperchild=200) as pool:
            for n, r in enumerate(pool.imap_unordered(_score_one, jobs, chunksize=1), 1):
                if r["ok"]:
                    cpu.append(r["cpu_s"])
                else:
                    errs.append(r)
                if n % 25 == 0 or n == len(jobs):
                    print(f"  [{n}/{len(jobs)}] {time.time() - t0:.0f}s wall, {np.mean(cpu) if cpu else float('nan'):.2f} cpu-s/token, {len(errs)} errors",
                          flush=True)
    done = sum(os.path.exists(os.path.join(a.out, f"{t}.npz")) for t in toks)
    rec = {"fan_npz": a.fan_npz, "cache_dir": a.cache_dir, "n_tokens": len(toks), "n_scored_on_disk": done, "n_absent_cache": len(absent),
           "absent_head": absent[:10], "errors": errs[:20], "n_errors": len(errs), "workers": nw,
           "cpu_s_per_token_mean": (round(float(np.mean(cpu)), 3) if cpu else None), "wall_s": round(time.time() - t0, 1)}
    json.dump(rec, open(os.path.join(a.out, "_score_record.json"), "w", encoding="utf-8"), indent=1)
    rc = 0 if done == len(toks) else 1
    if a.harness_csv and done:                             # K2-lite on the scored tokens (smoke gate before the long run)
        sub, _ = load_scores(a.out, [t for t in toks if os.path.exists(os.path.join(a.out, f"{t}.npz"))])
        sel = np.asarray([fan["sel_idx"][i] for i, t in enumerate(toks) if os.path.exists(os.path.join(a.out, f"{t}.npz"))], np.int64)
        own = sub["pdms"][np.arange(len(sel)), sel]
        h = load_harness_csv(a.harness_csv)
        got = [t for t in toks if os.path.exists(os.path.join(a.out, f"{t}.npz"))]
        k2 = k2_nsel(got, own, h)
        print("ZZK2LITE " + json.dumps(k2))
        rc = rc or (0 if k2["pass"] else 5)
    print(f"ZZFANSCORE done={done}/{len(toks)} errors={len(errs)} rc={rc}", flush=True)
    return rc


def read_main(a) -> int:
    ci = load_navsim_ci(a.navsim_ci or os.environ.get("NAVSIM_CI_PATH", ""))
    conv = default_converter(getattr(a, "bridge_py", ""))
    v = read_verdict(sample_inputs=a.sample_inputs, fan_paths={"s0": a.fan_s0, "s1": a.fan_s1}, seam_paths={"s0": a.seam_s0, "s1": a.seam_s1},
                     scores_dirs={"s0": a.scores_s0, "s1": a.scores_s1}, harness_paths={"s0": a.harness_s0, "s1": a.harness_s1}, ci=ci,
                     converter=conv, expected_n=a.expected_n, oracle_seam_dir=a.oracle_seam_dir, n_boot=a.n_boot, seed=a.seed)
    v["inputs_sha256"] = {k: sha256_file(p) for k, p in (("sample_inputs", a.sample_inputs), ("fan_s0", a.fan_s0), ("fan_s1", a.fan_s1),
                                                         ("seam_s0", a.seam_s0), ("seam_s1", a.seam_s1))}
    json.dump(v, open(a.out_json, "w", encoding="utf-8"), indent=1, default=str)
    print("ZZFANHEAD " + json.dumps({"outcome": v["outcome"], "H_two_seed_mean": v.get("H_two_seed_mean"), "F_H": v.get("F_H_inference_floor"),
                                    "controls_all_pass": v["controls_all_pass"]}), flush=True)
    return 0 if v["controls_all_pass"] else 3


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--fan-npz", required=True)
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--refe-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--workers", type=int, default=MAX_WORKERS)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--harness-csv", default="")
    s.add_argument("--bridge-py", default="", help="taniteval/bench/navsim/bridge.py, loaded by path (also env FANHEAD_BRIDGE_PY)")
    r = sub.add_parser("read")
    r.add_argument("--sample-inputs", required=True)
    for nm in ("fan", "seam", "scores", "harness"):
        for sd in ("s0", "s1"):
            r.add_argument(f"--{nm}-{sd}", required=True)
    r.add_argument("--navsim-ci", default="")
    r.add_argument("--bridge-py", default="")
    r.add_argument("--out-json", required=True)
    r.add_argument("--oracle-seam-dir", default="")
    r.add_argument("--expected-n", type=int, default=2089)
    r.add_argument("--n-boot", type=int, default=N_BOOT)
    r.add_argument("--seed", type=int, default=BOOT_SEED)
    a = ap.parse_args(argv)
    return score_main(a) if a.cmd == "score" else read_main(a)


if __name__ == "__main__":
    sys.exit(main())
