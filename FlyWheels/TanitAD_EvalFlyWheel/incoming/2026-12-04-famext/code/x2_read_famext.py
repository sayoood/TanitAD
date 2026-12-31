#!/usr/bin/env python3
"""x2_read -- G4: the dev-box reader of the X2 read (H-NT-DECIDE-1).  Joins the per-token scorer CSVs of A1 (nt-a1-s0) and A0 (theta_DEC) at
inference seeds 0 and 1, runs the paired log-cluster bootstrap (``navsim_bars8.pair_record`` -> ``navsim_ci.paired_log_cluster_bootstrap``,
single-stage, B 2000, seed 0, cluster log_name, sensitivity nuplan_drive, >= 8 clusters; PREREG_NT_DECIDE sec. 7) and writes ``X2_VERDICT.json``.

It RE-IMPLEMENTS NO RULE: the selection / plateau / verdict table / D and D_M are ``nt_decide_rules`` (this folder).  What this file adds on top:
  * R2 of AMENDMENT_ACK_X2X3: the rules' ``UNSPECIFIED_...`` cell is reported as **DATA NOT SHOWN** (no DATA claim, split beside, PI decides);
  * R4: P within +-1.0 of L_D or 75.0 and no A1r supplied  ->  **BAND: A1r pending** (the provisional row is kept beside, never claimed);
  * "separated" = the paired A1 - A0 interval lies ABOVE 0 at log_name AND at nuplan_drive, AT EACH inference seed (conjunction over s0 and s1;
    a drive level that CANNOT-RULE counts as NOT separated -- stricter than ``compact_pair.positive``, which passes it);
  * the sec. 6 controls this reader can check (K6 self-pair 0.0 / [0,0], K6 shuffled pairing widens, identical tokens, scorer count guards,
    REFe constants 88.99 / 84.46, and -- when the sample CSVs are supplied -- K0's A0 76.36 / 75.68, K5 R8_BLIND < STOP 67.57 and the
    wrong_token turn-cell drop); every control it CANNOT check is listed with the reason.  A failed control => no verdict (PREREG 6).

Refuses (exit 2, ``ReadRefusal``): a missing / duplicate token, a token-set mismatch between arms, an expected-n mismatch, fewer than 8 log clusters,
a scorer count guard that is not PASS, a pdm_score (two-stage) frame, a NAVSIM_BARS8_MUTATION in the environment.

    python x2_read.py read   --inputs navtest_inputs.json.gz --a1-s0 .. --a1-s1 .. --a0-s0 .. --a0-s1 .. --selection SELECTION.json --out-dir OUT
    python x2_read.py select --sample-scores <X23>/sample --out SELECTION.json          # PREREG sec. 5 from the 10 EMA sample CSVs

Tier: T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, Thor CUDA roll + Thor CPU scorer (never closed loop).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import nt_decide_rules as R  # noqa: E402   (the frozen rules; not re-implemented here)

REL_BARS8 = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py"
REL_CI = "taniteval/adapters/navsim_ci.py"
TIER = "T1-family, NAVSIM v1.1 PDMS, non-reactive open loop, Thor CUDA roll / Thor CPU scorer (never closed loop)"
STOP_SAMPLE = 67.57          # PREREG sec. 6 K5
K0_SAMPLE = (76.36, 75.68)   # PREREG sec. 6 K0: A0 on the registered sample, s0 / s1
REFE_P2_TOL = 0.01
SEEDS = ("s0", "s1")


class ReadRefusal(RuntimeError):
    """Refuses rather than guesses; every message names the defect it prevents."""


# ---- imports of the pinned instruments ---------------------------------------------------------------------------------------------
def _repo_root(start: str = HERE):
    p = os.path.abspath(start)
    for _ in range(10):
        if os.path.exists(os.path.join(p, REL_CI)):
            return p
        q = os.path.dirname(p)
        if q == p:
            break
        p = q
    return None


_B = None


def load_bars8(bars8_path: str = "", ci_path: str = ""):
    """Import navsim_bars8 by path (``--bars8-path`` / NAVSIM_BARS8_PATH / the repo tree above this file) and pin its estimator."""
    global _B
    if _B is not None and not bars8_path:
        return _B
    if os.environ.get("NAVSIM_BARS8_MUTATION", ""):
        raise ReadRefusal("NAVSIM_BARS8_MUTATION is set in the environment: a mutated estimator may not produce a verdict")
    root = _repo_root()
    cands = [bars8_path, os.environ.get("NAVSIM_BARS8_PATH", ""), os.path.join(root, REL_BARS8) if root else ""]
    for p in cands:
        if p and os.path.exists(p):
            spec = importlib.util.spec_from_file_location("navsim_bars8_x2", p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["navsim_bars8_x2"] = mod
            spec.loader.exec_module(mod)
            cp = ci_path or os.environ.get("NAVSIM_CI_PATH", "") or (os.path.join(root, REL_CI) if root else "")
            mod.load_ci(cp)
            mod.__path__x2__ = p
            _B = mod
            return mod
    raise ReadRefusal("navsim_bars8.py not found: pass --bars8-path or set NAVSIM_BARS8_PATH")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


# ---- reading one scorer CSV --------------------------------------------------------------------------------------------------------
def read_arm(B, path: str, label: str, expect_tokens, *, require_counts: bool, guards: dict) -> pd.DataFrame:
    """Scorer CSV -> per-token frame (NC DAC TTC EP C DDC PDMS).  Refuses duplicates, invalid rows, a token-set mismatch, a non-PASS count guard."""
    if not os.path.exists(path):
        raise ReadRefusal(f"{label}: CSV not found: {path}")
    try:
        df = B.read_scores_csv(path)
    except B.BarsError as e:
        raise ReadRefusal(f"{label}: {e}") from e
    if df.attrs.get("n_invalid_dropped", 0):
        raise ReadRefusal(f"{label}: {df.attrs['n_invalid_dropped']} invalid rows in {path} -- a partial score reads like a result; refused")
    if df[list(B.METRICS)].isna().any().any():
        raise ReadRefusal(f"{label}: NaN scores in {path}")
    got = set(df.index)
    if expect_tokens is not None and got != expect_tokens:
        miss, extra = sorted(expect_tokens - got), sorted(got - expect_tokens)
        raise ReadRefusal(f"{label}: token set differs from the expected set: {len(miss)} missing (e.g. {miss[:3]}), "
                          f"{len(extra)} unexpected (e.g. {extra[:3]})")
    cpath = path[:-4] + ".counts.json" if path.lower().endswith(".csv") else ""
    if cpath and os.path.exists(cpath):
        counts = json.load(open(cpath, encoding="utf-8"))
        try:
            B.check_counts_guard(path, counts, label)
        except B.BarsError as e:
            raise ReadRefusal(str(e)) from e
        guards[label] = {"counts_json": cpath, "status": counts.get("status")}
    elif require_counts:
        raise ReadRefusal(f"{label}: no counts.json beside {path} (assert on the scorer's own guard; --no-require-counts only for synthetic data)")
    else:
        guards[label] = {"counts_json": None, "status": "NOT VERIFIED (absent)"}
    return df


def _pdms(df, toks=None) -> float:
    d = df if toks is None else df.loc[list(toks)]
    return 100.0 * float(d["PDMS"].mean())


def _sep(rec: dict) -> dict:
    """log_name / nuplan_drive 'above 0' from a ``pair_record``.  A drive level that CANNOT-RULE is NOT separated here (stricter than the lib)."""
    iv = rec["interval"]
    if iv.get("status") != "OK":
        raise ReadRefusal(f"paired interval UNAVAILABLE: {iv.get('reason')} (n_clusters {iv.get('n_clusters')})")
    dr = iv["drive_level"]
    drive_ok = dr.get("status") == "OK"
    return {"delta_x100": rec["delta_x100"], "wins": rec["wins"], "ties": rec["ties"], "losses": rec["losses"], "n": rec["n"],
            "log_name": {"lo": iv["lo"], "hi": iv["hi"], "n_clusters": iv["n_clusters"], "above_0": bool(iv["lo"] > 0)},
            "nuplan_drive": ({"lo": dr["lo"], "hi": dr["hi"], "n_clusters": dr["n_clusters"], "above_0": bool(dr["lo"] > 0)} if drive_ok
                             else {"status": dr.get("status"), "reason": dr.get("reason"), "above_0": False}),
            "separated_above_0": bool(iv["lo"] > 0 and drive_ok and dr["lo"] > 0)}


# ---- the read ----------------------------------------------------------------------------------------------------------------------
def read_x2(spec: dict) -> dict:
    """``spec`` keys: inputs, a1{s0,s1}, a0{s0,s1}; optional a1r{s0,s1}, selection (path|dict), selection_a1r, refe_p2{s0,s1}, refe_method, prior{s0,s1},
    stop, sample{inputs,a0_s0,a0_s1,blind,chosen_s0,wrongtoken}, expect_n (12146; 0 = off), require_counts (True), bars8_path, ci_path."""
    B = load_bars8(spec.get("bars8_path", ""), spec.get("ci_path", ""))
    cfg = {**B.DEFAULT_CFG}
    if cfg["n_boot"] != 2000 or cfg["seed"] != 0:
        raise ReadRefusal(f"bootstrap config {cfg['n_boot']}/{cfg['seed']} is not the registered B 2000, seed 0")
    if R.L_D != 84.5:
        raise ReadRefusal(f"nt_decide_rules.L_D is {R.L_D}, AMENDMENT_ACK_NT.txt records 84.5")
    req = spec.get("require_counts", True)
    guards: dict = {}

    ti = B.load_inputs(spec["inputs"])
    toks = sorted(ti.index)
    exp_n = spec.get("expect_n", 12146)
    if exp_n and len(toks) != exp_n:
        raise ReadRefusal(f"inputs carry {len(toks)} tokens, expected {exp_n}")
    expect = set(toks)
    cl = [str(x) for x in ti.loc[toks]["log"]]
    n_logs = len(set(cl))
    if n_logs < 8:
        raise ReadRefusal(f"only {n_logs} log clusters (< 8): the log-cluster bootstrap cannot rule")

    def arms(key, labels=SEEDS):
        d = spec.get(key)
        if not d:
            return None
        return {s: read_arm(B, d[s], f"{key}_{s}", expect, require_counts=req, guards=guards) for s in labels if d.get(s)}

    A1, A0 = arms("a1"), arms("a0")
    if not A1 or not A0 or set(A1) != set(SEEDS) or set(A0) != set(SEEDS):
        raise ReadRefusal("a1 and a0 each need both inference seeds (s0, s1)")
    A1R = arms("a1r")
    if A1R is not None and set(A1R) != set(SEEDS):
        raise ReadRefusal("a1r needs both inference seeds")
    REFE = arms("refe_p2")
    REFM = read_arm(B, spec["refe_method"], "refe_method", expect, require_counts=req, guards=guards) if spec.get("refe_method") else None
    PRI = arms("prior")
    STOP = read_arm(B, spec["stop"], "stop", expect, require_counts=req, guards=guards) if spec.get("stop") else None

    P = lambda df: round(_pdms(df, toks), 4)   # noqa: E731
    per_seed_a1 = {s: P(A1[s]) for s in SEEDS}
    per_seed_a0 = {s: P(A0[s]) for s in SEEDS}
    P_a1_seed_mean = round((per_seed_a1["s0"] + per_seed_a1["s1"]) / 2.0, 4)
    P_a0 = round((per_seed_a0["s0"] + per_seed_a0["s1"]) / 2.0, 4)

    # ---- the paired intervals (B 2000, seed 0) ----
    pairs = {s: _sep(B.pair_record(A1[s], A0[s], toks, cl, cfg)) for s in SEEDS}
    sep_log = all(pairs[s]["log_name"]["above_0"] for s in SEEDS)
    sep_drive = all(pairs[s]["nuplan_drive"]["above_0"] for s in SEEDS)

    mean_df = lambda frames: sum(f.loc[toks] for f in frames) / len(frames)   # noqa: E731
    a1_mean_df, a0_mean_df = mean_df([A1[s] for s in SEEDS]), mean_df([A0[s] for s in SEEDS])
    pair_seedmean = _sep(B.pair_record(a1_mean_df, a0_mean_df, toks, cl, cfg))

    # ---- A1r branch (PREREG 4.3): P = mean over TRAINING seeds of each seed's inference-seed mean; no band; sep from the pooled pairing ----
    a1r_block = None
    P_used, sep_log_used, sep_drive_used = P_a1_seed_mean, sep_log, sep_drive
    if A1R is not None:
        per_seed_a1r = {s: P(A1R[s]) for s in SEEDS}
        P_a1r = round((per_seed_a1r["s0"] + per_seed_a1r["s1"]) / 2.0, 4)
        P_used = round((P_a1_seed_mean + P_a1r) / 2.0, 4)
        pooled = _sep(B.pair_record(mean_df([A1[s] for s in SEEDS] + [A1R[s] for s in SEEDS]), a0_mean_df, toks, cl, cfg))
        sep_log_used, sep_drive_used = pooled["log_name"]["above_0"], pooled["nuplan_drive"]["above_0"]
        a1r_block = {"P_a1r": P_a1r, "per_inference_seed": per_seed_a1r, "P_two_training_seed_mean": P_used, "pooled_pair_vs_A0": pooled,
                     "note": "BUILDER CONVENTION (MM to confirm): sep read on the per-token mean of the 4 A1/A1r CSVs minus the A0 seed mean; "
                             "plateau must hold for A1 AND A1r (their own sec. 5 selections)"}

    # ---- selection / plateau ----
    sel = spec.get("selection")
    if sel is None:
        raise ReadRefusal("no selection: pass SELECTION.json (select output or snaps.json)")
    sel = _load_selection(sel)
    plateau = bool(sel["plateau_holds"])
    sel_r = None
    if A1R is not None:
        if spec.get("selection_a1r") is None:
            raise ReadRefusal("a1r supplied without selection_a1r (its own sec. 5 plateau)")
        sel_r = _load_selection(spec["selection_a1r"])
        plateau = plateau and bool(sel_r["plateau_holds"])

    # ---- sec. 4.1 via the frozen rules, then R2 / R4 ----
    raw = R.verdict(P_used, P_a0, sep_log_used, sep_drive_used, plateau, l_d=R.L_D)
    v = raw["verdict"]
    r2 = v.startswith("UNSPECIFIED")
    if r2:
        v = "DATA NOT SHOWN"
    band = bool(raw["needs_A1r_replicate"]) and A1R is None
    final = "BAND: A1r pending" if band else v
    if A1R is not None:
        raw["needs_A1r_replicate"] = False      # the band is applied only to a single training seed ("no band" once A1r is read)

    # ---- sec. 4.2 split, beside, plus the REFe lines recomputed from the CSVs ----
    refe_block = {}
    if REFE:
        p2 = {s: P(REFE[s]) for s in SEEDS}
        refe_block["p2_per_seed"] = p2
        refe_block["p2_mean"] = round((p2["s0"] + p2["s1"]) / 2.0, 4)
    if REFM is not None:
        refe_block["method_matched"] = P(REFM)
    d_ci = None
    if REFE and REFM is not None:
        d_ci = _share_ci(B, cl, toks, A1, A0, REFE, REFM, cfg)

    # ---- beside: sub-scores, cells, floors, the other pairs ----
    subs = {m: {"A1": {s: round(100 * float(A1[s].loc[toks][m].mean()), 4) for s in SEEDS},
                "A0": {s: round(100 * float(A0[s].loc[toks][m].mean()), 4) for s in SEEDS}} for m in B.SUBS}
    for m in B.SUBS:
        subs[m]["paired_A1_minus_A0"] = {s: _sep(B.pair_record(A1[s], A0[s], toks, cl, cfg, col=m)) for s in SEEDS}
    cells = {}
    strat = np.array([B.command_stratum(x) for x in ti.loc[toks]["command"]])
    for nm in ("straight", "turn"):
        m = strat == nm
        tt = [t for t, k in zip(toks, m) if k]
        cc = [c for c, k in zip(cl, m) if k]
        if len(set(cc)) < 8:
            cells[nm] = {"status": "CANNOT-RULE", "n": len(tt), "n_log_clusters": len(set(cc))}
            continue
        cells[nm] = {"n": len(tt), "A1": {s: round(_pdms(A1[s], tt), 4) for s in SEEDS}, "A0": {s: round(_pdms(A0[s], tt), 4) for s in SEEDS},
                     "paired_A1_minus_A0": {s: _sep(B.pair_record(A1[s], A0[s], tt, cc, cfg)) for s in SEEDS}}
    floors = {"STOP": None if STOP is None else P(STOP),
              "PRIOR_ha0p": None if PRI is None else {s: P(PRI[s]) for s in SEEDS},
              "A1_minus_PRIOR": None if PRI is None else {s: _sep(B.pair_record(A1[s], PRI[s], toks, cl, cfg)) for s in SEEDS}}
    f_inf_navtest = {"A1": round(abs(per_seed_a1["s0"] - per_seed_a1["s1"]), 4), "A0": round(abs(per_seed_a0["s0"] - per_seed_a0["s1"]), 4)}

    controls = _controls(B, spec, A1, A0, REFE, REFM, toks, cl, cfg, expect, req, guards)
    failed = [k for k, c in controls["checked"].items() if not c["pass"]]

    out = {"id": "X2_VERDICT", "prereg": "PREREG_NT_DECIDE.md sec. 3/4/6/7 + AMENDMENT1 + AMENDMENT_ACK_NT (L_D 84.5) + AMENDMENT_ACK_X2X3 (R2, R4)",
           "tier": TIER, "estimator": {"name": "paired_navsim_log_cluster_bootstrap", "aggregation": "single_stage_token_mean", "B": cfg["n_boot"],
                                       "seed": cfg["seed"], "cluster": "log_name", "sensitivity": "nuplan_drive", "n_logs": n_logs, "n_tokens": len(toks),
                                       "answers": "another draw of LOGS only; inference = F_inf; training = A1r (H-ESTIM-SEED-1)"},
           "inputs": {k: ({s: {"path": p, "sha256": _sha256(p)} for s, p in v_.items()} if isinstance(v_, dict) else {"path": v_, "sha256": _sha256(v_)})
                      for k, v_ in spec.items() if k in ("a1", "a0", "a1r", "refe_p2", "prior") and v_} | {
               "inputs_json": {"path": spec["inputs"], "sha256": _sha256(spec["inputs"])}},
           "status": "STOPPED_CONTROL_FAILED" if failed else "OK", "failed_controls": failed}
    if failed:
        out.update({"verdict": None, "note": "PREREG sec. 6: a control did not read its known value -- no verdict is written", "controls": controls})
        return out
    out.update({
        "P": P_used, "P_definition": "A1 navtest PDMS x100, arm R8_LEGAL, mean over inference seeds 0 and 1" + (
            " and over the two training seeds (A1r supplied)" if A1R is not None else ""),
        "A1_per_inference_seed": per_seed_a1, "A1_inference_seed_mean": P_a1_seed_mean, "A0_score": P_a0, "A0_per_inference_seed": per_seed_a0,
        "paired_A1_minus_A0": {"per_inference_seed": pairs, "seed_mean_pairing_beside": pair_seedmean,
                               "separated_log_name_both_seeds": sep_log, "separated_nuplan_drive_both_seeds": sep_drive},
        "selection": {"chosen_step": sel.get("chosen_step"), "F_inf": sel["F_inf"], "plateau_holds": plateau, "plateau_gap": sel.get("plateau_gap"),
                      "plateau_threshold": sel.get("plateau_threshold"), "means": sel.get("means")},
        "F_inf_navtest_beside": f_inf_navtest,
        "verdict": final, "verdict_41": v, "rules_raw": raw, "R2_DATA_NOT_SHOWN": r2, "needs_A1r_replicate": bool(band),
        "provisional_if_band": v if band else None,
        "D": raw["D"], "D_M": raw["D_M"], "D_M_reading": raw["D_M_reading"], "residual": raw["residual"], "D_share_ci_beside": d_ci,
        "split_names": "the three variances: episodes/logs = this bootstrap; inference = F_inf; training = A1r" + ("" if A1R is not None else " (not trained)"),
        "refe_lines_from_csv": refe_block, "sub_scores_x100": subs, "cells": cells, "floors": floors, "a1r": a1r_block, "a1r_selection": sel_r,
        "families": "NOT PRODUCED HERE: the four metric families are RUNBOOK step 11 (families7 / paired_families_navsim); STRATEGIC reads UNAVAILABLE, n = 0",
        "controls": controls, "count_guards": guards,
        "rule_zero": "a SENSORS/BACKBONE, BOTH, UNDERTRAINED or DATA NOT SHOWN verdict is a waypoint: the next arm in PREREG 4.2 is executed, or its blocker named"})
    return out


def _load_selection(sel) -> dict:
    d = json.load(open(sel, encoding="utf-8")) if isinstance(sel, str) else dict(sel)
    if "ema" in d and "plateau_holds" not in d:
        d = R.select_snapshot(d["ema"])
    for k in ("F_inf", "plateau_holds"):
        if k not in d:
            raise ReadRefusal(f"selection lacks {k!r}")
    return d


def _share_ci(B, cl, toks, A1, A0, REFE, REFM, cfg) -> dict:
    """D and D_M with a percentile interval from the SAME log draws for all arms (``boot_statistics``, same seed): the sec. 4.2 'three-arm bootstrap'."""
    ci = B.load_ci()
    f = lambda df: np.mean([100.0 * df.loc[list(toks), "PDMS"].to_numpy(float)], axis=0)   # noqa: E731
    a1 = (f(A1["s0"]) + f(A1["s1"])) / 2
    a0 = (f(A0["s0"]) + f(A0["s1"])) / 2
    re = (f(REFE["s0"]) + f(REFE["s1"])) / 2
    rm = f(REFM)
    bs = lambda x: ci.boot_statistics(x, cl, n_boot=cfg["n_boot"], seed=cfg["seed"])   # noqa: E731
    b1, b0, be, bm = bs(a1), bs(a0), bs(re), bs(rm)
    out = {}
    for nm, den in (("D", be - b0), ("D_M", bm - b0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (b1 - b0) / den
        x = x[np.isfinite(x)]
        out[nm] = {"lo": round(float(np.percentile(x, 2.5)), 4), "hi": round(float(np.percentile(x, 97.5)), 4), "n_draws": int(len(x))}
    out["note"] = "beside, never deciding; same draws for all four arms; the point values come from nt_decide_rules.verdict"
    return out


# ---- controls ----------------------------------------------------------------------------------------------------------------------
def _controls(B, spec, A1, A0, REFE, REFM, toks, cl, cfg, expect, req, guards) -> dict:
    chk, nochk = {}, {}
    # K6: the estimator reads its known values
    s = B.pair_record(A1["s0"], A1["s0"], toks, cl, cfg)
    iv = s["interval"]
    drv = iv.get("drive_level", {})
    chk["K6_self_pair_zero"] = {"pass": bool(s["delta_x100"] == 0.0 and iv.get("status") == "OK" and iv["lo"] == 0.0 and iv["hi"] == 0.0
                                             and (drv.get("status") != "OK" or (drv["lo"] == 0.0 and drv["hi"] == 0.0))),
                                "delta_x100": s["delta_x100"], "log_ci": [iv.get("lo"), iv.get("hi")], "drive_ci": [drv.get("lo"), drv.get("hi")],
                                "known": "exactly 0.0 with CI [0, 0]"}
    # the registered form (nt_k6.py): A1_s0 against ITSELF with its per-token scores permuted across tokens -> delta 0, interval WIDENS (lo < 0 < hi)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(toks))
    shuf = A1["s0"].loc[toks].copy()
    shuf = pd.DataFrame(shuf.to_numpy()[perm], index=toks, columns=shuf.columns)
    sh = B.pair_record(A1["s0"], shuf, toks, cl, cfg)["interval"]
    chk["K6_shuffled_pairing_widens"] = {"pass": bool(sh.get("status") == "OK" and sh["lo"] < 0.0 < sh["hi"]), "log_ci": [sh.get("lo"), sh.get("hi")],
                                         "known": "token-shuffled self-pairing: interval widens to lo < 0 < hi (a [0, 0] here = blind to a mis-joined pair)"}
    chk["identical_tokens_all_arms"] = {"pass": True, "n": len(toks), "note": "read_arm refused any set that differs from the inputs' token set"}
    bad = {k: v["status"] for k, v in guards.items() if v["status"] != "PASS" and "NOT VERIFIED" not in str(v["status"])}
    chk["scorer_count_guards"] = {"pass": not bad, "guards": guards, "bad": bad,
                                  "unverified": [k for k, v in guards.items() if "NOT VERIFIED" in str(v["status"])]}
    if REFE:
        p2 = round((_pdms(REFE["s0"], toks) + _pdms(REFE["s1"], toks)) / 2, 4)
        chk["REFe_P2_reads_88.99"] = {"pass": abs(p2 - R.REFE_FULL) <= REFE_P2_TOL, "read": p2, "constant": R.REFE_FULL, "tol": REFE_P2_TOL}
    else:
        nochk["REFe_P2_reads_88.99"] = "refe_p2 CSVs not supplied"
    if REFM is not None:
        pm = round(_pdms(REFM, toks), 4)
        chk["REFe_method_reads_84.46"] = {"pass": abs(pm - R.REFE_METHOD) <= REFE_P2_TOL, "read": pm, "constant": R.REFE_METHOD, "tol": REFE_P2_TOL}
    else:
        nochk["REFe_method_reads_84.46"] = "refe_method CSV not supplied"
    # sample-side controls (optional: the navtrain sample CSVs of RUNBOOK steps 4 and 6)
    smp = spec.get("sample") or {}
    sB = None
    if smp.get("inputs"):
        sti = B.load_inputs(smp["inputs"])
        stoks = set(sti.index)
        sB = sti
    def srd(key):
        return read_arm(B, smp[key], f"sample_{key}", stoks if sB is not None else None, require_counts=req, guards={}) if smp.get(key) else None
    a0s0, a0s1 = srd("a0_s0"), srd("a0_s1")
    if a0s0 is not None and a0s1 is not None:
        r0, r1 = round(_pdms(a0s0), 2), round(_pdms(a0s1), 2)
        chk["K0_A0_sample_reads_76.36_75.68"] = {"pass": bool(abs(r0 - K0_SAMPLE[0]) <= 0.01 and abs(r1 - K0_SAMPLE[1]) <= 0.01), "read": [r0, r1],
                                                  "known": list(K0_SAMPLE), "tol": 0.01,
                                                  "scope": "PDMS values only; the BIT-IDENTITY of the rows is K0_BRIDGE.json on Thor"}
    else:
        nochk["K0_A0_sample_reads_76.36_75.68"] = "sample a0_s0 / a0_s1 CSVs not supplied (K0 itself is K0_BRIDGE.json, Thor)"
    blind = srd("blind")
    if blind is not None:
        b = round(_pdms(blind), 4)
        chk["K5_blind_below_STOP"] = {"pass": b < STOP_SAMPLE, "read": b, "known": f"< STOP {STOP_SAMPLE}"}
    else:
        nochk["K5_blind_below_STOP"] = "sample blind CSV not supplied"
    ch, wt = srd("chosen_s0"), srd("wrongtoken")
    if ch is not None and wt is not None and sB is not None:
        turn = [t for t in sB.index if B.command_stratum(sB.loc[t, "command"]) == "turn"]
        if turn:
            c_t, w_t = round(_pdms(ch, turn), 4), round(_pdms(wt, turn), 4)
            chk["K5_wrong_token_lowers_turn_cell"] = {"pass": w_t < c_t, "chosen_turn": c_t, "wrong_token_turn": w_t, "n_turn": len(turn),
                                                       "known": "wrong_token turn-cell PDMS < unmutated chosen turn-cell PDMS"}
        else:
            nochk["K5_wrong_token_lowers_turn_cell"] = "no turn-command token in the sample inputs"
    else:
        nochk["K5_wrong_token_lowers_turn_cell"] = "sample chosen_s0 / wrongtoken CSVs or sample inputs not supplied"
    for k, why in (("K1_train_eq_inference_feed", "pre-launch, on Thor: nt/labels/a1_controls/CONTROLS_B_final.json"),
                   ("K2_independent_targets", "pre-launch, CONTROLS_B_final.json"), ("K3_exclusion", "pre-launch, CONTROLS_B_final.json"),
                   ("K4_map_off", "pre-launch smoke grads, trainer side"),
                   ("K7_trunk_trained", "needs checkpoints + metrics.jsonl: nt_controls.py k7-trunk -> K7.json (Thor / dev box CPU)"),
                   ("K8_launch_gate", "PASS token file nt/gate_009d1cbad678_nt-a1-s0/PASS_009d1cbad678.json"),
                   ("K0_row_bit_identity", "rows live on Thor: K0_BRIDGE.json (ZZK0_PASS)")):
        nochk[k] = why
    return {"checked": chk, "not_checked_by_this_reader": nochk, "all_checked_pass": all(c["pass"] for c in chk.values())}


# ---- selection from the sample CSVs (PREREG sec. 5; RUNBOOK step 5) ---------------------------------------------------------------
def select_from_sample(sample_dir: str, expect_n: int = 2089, require_counts: bool = True) -> dict:
    B = load_bars8()
    guards: dict = {}
    snaps, raw_snaps, ref = {}, {}, None
    for kind, store in (("ema", snaps), ("raw", raw_snaps)):
        for step in R.STEPS:
            vals = []
            for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
                lbl = f"r8sel_{kind}{step}_{arm}"
                path = next((p for p in (os.path.join(sample_dir, "scores", lbl, lbl + ".csv"), os.path.join(sample_dir, lbl, lbl + ".csv")) if os.path.exists(p)), "")
                if not path:
                    if kind == "raw":
                        vals = None
                        break
                    raise ReadRefusal(f"missing sample score {lbl}.csv under {sample_dir}")
                df = read_arm(B, path, lbl, ref, require_counts=require_counts, guards=guards)
                ref = set(df.index) if ref is None else ref
                if expect_n and len(df) != expect_n:
                    raise ReadRefusal(f"{lbl}: {len(df)} rows, expected {expect_n}")
                vals.append(round(100.0 * float(df["PDMS"].mean()), 4))
            if vals:
                store[str(step)] = vals
    out = R.select_snapshot(snaps)
    out["snaps"] = {"ema": snaps, "raw_reported_beside_never_chosen": raw_snaps}
    out["count_guards"] = guards
    return out


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("read")
    r.add_argument("--inputs", required=True)
    for k in ("a1-s0", "a1-s1", "a0-s0", "a0-s1"):
        r.add_argument(f"--{k}", required=True)
    for k in ("a1r-s0", "a1r-s1", "refe-p2-s0", "refe-p2-s1", "refe-method", "prior-s0", "prior-s1", "stop", "selection", "selection-a1r",
              "sample-inputs", "sample-a0-s0", "sample-a0-s1", "sample-blind", "sample-chosen-s0", "sample-wrongtoken", "bars8-path", "ci-path"):
        r.add_argument(f"--{k}", default="")
    r.add_argument("--expect-n", type=int, default=12146)
    r.add_argument("--no-require-counts", action="store_true")
    r.add_argument("--out-dir", required=True)
    # famext hook (additive; absent flags = the original behaviour, byte for byte): DISTANCE KEEPING + STRATEGIC beside the verdict, in X2_FAMEXT.json
    r.add_argument("--famext-cache-dir", default="")
    r.add_argument("--famext-arm", action="append", default=[], help="NAME=seam.npz (repeatable)")
    r.add_argument("--famext-base", default="", help="NAME=seam.npz")
    r.add_argument("--famext-layout", default="nested")
    s = sp.add_parser("select")
    s.add_argument("--sample-scores", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--expect-n", type=int, default=2089)
    s.add_argument("--no-require-counts", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "select":
            res = select_from_sample(a.sample_scores, a.expect_n, not a.no_require_counts)
            json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=_json_default)
            print(json.dumps({k: res[k] for k in ("chosen_step", "F_inf", "plateau_holds")}))
            return 0
        pair = lambda p: {"s0": getattr(a, p + "_s0"), "s1": getattr(a, p + "_s1")} if getattr(a, p + "_s0") else None   # noqa: E731
        spec = {"inputs": a.inputs, "a1": pair("a1"), "a0": pair("a0"), "a1r": pair("a1r"), "refe_p2": pair("refe_p2"), "prior": pair("prior"),
                "refe_method": a.refe_method or None, "stop": a.stop or None, "selection": a.selection or None, "selection_a1r": a.selection_a1r or None,
                "sample": {"inputs": a.sample_inputs, "a0_s0": a.sample_a0_s0, "a0_s1": a.sample_a0_s1, "blind": a.sample_blind,
                           "chosen_s0": a.sample_chosen_s0, "wrongtoken": a.sample_wrongtoken},
                "expect_n": a.expect_n, "require_counts": not a.no_require_counts, "bars8_path": a.bars8_path, "ci_path": a.ci_path}
        res = read_x2(spec)
    except ReadRefusal as e:
        print(f"[x2_read] REFUSED: {e}", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "X2_VERDICT.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=_json_default)
    print(json.dumps({"verdict": res.get("verdict"), "status": res["status"], "P": res.get("P"), "A0": res.get("A0_score"), "out": path}))
    if a.cmd == "read" and a.famext_cache_dir:
        import famext_read as _FR                          # famext_read.py sits beside this file (code/)
        arms = dict(x.split("=", 1) for x in a.famext_arm)
        bn = ""
        if a.famext_base:
            bn, bp = a.famext_base.split("=", 1)
            arms[bn] = bp
        fx = _FR.run(a.inputs, arms, bn, a.famext_cache_dir, a.famext_layout)
        fp = os.path.join(a.out_dir, "X2_FAMEXT.json")
        json.dump(fx, open(fp, "w", encoding="utf-8"), indent=1, default=_FR._j)
        print(json.dumps({"famext": fx.get("status"), "out": fp}))
    return 0 if res["status"] == "OK" else 3


if __name__ == "__main__":
    sys.exit(main())
