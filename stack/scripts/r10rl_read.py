#!/usr/bin/env python3
"""R10-RL stage 2 READER: the offline read of the pilot, exactly as `PREREG_R10RL_DRAFT.md` sec. 5, 7, 8 (item 12) and 9 state it.

    python r10rl_read.py \
        --sample-base-s0 DIR --sample-base-s1 DIR --sample-rl-s0 DIR --sample-rl-s1 DIR \
        --hold-base-s0 DIR   --hold-base-s1 DIR   --hold-rl-s0 DIR   --hold-rl-s1 DIR \
        [--halt halt_status.json] [--dose DOSE.json] [--expect-sample 2089] [--expect-hold 0] [--hold-cap 50] \
        [--n-boot 2000] [--taniteval-dir <repo>/taniteval] --out read.json

TWO SETS, NEVER POOLED: `sample` (the 2,089-token selection sample, 30 logs) and `hold` (RL-HOLD: every hold token under a cap of 50 per log,
about 3,968 tokens; `LITERALS_DECIDED_MM.md` row 3b, which replaces the draft's "5,000").  Each set is read at inference seeds 0 and 1, A1X-C
(`base`) against the RL arm (`rl`) on the same tokens and noise.  Every statistic is computed per set and per seed; the only combination across
seeds is the mean over the two seeds that clauses 2 and 3 name.  Nothing is ever pooled across the two sets.

INPUT FORMAT.  A dump is the stage-0 per-token format (`r10rl_probe.py`; `r10rl_probe_read.load_dir`): `<dir>/part_*.npz`, one row per token,
columns `token`, `log_name`, `pick` (index into the fan, the arm's own deployed pick).  ONE MINIMAL EXTENSION, the one G needs:
    `fan_terms`  float [n, K, 5]  the labeller's five sub-scores (NC, DAC, TTC, C, EP; the stage-0 order) of EVERY plan in the arm's fan
                 (K = 149 on A1X-C), scored in one call with the same metric cache.
Stage 0 scored only the pick and 20 candidates, which cannot give "the RL arm's plan at base's pick k0"; a fully scored fan does, and it also
gives the fan mean, the 10th best and the best of fan.  The pick's own score is `fan_terms[pick]` (cross-checked against `lab_moves[:, 0]` when
that column is also there).  Optional columns, used only by the metric families: `feat_plan` (the pick's plan, [8,2] flattened, ego frame,
x forward / y lateral, at the MODEL'S knot times 0.5, 1, 1.5, 2, 3, 4, 5, 6 s as the probe writes it; `families` converts it to 0.5 .. 4.0 s with
`r10rl_families.half_second_plans`; a [n, 8] `plan_times_s` column names another grid), `gt_plan` (the human plan, same shape and times; stage 0's `human` map) and `human_present`.

DEFINITIONS (each is a reading of the card; the open ones are named):
  scores    reported in POINTS (x100): NC, DAC, TTC, EP, COMFORT, PDMS; PDMS = NC x DAC x (5 TTC + 5 EP + 2 C) / 12.
  aggregates  pick | fan mean | 10th best | best of fan.  The fan mean is the mean of every score over the fan (PDMS = mean of the fan's PDMS);
            10th best / best of fan are the plans of rank 10 / 1 by PDMS (stable on ties), each carrying ITS OWN sub-scores.
  G, S      per token, in PDMS points: k0 = base's pick, k1 = the RL arm's pick.  G = RL[k0] - base[k0];  S = RL[k1] - RL[k0];
            total = RL pick - base pick, computed from the two picks directly; the residual max|G + S - total| must be < 1e-9.
  floor     the inference-seed floor of a set = |mean base pick PDMS at seed 0 - at seed 1| (draft sec. 6's F_inf), in points.  The RL arm's own is reported too.
  separated worse    log-cluster CI-hi < 0 on RL - base (higher is better for every row; for error rows the delta is base error - RL error).
  OFFLINE-PASS clauses (sec. 5):
    1  hold: pick gain >= +1.0 (mean over the two seeds) AND log CI-lo > 0 at BOTH seeds.
    2  sample: pick gain >= +1.0 (mean over the two seeds).  The seed-mean interval is reported and does not decide.
    3  per set: seed-mean pick gain >= 2 x that set's floor AND > 0 (a gain of 0 never passes, even against a floor of 0; sealed in PREREG_R10RL v2.1).
    4  NC, DAC, TTC, EP of the PICK: none separated worse, on either set, at either seed.  (The list of separated-worse rows holds every aggregate and family row.)
    5  best of fan: the mean RL - base is not below -1.0 point, on either set, at either seed.
  KEY-MISMATCH (sec. 7): on the hold set, the mean over the two seeds of G >= +1.0 and of S <= -0.5.
  ADVERSE: clause 4 or clause 5 fails, or the run-side halt rule is K4.   UNDERDOSED: the dose check fails.
  HALTED: the run halted on ANY rule other than K4 and PROBE-UNEVALUABLE -- K1, K2, K3, K5, K6, and also PACE and K3-UNARMED from `halt_check_r10`
  (sec. 4: "A stopped run ... is reported as HALTED with the rule and the value"); an unknown rule also reads HALTED, so a halted run can never fall
  through to OFFLINE-PASS or NULL (MM 2026-12-15).  A halt on PROBE-UNEVALUABLE (a broken in-run probe) reads FAIL-BUILD.
  Row 23: the fired set is the headline `rule` PLUS the `also` rules.  A FAIL-BUILD rule (PROBE-UNEVALUABLE, LABELS, FAIL-BUILD, K3-NO-LR) anywhere in it reads FAIL-BUILD
  (it outranks K4); else K4 anywhere in it reads ADVERSE (even with K1/K5/K6 beside it); else HALTED.
  Precedence (sec. 7): FAIL-BUILD, HALTED, ADVERSE, UNDERDOSED, KEY-MISMATCH, then OFFLINE-PASS (clauses 1-5 all pass) or NULL.  An earlier row that
  CANNOT BE EVALUATED (a run-side input is missing) makes the outcome NO_VERDICT with the provisional row named; it is never guessed.
  PASS needs LEVER-PASS on navtest (sec. 6), which this reader does not read: its best row is OFFLINE-PASS, with stage 3 pending.
  FAIL-BUILD: a defective input (token sets differ, non-finite scores, count or cap wrong, pick out of range) or a reader control (sec. 8 item 12)
  that misses: base against itself = exactly 0; a shuffled pairing widens the interval; G + S = total to 1e-9.

RUN-SIDE INPUTS (optional; absent = named as missing, never assumed clean):
  halt_status.json  (the trainer writes it on EVERY ending; HALT.json stays the supervisor's latch) {"halted": false, "rule": null} at a clean finish, {"halted": true, "rule", "value", "update"} at a halt; a record without the key reads as a halt.   DOSE.json  {"reward_first_tenth": x, "reward_last_tenth": y} (PDMS units 0..1;
  pass when (y - x) x 100 >= 1.0) or {"rise_points": r}.

FAMILIES (binding; ADE-style pooling is never done, each family is its own block with its n):
  THE HUMAN PLAN (LONGITUDINAL target speed, LATERAL, TACTICAL): `gt_plan` where `human_present` holds; when the probe ran without `--human-knots` (stage 2 did:
                human_present False on every token, MEASURED 2026-12-21) the dump's own `gt_future` x y (the export's human_future_poses, the family inputs), on the
                tokens with gt_future_present in both arms; each cell names its source in `human_plan` (MM 2026-12-21, report-only families, no clause reads them).
  LONGITUDINAL  target-speed error (last-segment speed of the pick vs the human plan) COMPUTED when `feat_plan` and `gt_plan` are present;
                distance keeping (headway / time gap / TTC / time gap at 2 s of the pick against the lead agent of its own corridor, per CAP-5 slice; famext, ported
                in `tanitad/eval/r10rl_families.py`) COMPUTED, REPORT-ONLY, when the dump carries the family inputs (`lead_grid`, `lead_len`, `lead_n`, `gt_future`,
                `ego_speed0`: the probe's `--full-fan --family-inputs`, read from the NAVSIM metric cache where the probe ran); UNAVAILABLE with reason and n otherwise.
  LATERAL       cross-track (end y), final heading, yaw-rate and curvature error vs the human plan, same condition.  Yaw rate and curvature are masked on
                segments where any of the three plans moves < 0.25 m in a step (the standstill-jitter lesson of RETR-2026-09-26-YAWMASK).
  TACTICAL      the manoeuvre decision of the pick vs the human plan: lateral class (end y beyond +-1.0 m = left/right, else straight) and longitudinal
                class (end x < 2.0 m = stop, else go); accuracy and the two confusion matrices.  The class thresholds (2.0 m) are sealed in PREREG_R10RL v2.1.
  STRATEGIC     NOT paused.  s3fam's S_DEC (turn-active command adherence of the pick) and S_GOAL (4 s endpoint error, signed lateral offset, route progress) against
                the logged human future, per the driving command (the nav INPUT, scored as the instrument does), COMPUTED and REPORT-ONLY when the dump carries
                `drive_cmd`, `gt_future`, `gt_future_present` (`--family-inputs`); the S_GOAL heading error is UNAVAILABLE (the dump's plan has no heading).
                UNAVAILABLE with reason and n otherwise.  Ported in `tanitad/eval/r10rl_families.py`; no clause of the card reads either cell.
Estimator: paired log-cluster bootstrap (`taniteval/adapters/navsim_ci.py`), 2,000 draws, seed 0, alpha 0.05.  It answers "would another draw of LOGS say
this?"; it does NOT answer "would another training run say this?" (needs RL-s1) nor "another inference run?" (the floor above, two seeds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STACK = os.path.dirname(_HERE)
for _p in (_HERE, _STACK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10rl_probe_read as RD  # noqa: E402  (stage-0 reader: load_dir and the taniteval path helper)
from tanitad.eval import r10rl_families as RF  # noqa: E402  (STRATEGIC and distance keeping: the s3fam / famext instruments, ported)

SCHEMA = "r10rl-read/1"
N_BOOT = 2000
BOOT_SEED = 0
ALPHA = 0.05
SETS = ("sample", "hold")
SEEDS = (0, 1)
SCORES = ("NC", "DAC", "TTC", "EP", "COMFORT", "PDMS")
AGGS = ("pick", "fan_mean", "tenth_best", "best_of_fan")
GAIN_BAR = 1.0                  # clauses 1, 2 (points)
FLOOR_MULT = 2.0                # clause 3
BEST_DROP = 1.0                 # clause 5 (points)
KM_G, KM_S = 1.0, -0.5          # KEY-MISMATCH
IDENTITY_TOL = 1e-9
DOSE_BAR = 1.0                  # points of training reward
HOLD_CAP = 50
EXPECT_K = 149                  # plans per fan on the real read (A1X-C's anchor count); the CLI checks it, library calls only when asked
DT = 0.5                        # s between knots of a plan
HALT_RULES = ("K1", "K2", "K3", "K3-UNARMED", "K5", "K6", "PACE")   # the known HALTED rules; any other non-K4 rule also reads HALTED
ADVERSE_HALT_RULE = "K4"
FAIL_BUILD_HALT_RULES = ("PROBE-UNEVALUABLE", "LABELS", "FAIL-BUILD", "K3-NO-LR")   # LITERALS rows 19, 24: a missing-label stop, a stale fan or K3 without its lr record is a build/data defect
LAT_DEADBAND_M = 1.0
STOP_END_X_M = 2.0
MOVE_MASK_M = 0.25
NO = "NO_VERDICT"
ROWS = ("FAIL-BUILD", "HALTED", "ADVERSE", "UNDERDOSED", "KEY-MISMATCH", "OFFLINE-PASS", "NULL")
NEXT = {
    "FAIL-BUILD": "fix, relaunch. Not a result",
    "HALTED": "KL weight x5, restart from A1X-C",     # the default for K1/K2/K3 (and the label of the row); `next_arm` picks by rule (row 20)
    "ADVERSE": "rows to the PI. Next: a veto-only arm, a quarter epoch (H-RL-VETO-1)",
    "UNDERDOSED": "one arm with G = 8 and lr 1e-4",
    "KEY-MISMATCH": "retrain the selector on the new fan (DDv2 stage II). Before that, at zero cost: rank with the gen copy's own confidence",
    "OFFLINE-PASS": "stage 3 (navtest, 12,146 tokens, both seeds, A1X-C re-read on the same backend); PASS needs LEVER-PASS there",
    "NULL": "if train reward rose but held-out did not: train the selector too (gen + rank) -- an architecture change, a NAMED BLOCKER pending the PI's go, not an arm the MM may start. If held-out was still rising at the end: one more epoch",
}


# LITERALS row 20: the next arm of a HALTED run is chosen by the rule that stopped it; a stronger KL cannot fix a pace stop or a dead gradient.
NEXT_HALTED = {
    "K1": "KL weight x5, restart from A1X-C",
    "K2": "KL weight x5, restart from A1X-C",
    "K3": "KL weight x5, restart from A1X-C",
    "K5": "KL weight x5, restart from A1X-C",       # row 23: the probe's pick score separated worse; one lever, the designed regulariser toward A1X-C
    "K6": "KL weight x5, restart from A1X-C",       # row 23: fan collapse
    "PACE": "cost: drop the discarded supervised loss compute from the forward, then the PI's cost decision",
    "K3-UNARMED": "gradient reachability check of gen (no drift at all: the gradient may not reach it)",
}


def next_arm(row: str, halt: dict | None = None) -> str:
    """The `next` text of an outcome row.  Only HALTED depends on the rule; an unknown rule gets a fail-closed generic text naming it."""
    if row != "HALTED":
        return NEXT[row]
    rule = None if halt is None else halt.get("rule")
    if rule in NEXT_HALTED:
        return NEXT_HALTED[rule]
    return f"halt rule {rule!r} has no pre-registered next arm: do not restart; the MM reads the halt record and decides (fail closed)"


# ------------------------------------------------------------------------------------------------ scores
def pdms_np(t) -> np.ndarray:
    """NAVSIM v1.1 PDMS over the last axis (nc, dac, ttc, c, ep); the same formula as `ddv2_refcv10.pdms_from_terms` (pinned by a test)."""
    t = np.asarray(t, np.float64)
    return t[..., 0] * t[..., 1] * (5.0 * t[..., 2] + 5.0 * t[..., 4] + 2.0 * t[..., 3]) / 12.0


def to_scores(t) -> np.ndarray:
    """[..., 5] (nc, dac, ttc, c, ep) -> [..., 6] in SCORES order, in points."""
    t = np.asarray(t, np.float64)
    return np.stack([t[..., 0], t[..., 1], t[..., 2], t[..., 4], t[..., 3], pdms_np(t)], -1) * 100.0


def per_token_aggs(terms: np.ndarray, pick: np.ndarray) -> dict:
    """terms [n, K, 5], pick [n] -> {agg: [n, 6] points}."""
    n, k, _ = terms.shape
    ar = np.arange(n)
    sc = to_scores(terms)                                          # [n, K, 6]
    order = np.argsort(-sc[..., 5], axis=1, kind="stable")        # best first
    out = {"pick": sc[ar, pick], "fan_mean": sc.mean(1), "best_of_fan": sc[ar, order[:, 0]]}
    out["tenth_best"] = sc[ar, order[:, 9]] if k >= 10 else np.full((n, 6), np.nan)
    return out


def pick_rank(pd: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """1 + the number of plans strictly better than the pick (1 = the pick is the best of its fan)."""
    ar = np.arange(len(pick))
    return 1 + (pd > pd[ar, pick][:, None] + 1e-12).sum(1)


# ------------------------------------------------------------------------------------------------ estimator
def paired(a, b, clusters, *, n_boot: int = N_BOOT, taniteval_dir=None) -> dict:
    """Paired log-cluster bootstrap of mean(a) - mean(b); a and b are ALREADY in the unit to report (points).  A refusal stays a refusal."""
    nc = RD._ci(taniteval_dir)
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    r = nc.paired_log_cluster_bootstrap(a, b, [str(c) for c in clusters], aggregation=nc.AGG_SINGLE_STAGE, n_boot=n_boot, seed=BOOT_SEED, alpha=ALPHA)
    if r.get("status") != "OK":
        return {"status": "UNAVAILABLE", "reason": str(r.get("reason") or r.get("why") or r)[:300], "n_units": int(a.size)}
    lo, hi = float(r["lo"]), float(r["hi"])
    return {"status": "OK", "delta": float(r["delta"]), "lo": lo, "hi": hi, "width": hi - lo, "n_clusters": int(r["n_clusters"]), "n_units": int(r["n_units"]),
            "separated_better": bool(lo > 0.0), "separated_worse": bool(hi < 0.0), "n_boot": n_boot, "seed": BOOT_SEED, "alpha": ALPHA}


# ------------------------------------------------------------------------------------------------ one cell (set x seed)
def gs_terms(rl_pd: np.ndarray, base_pd: np.ndarray, k0: np.ndarray, k1: np.ndarray, rl_pick_pd: np.ndarray, base_pick_pd: np.ndarray) -> dict:
    """G, S, total per token (points).  k0 = base's pick, k1 = the RL arm's pick."""
    ar = np.arange(len(k0))
    g = rl_pd[ar, k0] - base_pd[ar, k0]                            # the generator term: the NEW plan at the OLD pick minus the old plan there
    s = rl_pd[ar, k1] - rl_pd[ar, k0]                              # the switch term: the NEW pick minus the NEW plan at the old pick
    total = rl_pick_pd - base_pick_pd
    return {"G": g, "S": s, "total": total, "residual": float(np.max(np.abs(g + s - total))) if len(g) else 0.0}


HUMAN_SRC_KNOTS = "gt_plan: the probe's --human-knots map"
HUMAN_SRC_FUTURE = ("gt_future: the dump's logged human future (the export's human_future_poses, x y of [8, 3], ego rear-axle frame, 0.5 s knots; the frame check "
                    "compares it with the NAVSIM log), on the tokens where gt_future_present holds in both arms")


def human_plan_from_future(base: dict, rl: dict, n: int) -> tuple:
    """-> (plan [n, 16], mask [n], None) from the dump's `gt_future`, or (None, None, why).  The two arms read the same scenes, so their gt_future must agree."""
    gb, pb, gr, pr = base.get("gt_future"), base.get("gt_future_present"), rl.get("gt_future"), rl.get("gt_future_present")
    if gb is None or gr is None or pb is None or pr is None:
        return None, None, "the dump has no gt_future / gt_future_present (dump with --full-fan --family-inputs)"
    gb, gr = np.asarray(gb, np.float64), np.asarray(gr, np.float64)
    if gb.shape != gr.shape or gb.ndim != 3 or gb.shape[0] != n or gb.shape[2] < 2:
        return None, None, f"gt_future shapes {gb.shape} / {gr.shape}, need [{n}, T, >=2]"
    m = np.asarray(pb, bool) & np.asarray(pr, bool)
    if not m.any():
        return None, None, "gt_future_present is False on every token"
    if not np.isfinite(gb[m, :, :2]).all() or float(np.max(np.abs(gb[m, :, :2] - gr[m, :, :2]))) > 1e-4:
        return None, None, "the two arms' gt_future differ or are not finite (not the same scenes)"
    return gb[:, :, :2].reshape(n, -1), m, None


def _plan(x, name):
    x = np.asarray(x, np.float64)
    return x.reshape(len(x), -1, 2)


def _wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def _kin(p: np.ndarray) -> dict:
    """p [n, T, 2] knots from an implicit origin -> end point, last-segment speed, headings, yaw rates, curvature, step lengths."""
    q = np.concatenate([np.zeros((len(p), 1, 2)), p], 1)
    d = np.diff(q, axis=1)
    ds = np.hypot(d[..., 0], d[..., 1])
    th = np.arctan2(d[..., 1], d[..., 0])
    om = _wrap(np.diff(th, axis=1)) / DT                           # [n, T-1]
    kap = _wrap(np.diff(th, axis=1)) / np.maximum(ds[:, 1:], 1e-6)
    return {"end": p[:, -1], "v_end": ds[:, -1] / DT, "th_end": th[:, -1], "om": om, "kap": kap, "ds": ds}


def _family_cell(fn, base: dict, rl: dict, clusters, pf, taniteval_dir) -> dict:
    """A ported-instrument cell, never a crash: an instrument that cannot run (labeller import, malformed plan) reads UNAVAILABLE with the reason."""
    try:
        return fn(base, rl, clusters, pf, taniteval_dir)
    except Exception as e:  # noqa: BLE001
        return {"status": "UNAVAILABLE", "n": int(len(clusters)), "reason": f"{type(e).__name__}: {str(e)[:300]}"}


def families(base: dict, rl: dict, clusters, n_boot: int, taniteval_dir=None) -> dict:
    """The four binding families for one cell.  Each is COMPUTED or UNAVAILABLE with its reason and n; none is dropped."""
    n = int(len(clusters))
    base, rl = RF.half_second_plans(base), RF.half_second_plans(rl)      # the dump's plans are the model's knots (last one at 6 s); every cell below is defined on 0.5 .. 4.0 s
    pf = lambda a, b, c: paired(a, b, c, n_boot=n_boot, taniteval_dir=taniteval_dir)      # noqa: E731  (the reader's own estimator, injected into the ported instruments)
    strat = _family_cell(RF.strategic_cell, base, rl, clusters, pf, taniteval_dir)
    dk = _family_cell(RF.distance_keeping_cell, base, rl, clusters, pf, taniteval_dir)
    out = {"STRATEGIC": strat}
    gt = base.get("gt_plan") if base.get("gt_plan") is not None else rl.get("gt_plan")
    need = [c for c in ("feat_plan",) if base.get(c) is None or rl.get(c) is None]
    why, mask, src_note = None, None, HUMAN_SRC_KNOTS
    if need:
        why = "the dump has no feat_plan (the pick's plan) in both arms"
    if not why and gt is not None:
        mask = np.ones(n, bool)
        for src in (base, rl):
            if src.get("human_present") is not None:
                mask &= np.asarray(src["human_present"], bool)
    if not why and (gt is None or not mask.any()):               # MM 2026-12-21: no --human-knots map -> the dump's own logged future, when it has one
        fut, fmask, fwhy = human_plan_from_future(base, rl, n)
        if fut is not None:
            gt, mask, src_note = fut, fmask, HUMAN_SRC_FUTURE
        elif gt is None:
            why = f"the dump has no gt_plan (the human plan geometry) so no accuracy against an executed plan can be computed; gt_future: {fwhy}"
        else:                                                     # MM 2026-12-15: no token has a human plan -> UNAVAILABLE, never a crash
            why = f"no token in this cell has a human plan (human_present is False on all), so no accuracy against an executed plan can be computed; gt_future: {fwhy}"
    if why:
        for fam in ("LONGITUDINAL", "LATERAL", "TACTICAL"):
            out[fam] = {"status": "UNAVAILABLE", "n": n, "reason": why}
        out["LONGITUDINAL"]["distance_keeping"] = dk
        return out
    pb, pr, pg =(_plan(x[mask] if x is not None else None, "p") for x in (base["feat_plan"], rl["feat_plan"], gt))
    cl = np.asarray(clusters)[mask]
    nm = int(mask.sum())
    kb, kr, kg = _kin(pb), _kin(pr), _kin(pg)

    def row(err_base, err_rl, unit):
        r = paired(err_base, err_rl, cl, n_boot=n_boot, taniteval_dir=taniteval_dir)      # delta > 0: the RL arm's error is smaller
        r.update({"unit": unit, "base_mean_error": float(np.nanmean(err_base)), "rl_mean_error": float(np.nanmean(err_rl))})
        return r

    ok = ~((kb["ds"][:, 1:] < MOVE_MASK_M) | (kr["ds"][:, 1:] < MOVE_MASK_M) | (kg["ds"][:, 1:] < MOVE_MASK_M))

    def masked_mean(err):
        e = np.where(ok, err, np.nan)
        cnt = ok.sum(1)
        res = np.where(cnt > 0, np.nansum(e, 1) / np.maximum(cnt, 1), np.nan)
        return res

    lon = {"target_speed_error": row(np.abs(kb["v_end"] - kg["v_end"]), np.abs(kr["v_end"] - kg["v_end"]), "m/s")}
    lat = {"cross_track_error": row(np.abs(kb["end"][:, 1] - kg["end"][:, 1]), np.abs(kr["end"][:, 1] - kg["end"][:, 1]), "m"),
           "heading_error": row(np.degrees(np.abs(_wrap(kb["th_end"] - kg["th_end"]))), np.degrees(np.abs(_wrap(kr["th_end"] - kg["th_end"]))), "deg"),
           "yaw_rate_error": row(masked_mean(np.abs(kb["om"] - kg["om"])), masked_mean(np.abs(kr["om"] - kg["om"])), "rad/s"),
           "curvature_error": row(masked_mean(np.abs(kb["kap"] - kg["kap"])), masked_mean(np.abs(kr["kap"] - kg["kap"])), "1/m")}

    def lat_cls(k):
        y = k["end"][:, 1]
        return np.where(y > LAT_DEADBAND_M, 2, np.where(y < -LAT_DEADBAND_M, 0, 1))

    def lon_cls(k):
        return (k["end"][:, 0] >= STOP_END_X_M).astype(int)

    def conf(c_sel, c_exe, m):
        mat = np.zeros((m, m), int)
        for s, e in zip(c_sel, c_exe):
            mat[e, s] += 1                                         # rows: executed (human), columns: selected
        return mat.tolist()

    tac = {}
    for name, f, m in (("lateral_decision", lat_cls, 3), ("longitudinal_decision", lon_cls, 2)):
        ce = f(kg)
        hb, hr = (f(kb) == ce).astype(np.float64) * 100.0, (f(kr) == ce).astype(np.float64) * 100.0
        r = paired(hr, hb, cl, n_boot=n_boot, taniteval_dir=taniteval_dir)                # accuracy gain in points, RL - base
        r.update({"unit": "points of accuracy", "base_accuracy": float(hb.mean()), "rl_accuracy": float(hr.mean()),
                  "confusion_rows_executed_cols_selected": {"base": conf(f(kb), ce, m), "rl": conf(f(kr), ce, m)}})
        tac[name] = r
    out["LONGITUDINAL"] = {"status": "COMPUTED" if dk.get("status") == "COMPUTED" else "PARTIAL", "n": nm, "metrics": lon,
                           "distance_keeping": dk,
                           "note": "delta > 0 means the RL arm's error is smaller"}
    out["LATERAL"] = {"status": "COMPUTED", "n": nm, "metrics": lat, "note": "delta > 0 means the RL arm's error is smaller; yaw rate and curvature masked on segments < 0.25 m"}
    out["TACTICAL"] = {"status": "COMPUTED", "n": nm, "metrics": tac, "note": "delta > 0 means the RL arm's pick matches the executed manoeuvre more often; thresholds are sealed in PREREG_R10RL v2.1"}
    for fam in ("LONGITUDINAL", "LATERAL", "TACTICAL"):
        out[fam]["human_plan"] = src_note
    return out


def read_cell(base: dict, rl: dict, n_boot: int = N_BOOT, taniteval_dir=None) -> dict:
    """base, rl: aligned rows (same tokens, same order).  Everything for one set at one inference seed."""
    cl = [str(c) for c in base["log_name"]]
    kb, kr = np.asarray(base["pick"], np.int64), np.asarray(rl["pick"], np.int64)
    tb, tr = np.asarray(base["fan_terms"], np.float64), np.asarray(rl["fan_terms"], np.float64)
    ab, ar_ = per_token_aggs(tb, kb), per_token_aggs(tr, kr)
    cell = {"n_tokens": int(len(cl)), "n_logs": len(set(cl)), "arms": {}, "paired": {}}
    for name, a in (("base", ab), ("rl", ar_)):
        cell["arms"][name] = {g: {s: float(np.nanmean(a[g][:, i])) for i, s in enumerate(SCORES)} for g in AGGS}
    for g in AGGS:
        cell["paired"][g] = {}
        for i, s in enumerate(SCORES):
            if g == "tenth_best" and tb.shape[1] < 10:
                cell["paired"][g][s] = {"status": "UNAVAILABLE", "reason": f"fan has {tb.shape[1]} < 10 plans"}
                continue
            cell["paired"][g][s] = paired(ar_[g][:, i], ab[g][:, i], cl, n_boot=n_boot, taniteval_dir=taniteval_dir)
    pdb, pdr = pdms_np(tb) * 100.0, pdms_np(tr) * 100.0
    gs = gs_terms(pdr, pdb, kb, kr, ar_["pick"][:, 5], ab["pick"][:, 5])
    ar = np.arange(len(kb))
    rl_k0, base_k0 = pdr[ar, kb], pdb[ar, kb]
    cell["GS"] = {"G": paired(rl_k0, base_k0, cl, n_boot=n_boot, taniteval_dir=taniteval_dir),
                  "S": paired(pdr[ar, kr], rl_k0, cl, n_boot=n_boot, taniteval_dir=taniteval_dir),
                  "total": cell["paired"]["pick"]["PDMS"], "G_mean": float(gs["G"].mean()), "S_mean": float(gs["S"].mean()),
                  "total_mean": float(gs["total"].mean()), "identity_residual": gs["residual"], "identity_tol": IDENTITY_TOL,
                  "identity_ok": bool(gs["residual"] < IDENTITY_TOL), "switch_rate": float((kb != kr).mean()),
                  "pick_rank": {"base": float(pick_rank(pdb, kb).mean()), "rl": float(pick_rank(pdr, kr).mean())},
                  "best_minus_pick": {"base": float((ab["best_of_fan"][:, 5] - ab["pick"][:, 5]).mean()), "rl": float((ar_["best_of_fan"][:, 5] - ar_["pick"][:, 5]).mean())}}
    cell["_arrays"] = {"pick_pdms_base": ab["pick"][:, 5], "pick_pdms_rl": ar_["pick"][:, 5], "G": gs["G"], "S": gs["S"]}
    cell["families"] = families(base, rl, cl, n_boot, taniteval_dir)
    return cell


def cell_controls(base: dict, rl: dict, n_boot: int = N_BOOT, taniteval_dir=None) -> dict:
    """Sec. 8 item 12 on this cell's own data: base read against itself = exactly 0; a shuffled pairing widens the interval; G + S = total to 1e-9."""
    cl = [str(c) for c in base["log_name"]]
    kb, kr = np.asarray(base["pick"], np.int64), np.asarray(rl["pick"], np.int64)
    tb, tr = np.asarray(base["fan_terms"], np.float64), np.asarray(rl["fan_terms"], np.float64)
    pdb, pdr = pdms_np(tb) * 100.0, pdms_np(tr) * 100.0
    ar = np.arange(len(kb))
    pb, pr = pdb[ar, kb], pdr[ar, kr]
    # (a) the base against itself: the same fan, the same pick
    gs0 = gs_terms(pdb, pdb, kb, kb, pb, pb)
    self_p = paired(pb, pb, cl, n_boot=n_boot, taniteval_dir=taniteval_dir)
    self_ok = bool(self_p.get("status") == "OK" and self_p["delta"] == 0.0 and self_p["lo"] == 0.0 and self_p["hi"] == 0.0
                   and float(gs0["G"].mean()) == 0.0 and float(gs0["S"].mean()) == 0.0 and gs0["residual"] == 0.0)
    # (b) the pairing shuffled across tokens must give a wider interval than the true pairing
    perm = np.random.default_rng(0).permutation(len(pb))
    true_p = paired(pr, pb, cl, n_boot=n_boot, taniteval_dir=taniteval_dir)
    shuf_p = paired(pr[perm], pb, cl, n_boot=n_boot, taniteval_dir=taniteval_dir)
    if true_p.get("status") == "OK" and shuf_p.get("status") == "OK":
        widen = {"status": "OK", "true_width": true_p["width"], "shuffled_width": shuf_p["width"], "ok": bool(shuf_p["width"] > true_p["width"])}
    else:
        widen = {"status": "UNAVAILABLE", "ok": None, "reason": "the interval was refused"}
    gs1 = gs_terms(pdr, pdb, kb, kr, pr, pb)
    return {"self_read_zero": {"ok": self_ok, "delta": self_p.get("delta"), "lo": self_p.get("lo"), "hi": self_p.get("hi")},
            "shuffled_pairing_widens": widen, "identity": {"ok": bool(gs1["residual"] < IDENTITY_TOL), "residual": gs1["residual"]}}


# ------------------------------------------------------------------------------------------------ inputs
def assemble(dumps: dict, expect: dict, hold_cap: int) -> dict:
    """dumps[(set, arm, seed)] -> rows | None.  -> {set: aligned cells' rows}, plus `missing` (no verdict) and `defects` (FAIL-BUILD)."""
    missing, defects, ready, info = [], [], {}, {}
    for st in SETS:
        cells = {}
        ok = True
        for seed in SEEDS:
            pair = {}
            for arm in ("base", "rl"):
                rows = dumps.get((st, arm, seed))
                tag = f"{st}/{arm}/seed{seed}"
                if rows is None:
                    missing.append(f"{tag}: no dump")
                    ok = False
                    continue
                lack = [c for c in ("token", "log_name", "pick", "fan_terms") if c not in rows]
                if lack:
                    missing.append(f"{tag}: columns {lack} absent" + (" (fan_terms is the stage-2 extension: the labeller's 5 sub-scores of every fan plan)" if "fan_terms" in lack else ""))
                    ok = False
                    continue
                pair[arm] = rows
            if len(pair) == 2:
                cells[seed] = pair
        if not ok:
            continue
        bad = []
        for seed in SEEDS:
            b, r = cells[seed]["base"], cells[seed]["rl"]
            tb, tr = [str(t) for t in b["token"]], [str(t) for t in r["token"]]
            if set(tb) != set(tr):
                bad.append(f"{st}/seed{seed}: base and rl hold different tokens")
        t0 = {str(t) for t in cells[0]["base"]["token"]}
        t1 = {str(t) for t in cells[1]["base"]["token"]}
        if t0 != t1:
            bad.append(f"{st}: the two seeds hold different tokens")
        if expect.get(st) and len(t0) != expect[st]:
            bad.append(f"{st}: {len(t0)} tokens, expected {expect[st]}")
        if bad:
            defects += bad
            continue
        order = sorted(t0)
        for seed in SEEDS:
            for arm in ("base", "rl"):
                rows = cells[seed][arm]
                idx = {str(t): i for i, t in enumerate(rows["token"])}
                sel = np.array([idx[t] for t in order])
                al = {k: v[sel] for k, v in rows.items() if hasattr(v, "__len__") and len(v) == len(rows["token"])}
                ft = np.asarray(al["fan_terms"], np.float64)
                if ft.ndim != 3 or ft.shape[2] != 5:
                    defects.append(f"{st}/{arm}/seed{seed}: fan_terms has shape {ft.shape}, expected [n, K, 5]")
                    continue
                if not np.isfinite(ft).all():
                    defects.append(f"{st}/{arm}/seed{seed}: non-finite fan_terms")
                    continue
                if expect.get("k") and ft.shape[1] != expect["k"]:
                    defects.append(f"{st}/{arm}/seed{seed}: the fan has {ft.shape[1]} plans, expected {expect['k']} (--expect-k)")
                    continue
                pk = np.asarray(al["pick"])
                if pk.min() < 0 or pk.max() >= ft.shape[1]:
                    defects.append(f"{st}/{arm}/seed{seed}: pick outside the fan of {ft.shape[1]}")
                    continue
                if "lab_moves" in al:
                    lm = pdms_np(np.asarray(al["lab_moves"])[:, 0])
                    if np.abs(lm - pdms_np(ft[np.arange(len(pk)), pk])).max() > 1e-5:
                        defects.append(f"{st}/{arm}/seed{seed}: lab_moves[:, 0] is not the score of fan_terms[pick]")
                        continue
                cells[seed][arm] = al
        if any(cells[s]["base"]["fan_terms"].shape != cells[s]["rl"]["fan_terms"].shape for s in SEEDS if isinstance(cells[s]["base"], dict) and isinstance(cells[s]["rl"], dict)
               and "fan_terms" in cells[s]["base"] and "fan_terms" in cells[s]["rl"]):
            defects.append(f"{st}: base and rl fans differ in size")
        logs = [str(l) for l in cells[0]["base"]["log_name"]] if "fan_terms" in cells[0]["base"] else []
        counts = {}
        for l in logs:
            counts[l] = counts.get(l, 0) + 1
        info[st] = {"n_tokens": len(order), "n_logs": len(counts), "max_tokens_per_log": max(counts.values()) if counts else 0, "tokens_sha256": hashlib.sha256("\n".join(order).encode()).hexdigest()}
        if st == "hold" and hold_cap and counts and max(counts.values()) > hold_cap:
            defects.append(f"hold: a log holds {max(counts.values())} tokens, above the cap of {hold_cap}")
        if not any(d.startswith(st) for d in defects):
            ready[st] = cells
    if len(info) == 2:
        info["token_overlap_between_sets"] = len(set(info_tokens(dumps, "sample")) & set(info_tokens(dumps, "hold")))
    return {"ready": ready, "missing": missing, "defects": defects, "info": info}


def info_tokens(dumps, st):
    r = dumps.get((st, "base", 0))
    return [str(t) for t in r["token"]] if r is not None else []


# ------------------------------------------------------------------------------------------------ the five clauses
def seed_mean_pick(cells: dict, n_boot: int, taniteval_dir=None) -> dict:
    a = (cells[0]["_arrays"]["pick_pdms_rl"] + cells[1]["_arrays"]["pick_pdms_rl"]) / 2.0
    b = (cells[0]["_arrays"]["pick_pdms_base"] + cells[1]["_arrays"]["pick_pdms_base"]) / 2.0
    return paired(a, b, cells["clusters"], n_boot=n_boot, taniteval_dir=taniteval_dir)


def floors(cells: dict) -> dict:
    f = {}
    for arm in ("base", "rl"):
        m = [cells[s]["arms"][arm]["pick"]["PDMS"] for s in SEEDS]
        f[arm] = abs(m[0] - m[1])
    return {"floor_points": f["base"], "rl_floor_points": f["rl"], "definition": "|mean base pick PDMS at seed 0 - at seed 1|, points"}


def clauses(res: dict) -> dict:
    """OFFLINE-PASS clauses 1-5 from the finished per-set read.  A clause whose input is unavailable is `pass: None`."""
    out = {}

    def gain(st, s):
        c = res["sets"][st]["seeds"][s]["paired"]["pick"]["PDMS"]
        return c if c.get("status") == "OK" else None

    def seed_mean_gain(st):
        v = [gain(st, s) for s in SEEDS]
        return None if any(x is None for x in v) else float(np.mean([x["delta"] for x in v]))

    if "hold" in res["sets"]:
        g = [gain("hold", s) for s in SEEDS]
        if any(x is None for x in g):
            out["1"] = {"pass": None, "why": "a hold interval was refused"}
        else:
            mean = float(np.mean([x["delta"] for x in g]))
            out["1"] = {"value": {"mean_gain": mean, "lo_seed0": g[0]["lo"], "lo_seed1": g[1]["lo"]}, "bar": f"mean >= {GAIN_BAR} and CI-lo > 0 at both seeds",
                        "pass": bool(mean >= GAIN_BAR and g[0]["lo"] > 0 and g[1]["lo"] > 0)}
    else:
        out["1"] = {"pass": None, "why": "the hold set is not readable"}
    if "sample" in res["sets"]:
        m = seed_mean_gain("sample")
        sm = res["sets"]["sample"]["seed_mean"]
        out["2"] = {"pass": None, "why": "a sample interval was refused"} if m is None else {
            "value": {"mean_gain": m, "seed_mean_ci": {k: sm.get(k) for k in ("delta", "lo", "hi")}}, "bar": f"mean >= {GAIN_BAR}; the interval is reported, it does not decide", "pass": bool(m >= GAIN_BAR)}
    else:
        out["2"] = {"pass": None, "why": "the sample set is not readable"}
    per, unk = {}, False
    for st in SETS:
        if st not in res["sets"]:
            unk = True
            continue
        m = seed_mean_gain(st)
        fl = res["sets"][st]["floor"]["floor_points"]
        if m is None:
            unk = True
            continue
        per[st] = {"mean_gain": m, "floor": fl, "bar": FLOOR_MULT * fl, "pass": bool(m >= FLOOR_MULT * fl and m > 0.0)}
    out["3"] = {"value": per, "pass": None if unk else all(v["pass"] for v in per.values()), **({"why": "a set is unreadable"} if unk else {})}
    rows4, unk4 = [], False
    for st in SETS:
        for s in SEEDS:
            if st not in res["sets"]:
                unk4 = True
                continue
            for sc in ("NC", "DAC", "TTC", "EP"):
                r = res["sets"][st]["seeds"][s]["paired"]["pick"][sc]
                if r.get("status") != "OK":
                    unk4 = True
                elif r["separated_worse"]:
                    rows4.append({"set": st, "seed": s, "score": sc, "delta": r["delta"], "hi": r["hi"]})
    out["4"] = {"value": {"separated_worse": rows4}, "pass": False if rows4 else (None if unk4 else True)}
    rows5, unk5 = [], False
    for st in SETS:
        for s in SEEDS:
            if st not in res["sets"]:
                unk5 = True
                continue
            r = res["sets"][st]["seeds"][s]["paired"]["best_of_fan"]["PDMS"]
            if r.get("status") != "OK":
                unk5 = True
            elif r["delta"] < -BEST_DROP:
                rows5.append({"set": st, "seed": s, "delta": r["delta"]})
    out["5"] = {"value": {"lower_by_more_than_bar": rows5}, "bar": f"RL - base best of fan >= -{BEST_DROP}", "pass": False if rows5 else (None if unk5 else True)}
    return out


def key_mismatch(res: dict) -> dict:
    if "hold" not in res["sets"]:
        return {"holds": None, "why": "the hold set is not readable"}
    gs = [res["sets"]["hold"]["seeds"][s]["GS"] for s in SEEDS]
    g, s_ = float(np.mean([x["G_mean"] for x in gs])), float(np.mean([x["S_mean"] for x in gs]))
    return {"holds": bool(g >= KM_G and s_ <= KM_S), "G_mean": g, "S_mean": s_, "bar": f"G >= {KM_G} and S <= {KM_S}, hold set, mean over the two seeds",
            "per_seed": [{"G": x["G_mean"], "S": x["S_mean"]} for x in gs]}


def separated_worse_rows(res: dict) -> list:
    """Every separated-worse row of the read, every aggregate, every score, every family metric: none is dropped."""
    rows = []
    for st, sv in res["sets"].items():
        for s, c in sv["seeds"].items():
            for g, d in c["paired"].items():
                for sc, r in d.items():
                    if r.get("status") == "OK" and r["separated_worse"]:
                        rows.append({"set": st, "seed": s, "kind": "score", "aggregate": g, "score": sc, "delta": r["delta"], "lo": r["lo"], "hi": r["hi"]})
            for k in ("G", "S"):
                r = c["GS"][k]
                if r.get("status") == "OK" and r["separated_worse"]:
                    rows.append({"set": st, "seed": s, "kind": "term", "aggregate": k, "score": "PDMS", "delta": r["delta"], "lo": r["lo"], "hi": r["hi"]})
            for fam, fv in c["families"].items():
                for name, r in (fv.get("metrics") or {}).items():
                    if r.get("status") == "OK" and r["separated_worse"]:
                        rows.append({"set": st, "seed": s, "kind": "family", "aggregate": fam, "score": name, "delta": r["delta"], "lo": r["lo"], "hi": r["hi"]})
    return rows


# ------------------------------------------------------------------------------------------------ the outcome row
def parse_halt(h):
    """None = input missing.  -> {'halted': bool, 'rule': str|None}"""
    if h is None:
        return None
    # MM 2026-12-16: fail closed. The trainer writes HALT.json only on a stop, so a record WITHOUT the key is a halt; only an explicit
    # {"halted": false} is a clean run (refcv10_rl_train.write_halt once wrote no "halted" key and this line read that as False).
    also = [a.get("rule") if isinstance(a, dict) else a for a in (h.get("also") or [])]      # LITERALS row 23: the other rules that fired at the same update
    return {"halted": bool(h["halted"]) if "halted" in h else True, "rule": h.get("rule"), "value": h.get("value"), "also": also}


def fired_rules(halt: dict | None) -> list:
    """Every rule of a halt record: the headline `rule` first, then the `also` rules (empty for a clean run or a missing record)."""
    if halt is None or not halt["halted"]:
        return []
    return [halt["rule"]] + list(halt.get("also") or [])


def parse_dose(d):
    if d is None:
        return None
    if "rise_points" in d:
        r = float(d["rise_points"])
    elif "reward_first_tenth" in d and "reward_last_tenth" in d:
        r = (float(d["reward_last_tenth"]) - float(d["reward_first_tenth"])) * 100.0
    else:
        return {"rise_points": None, "pass": None}
    return {"rise_points": r, "pass": bool(r >= DOSE_BAR)}


def outcome(problems: list, missing: list, cl: dict, km: dict, halt: dict | None, dose: dict | None) -> dict:
    """Sec. 7's rows in the stated precedence, tri-state: an earlier row that cannot be evaluated blocks a later verdict (NO_VERDICT, row named)."""
    cp = {k: v["pass"] for k, v in cl.items()}
    guard = [cp.get("4"), cp.get("5")]
    conds = {}
    fired = fired_rules(halt)
    # LITERALS row 23 order: a FAIL-BUILD rule ANYWHERE in the fired set reads FAIL-BUILD (a build defect makes every other reading untrustworthy);
    # then K4 ANYWHERE in the set reads ADVERSE (the probe's own two separated-worse reads, whatever else fired with it); then HALTED
    probe_broken = any(r in FAIL_BUILD_HALT_RULES for r in fired)
    k4_fired = ADVERSE_HALT_RULE in fired
    conds["FAIL-BUILD"] = True if (problems or probe_broken) else False
    if halt is None:
        conds["HALTED"] = None
    else:
        # fail closed: every stop that is not K4 (ADVERSE) or a broken probe (FAIL-BUILD) is HALTED, known rule or not
        conds["HALTED"] = bool(halt["halted"] and not k4_fired and not probe_broken)
    if k4_fired:
        conds["ADVERSE"] = True      # LITERALS row 21: K4 is two consecutive separated-worse probes on the EMA weights; it reads ADVERSE on the halt alone
    elif any(g is False for g in guard):
        conds["ADVERSE"] = True
    elif any(g is None for g in guard):
        conds["ADVERSE"] = None
    elif halt is None:
        conds["ADVERSE"] = None
    else:
        conds["ADVERSE"] = False
    if dose is None or dose["pass"] is None:
        conds["UNDERDOSED"] = None
    else:
        conds["UNDERDOSED"] = bool(not dose["pass"])
    conds["KEY-MISMATCH"] = km.get("holds")
    needed = [m for m, v in (("halt_status.json", halt), ("DOSE.json", dose)) if v is None]
    if missing:
        base_info = {"missing_dumps": missing}
    else:
        base_info = {}
    blocked_by = None
    for row in ROWS[:5]:
        v = conds[row]
        if v is True:
            if blocked_by:
                return {"row": NO, "provisional_row": row, "blocked_by_unknown": blocked_by, "missing_run_side_inputs": needed, "why": f"{row} applies, but {blocked_by} (higher precedence) cannot be evaluated", **base_info}
            return {"row": row, "next": next_arm(row, halt), "conditions": conds, "missing_run_side_inputs": needed, **base_info}
        if v is None and blocked_by is None:
            blocked_by = row
    if missing:
        return {"row": NO, "why": "a dump is missing, so the clauses cannot be read", "missing_run_side_inputs": needed, **base_info}
    allp = [cp.get(k) for k in ("1", "2", "3", "4", "5")]
    if any(p is None for p in allp):
        return {"row": NO, "why": "a clause could not be evaluated (an interval was refused)", "conditions": conds, "missing_run_side_inputs": needed}
    final = "OFFLINE-PASS" if all(allp) else "NULL"
    if blocked_by:
        return {"row": NO, "provisional_row": final, "blocked_by_unknown": blocked_by, "missing_run_side_inputs": needed,
                "why": f"{blocked_by} cannot be evaluated without {', '.join(needed) or 'its input'}; if it is clean the row is {final}"}
    return {"row": final, "next": NEXT[final], "conditions": conds, "missing_run_side_inputs": needed, "stage3_pending": final == "OFFLINE-PASS"}


# ------------------------------------------------------------------------------------------------ the read
def read_all(dumps: dict, halt=None, dose=None, *, expect: dict | None = None, hold_cap: int = HOLD_CAP, n_boot: int = N_BOOT, taniteval_dir=None) -> dict:
    asm = assemble(dumps, expect or {}, hold_cap)
    res = {"schema": SCHEMA, "estimator": f"paired navsim log-cluster bootstrap B={n_boot} seed={BOOT_SEED} alpha={ALPHA}",
           "question_answered": "would another draw of LOGS say this? (not: another training run (needs RL-s1); not: another inference run (the floors, two seeds))",
           "tier": "T0-style open-loop NAVSIM v1.1 PDMS, non-reactive; best of fan is an oracle", "sets": {}, "inputs": {"info": asm["info"], "missing": asm["missing"], "defects": asm["defects"]}}
    controls, problems = {}, list(asm["defects"])
    for st, cells in asm["ready"].items():
        sv = {"seeds": {}}
        for s in SEEDS:
            sv["seeds"][s] = read_cell(cells[s]["base"], cells[s]["rl"], n_boot, taniteval_dir)
            controls[f"{st}/seed{s}"] = cell_controls(cells[s]["base"], cells[s]["rl"], n_boot, taniteval_dir)
        both = {0: sv["seeds"][0], 1: sv["seeds"][1], "clusters": [str(c) for c in cells[0]["base"]["log_name"]]}
        sv["seed_mean"] = seed_mean_pick(both, n_boot, taniteval_dir)
        sv["floor"] = floors(sv["seeds"])
        sv["n_tokens"], sv["n_logs"] = sv["seeds"][0]["n_tokens"], sv["seeds"][0]["n_logs"]
        res["sets"][st] = sv
    for k, c in controls.items():
        if not c["self_read_zero"]["ok"]:
            problems.append(f"control {k}: base read against itself is not exactly 0")
        if c["shuffled_pairing_widens"]["ok"] is not True:
            problems.append(f"control {k}: a shuffled pairing did not widen the interval ({c['shuffled_pairing_widens']})")
        if not c["identity"]["ok"]:
            problems.append(f"control {k}: G + S != total (residual {c['identity']['residual']})")
    res["controls"] = controls
    cl = clauses(res)
    km = key_mismatch(res)
    halt_p, dose_p = parse_halt(halt), parse_dose(dose)
    res["separated_worse"] = separated_worse_rows(res)
    res["offline_pass"] = {"clauses": cl, "all_pass": (None if any(v["pass"] is None for v in cl.values()) else all(v["pass"] for v in cl.values()))}
    res["key_mismatch"] = km
    res["run_side"] = {"halt": halt_p if halt_p is not None else "MISSING: halt_status.json not supplied", "dose": dose_p if dose_p is not None else "MISSING: DOSE.json not supplied"}
    res["problems"] = problems
    res["outcome"] = outcome(problems, asm["missing"], cl, km, halt_p, dose_p)
    for sv in res["sets"].values():
        for c in sv["seeds"].values():
            c.pop("_arrays", None)
    return res


def _jd(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for st in SETS:
        for arm in ("base", "rl"):
            for s in SEEDS:
                ap.add_argument(f"--{st}-{arm}-s{s}", default="", help=f"dump dir: {st} set, {arm} arm, inference seed {s}")
    ap.add_argument("--halt", default="")
    ap.add_argument("--dose", default="")
    ap.add_argument("--expect-sample", type=int, default=2089)
    ap.add_argument("--expect-hold", type=int, default=0, help="0 = not checked (the count is re-derived at seal, LITERALS row 3b)")
    ap.add_argument("--hold-cap", type=int, default=HOLD_CAP)
    ap.add_argument("--expect-k", type=int, default=EXPECT_K, help="plans per fan; 0 = not checked (MM 2026-12-15)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--taniteval-dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dumps = {}
    for st in SETS:
        for arm in ("base", "rl"):
            for s in SEEDS:
                p = getattr(a, f"{st}_{arm}_s{s}")
                try:
                    dumps[(st, arm, s)] = RD.load_dir(p) if p else None
                except ValueError as e:
                    print(f"[r10rl_read] {st}/{arm}/seed{s}: {e}", file=sys.stderr)
                    dumps[(st, arm, s)] = None
    jl = lambda p: json.load(open(p, encoding="utf-8")) if p and os.path.isfile(p) else None  # noqa: E731
    res = read_all(dumps, jl(a.halt), jl(a.dose), expect={"sample": a.expect_sample, "hold": a.expect_hold, "k": a.expect_k}, hold_cap=a.hold_cap, n_boot=a.n_boot,
                   taniteval_dir=a.taniteval_dir or None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=_jd)
    print("ZZR10RL_READ " + json.dumps(res["outcome"], default=_jd), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
