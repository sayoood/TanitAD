#!/usr/bin/env python3
"""r10_rules -- the SEALED bars and outcome table of the refcv10 S2 lever arms as PURE FUNCTIONS (no data read here).

Source of every constant, quoted with its section (R10-BEV; R10-SCR / R10-WPS share the LEVER-PASS / CAP GUARD text):
  * PREREG_R10BEV.md sec. 2  LEVER-PASS: navtest paired delta vs A1X-C, CI-lo > 0 at log AND drive level at BOTH inference seeds;
                             mean delta >= max(1.0, 2 x F_inf); guard: none of NC, DAC, TTC, EP separated worse (paired CI-hi < 0).
  * PREREG_R10BEV.md sec. 2  CAP GUARD: not separated worse on any capability slice with n >= 50 (CI-hi < 0 at both inference seeds); n < 50 UNDERPOWERED.
  * PREREG_R10BEV.md sec. 3  outcomes PASS / NULL / ADVERSE / FAIL-BUILD (+ sec. 8 S2.4 INVALID-DOSE, a launch/ops outcome like FAIL-BUILD).
  * PREREG_R10BEV.md sec. 8 S1  F_inf = |mean PDMS(seed 0) - mean PDMS(seed 1)| of A1X-C, PDMS points x100 (PREREG_R10SCR sec. 8 S1).
  * PREREG_R10BEV.md sec. 8 S2.4  DOSE-MEAN: over the dcb_share_read rows AFTER THE FIRST 2 FIRINGS the mean share lies in [0.05, 0.15].
  * PREREG_R10BEV_AMENDMENT1.md  w_cal 59.3, clamp 49.4,69.2 (used only to name the clamp edges).
Nothing here moves a bar. A change to any constant is an amendment of the sealed card, not an edit.
"""
from __future__ import annotations

import math
import re

MIN_N_SLICE = 50                  # sec. 2 CAP GUARD: slices with n < 50 are UNDERPOWERED and decide nothing
PASS_FLOOR = 1.0                  # sec. 2 LEVER-PASS: mean delta >= max(1.0, 2 x F_inf), PDMS points x100
F_INF_MULT = 2.0
DOSE_BAND = (0.05, 0.15)          # sec. 8 S2.4
DOSE_SKIP_FIRINGS = 2             # sec. 8 S2.4 "after the first 2 firings"
GUARD_METRICS = ("NC", "DAC", "TTC", "EP")   # sec. 2 guard
SEEDS = ("s0", "s1")
OUTCOMES = ("PASS", "NULL", "ADVERSE", "FAIL-BUILD", "INVALID-DOSE")
NAMED_NEXT_ARM = {
    "PASS": "the lever enters S3 (the refcv10 main run); the CLAIM waits for a training-seed replicate (H-ESTIM-SEED-1)",
    "NULL": "not admitted; named next arm (branch F): the built, never-run WP-B agent-token index (E-REFCV6-B); Rule Zero 4 applies before the verdict is written",
    "ADVERSE": "not admitted; every failing row goes to the PI; named next arm: a lower BEV dose target (read CAP-1 / lateral first)",
    "FAIL-BUILD": "the arm did not test the lever: a launch/ops failure, not a refutation; fix and relaunch (Rule Zero)",
    "INVALID-DOSE": "the arm did not test the registered dose: a launch/ops outcome; re-calibrate on 12 readings and relaunch under the amended outer bound (Amendment 1 A3)",
}


# R10-SCR sec. 3 (PREREG_R10SCR.md:32-35), the consequences verbatim; there is no INVALID-DOSE row (no dose controller). Selected per arm by r10_read.ARMS.
NAMED_NEXT_ARM_R10SCR = {
    "PASS": "the lever enters S3 (the refcv10 main run); the CLAIM (H-R10-SCR-1) waits for a seed-1 replicate (H-ESTIM-SEED-1)",
    "NULL": "not admitted; named next arm: a LoRA scoring trunk (L7-NS-4 Stage C; REFe Level 3's verdict as the prior); Rule Zero 4 applies before the verdict is written",
    "ADVERSE": "not admitted; every failing row goes to the PI; named next arm: Hydra-W style re-weighting of the per-term BCE (safety terms up-weighted, EP down-weighted) for SCR",
    "FAIL-BUILD": "the arm did not test the lever: a launch/ops failure, not a refutation; fix and relaunch (Rule Zero)",
}


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def f_inf(p_s0: float, p_s1: float) -> float:
    """sec. 8 S1: the inference-seed floor of A1X-C, PDMS points x100."""
    return abs(float(p_s0) - float(p_s1))


def pass_threshold(f_inf_value: float) -> float:
    return max(PASS_FLOOR, F_INF_MULT * float(f_inf_value))


def sep_above(rec: dict) -> bool:
    """a paired record separated ABOVE 0 at log_name AND nuplan_drive (a drive level that cannot rule counts as NOT separated)."""
    if rec.get("status") != "OK":
        return False
    return bool(rec["log"]["lo"] > 0 and rec["drive"].get("status") == "OK" and rec["drive"]["lo"] > 0)


def sep_below(rec: dict) -> bool:
    """paired CI-hi < 0 at log_name AND nuplan_drive (same convention, mirrored)."""
    if rec.get("status") != "OK":
        return False
    return bool(rec["log"]["hi"] < 0 and rec["drive"].get("status") == "OK" and rec["drive"]["hi"] < 0)


def lever_pass(deltas: dict, pairs: dict, f_inf_value: float) -> dict:
    """``deltas`` {seed: delta_x100}; ``pairs`` {seed: paired PDMS record (see r10_read._pair)}. The guard is NOT evaluated here (``metric_guard``)."""
    thr = pass_threshold(f_inf_value)
    mean_delta = sum(float(deltas[s]) for s in SEEDS) / len(SEEDS)
    seps = {s: sep_above(pairs[s]) for s in SEEDS}
    out = {"separated_above_0_log_and_drive": seps, "all_seeds_separated": all(seps.values()), "mean_delta_x100": mean_delta,
           "threshold_max_1_or_2F": thr, "F_inf": float(f_inf_value), "mean_delta_ge_threshold": bool(mean_delta >= thr)}
    out["pass"] = bool(out["all_seeds_separated"] and out["mean_delta_ge_threshold"])
    return out


def metric_guard(pairs_by_metric: dict) -> dict:
    """sec. 2 guard (LEVER-PASS clause 3): none of NC/DAC/TTC/EP separated worse than A1X-C. The clause names no seed qualifier, so ANY seed counts."""
    worse = {m: [s for s in SEEDS if sep_below(pairs_by_metric[m][s])] for m in GUARD_METRICS}
    log_only = {m: [s for s in SEEDS if pairs_by_metric[m][s].get("status") == "OK" and pairs_by_metric[m][s]["log"]["hi"] < 0
                    and not sep_below(pairs_by_metric[m][s])] for m in GUARD_METRICS}
    return {"worse_at_seeds": worse, "worse_at_log_level_only_beside": log_only, "holds": not any(worse.values())}


def cap_guard(slice_rows: dict) -> dict:
    """sec. 2 CAP GUARD: ``slice_rows`` {slice: {"n": int, "n_logs": int, "pdms": {seed: paired record}}}.
    A slice with n < 50 is UNDERPOWERED (decides nothing); 'separated worse' needs CI-hi < 0 at BOTH inference seeds (log AND drive)."""
    failing, underpowered, cannot, ok = [], [], [], []
    for name, r in slice_rows.items():
        if r["n"] < MIN_N_SLICE:
            underpowered.append(name)
            continue
        recs = [r["pdms"][s] for s in SEEDS]
        if any(x.get("status") != "OK" for x in recs):
            cannot.append(name)
            continue
        (failing if all(sep_below(x) for x in recs) else ok).append(name)
    return {"holds": not failing, "failing_slices": failing, "underpowered": underpowered, "cannot_rule": cannot, "ok": ok}


def dose_check(rows: list, skip: int = DOSE_SKIP_FIRINGS, band=DOSE_BAND, bounds=None) -> dict:
    """sec. 8 S2.4 DOSE-MEAN. ``rows`` = [{"step", "dcb_share_read", "dcb_w_eff", ...}] of the firings, in step order.
    INVALID-DOSE iff the MEAN share over the rows after the first ``skip`` firings is outside [0.05, 0.15]. Fewer than 1 remaining row -> UNDECIDABLE (no verdict)."""
    rows = sorted(rows, key=lambda r: r["step"])
    after = rows[skip:]                                   # the first 2 FIRINGS as logged, whatever their value
    kept = [r for r in after if finite(r.get("dcb_share_read"))]
    out = {"n_firings_logged": len(rows), "n_after_first_2": len(after), "n_finite_after_first_2": len(kept), "band": list(band), "skip": skip}
    if not kept:
        return {**out, "status": "UNDECIDABLE", "invalid_dose": None, "reason": "no finite firing reading remains after the first 2 firings"}
    sh = [float(r["dcb_share_read"]) for r in kept]
    mean = sum(sh) / len(sh)
    in_band = sum(1 for x in sh if band[0] <= x <= band[1])
    ws = [(r["step"], float(r["dcb_w_eff"])) for r in kept if finite(r.get("dcb_w_eff"))]
    edge = None
    if bounds:                                            # clamp edges are counted over ALL logged firings (the first two included): "firings at a clamp edge"
        lo, hi = bounds
        wa = [(r["step"], float(r["dcb_w_eff"])) for r in rows if finite(r.get("dcb_w_eff"))]
        n_lo = sum(1 for _, w in wa if math.isclose(w, lo, rel_tol=1e-9, abs_tol=1e-9))
        n_hi = sum(1 for _, w in wa if math.isclose(w, hi, rel_tol=1e-9, abs_tol=1e-9))
        edge = {"bounds": [lo, hi], "n_at_lo": n_lo, "n_at_hi": n_hi, "n_firings": len(wa),
                "clamp_not_controller_set_the_dose": bool(max(n_lo, n_hi) * 2 > len(wa)) if wa else False,
                "outside_bounds": [s for s, w in wa if w < lo * (1 - 1e-9) or w > hi * (1 + 1e-9)]}
    inv = not (band[0] <= mean <= band[1])
    return {**out, "status": "OK", "mean_share": mean, "invalid_dose": inv, "fraction_in_band": in_band / len(sh),
            "shares": sh, "w_eff_trajectory": ws, "clamp_edges": edge,
            "note": ("INVALID-DOSE: the arm did not test the registered dose (a launch/ops outcome, never a refutation)" if inv else "mean share inside the sealed band")}


# R10-WPS NEXT ARMS, from PREREG_R10WPS.md sec. 3 + sec. 8 S1 ("The named next arms are ADOPTED") + AMENDMENT1 A3 + AMENDMENT2 (SEALED). Selected per arm by r10_read.ARMS.
NAMED_NEXT_ARM_R10WPS = {
    "PASS": "the lever enters S3 (the refcv10 main run); the CLAIM (H-R10-WPS-1) waits for a seed-1 replicate (H-ESTIM-SEED-1); prediction 2 (val drivable AUROC) is read for the mechanism",
    "NULL": ("not admitted; named next arm (sec. 3 NULL, ADOPTED by S1): the same lever with a four-corner ego-box drivable label (needs a heading per waypoint and a store rebuild of "
             "~7 min on the pod, then the arm); Rule Zero 4 applies before the verdict is written"),
    "ADVERSE": ("not admitted; every failing row goes to the PI; named next arm (sec. 3 ADVERSE, ADOPTED by S1): a lower dose (w_cal / 3), read against the refcv9 E2 lesson; "
                "the first rows to read are CAP-1 / lateral"),
    "FAIL-BUILD": "the arm did not test the lever: a launch/ops failure, not a refutation; fix and relaunch (Rule Zero)",
    "INVALID-DOSE": ("the arm did not test the registered dose (a launch/ops outcome, never a refutation). The card seals NO next arm for this outcome under the controller launch "
                     "(sec. 3 named 're-calibrate on 12 readings', which Amendment 1 sec. 2 showed cannot help and replaced by the P4 controller [A3]; Amendment 2 launched that "
                     "controller directly, so A3's arm is the one that just ran). More than half the readings on one side is a finding about the weight (sec. 3). MM ruling D7 "
                     "(MM_RULINGS_R10READ.md, written before R10-WPS launched) picks the next arm from the run's own dose record: see the verdict's `invalid_dose_next_arm`"),
}

# MM ruling D7 (MM_RULINGS_R10READ.md, 2026-12-08, before R10-WPS launched or logged a row). Amendment 2 line 14 names the expected failure: "if WPS needs a weight above
# 109.0 it pins at the ceiling, and the card's end-state rule then reads INVALID-DOSE". The next arm is a pure function of the run's own dose record; it changes no bar.
R10WPS_D7_W_HI = "280.2"          # 3 x w_cal 93.4: the mirror of the ~3x the sister arm R10-BEV needed downward (Amendment 2 line 6)


def invalid_dose_next_arm_r10wps(dose: dict, target: float = 0.10, band=DOSE_BAND):
    """MM D7. ``dose`` = dose_check(..., bounds=...). None unless the record is INVALID-DOSE. Branches, in order: CEILING-BOUND (mean < band lo, more than half the
    logged firings at w_hi) -> raise w_hi to 3 x w_cal; FLOOR-BOUND (mean > band hi, more than half at W_LO) -> no dose arm, a term-scale defect; CONTROLLER-SET (no edge
    holds a majority) -> OSCILLATION (post-window shares cross the target on >= half the consecutive pairs) damping 0.25, else LAG every 250; any other shape UNDETERMINED."""
    if not dose or dose.get("status") != "OK" or not dose.get("invalid_dose"):
        return None
    mean, ce, sh = float(dose["mean_share"]), dose.get("clamp_edges") or {}, [float(x) for x in (dose.get("shares") or [])]
    n = int(ce.get("n_firings") or 0)
    hi_major = n > 0 and 2 * int(ce.get("n_at_hi") or 0) > n
    lo_major = n > 0 and 2 * int(ce.get("n_at_lo") or 0) > n
    base = {"ruling": "MM D7 (MM_RULINGS_R10READ.md, pre-data)", "mean_share": mean, "n_at_hi": ce.get("n_at_hi"), "n_at_lo": ce.get("n_at_lo"), "n_firings": n,
            "unchanged": "band, target, window, LEVER-PASS, guards and control; a relaunch is a new run with its own launch gate and its own PI cost approval"}
    if mean < band[0] and hi_major and not lo_major:
        return {**base, "branch": "CEILING-BOUND", "argv_change": {"--r10-dose-w-hi": R10WPS_D7_W_HI},
                "next_arm": "the same arm with --r10-dose-w-hi 280.2 (3 x w_cal 93.4), everything else unchanged"}
    if mean > band[1] and lo_major and not hi_major:
        return {**base, "branch": "FLOOR-BOUND", "argv_change": None,
                "next_arm": "no dose arm: the term dominates at W_LO 0.01 (1/9,340 of w_cal), a term-scale defect; diagnose the `r10_wps` magnitude and the trunk group first"}
    if not hi_major and not lo_major:
        if len(sh) < 2:
            return {**base, "branch": "UNDETERMINED", "argv_change": None, "next_arm": "fewer than 2 post-window shares: oscillation vs lag cannot be read; the MM / PI decides"}
        pairs = len(sh) - 1
        cross = sum(1 for a, b in zip(sh, sh[1:]) if (a - target) * (b - target) < 0)
        if 2 * cross >= pairs:
            return {**base, "branch": "CONTROLLER-SET/OSCILLATION", "crossings": cross, "pairs": pairs, "argv_change": {"--r10-dose-damping": "0.25"},
                    "next_arm": "the same arm with --r10-dose-damping 0.25, everything else unchanged"}
        return {**base, "branch": "CONTROLLER-SET/LAG", "crossings": cross, "pairs": pairs, "argv_change": {"--r10-dose-every": "250"},
                "next_arm": "the same arm with --r10-dose-every 250 (the code default), damping 0.5, everything else unchanged"}
    return {**base, "branch": "UNDETERMINED", "argv_change": None,
            "next_arm": "the dose record has an unexpected shape (mean on the side opposite the majority clamp edge); the MM / PI decides"}


_HEAD_RE = re.compile(r"(r10_bev_sem|bev_pool|map_hires_pool|bev_feats)")


def fail_build(rows: list, zerograd_names: list, batch_key: str = "r10_bev_n_windows", labelled_key: str = "r10_bev_n_labelled",
               term_key: str = "r10_bev_sem", head_re=_HEAD_RE, batch_parts=None, train_rows=None, labelled_ne=False, nonzero_key=None, term_on_rows=False) -> dict:
    """sec. 3 FAIL-BUILD: `r10_bev_n_labelled` < the batch on any logged row, or a head tensor / the BEV branch at exactly 0.0 gradient from the term
    (the run's zerograd record), or `r10_bev_sem` absent / non-finite on a logged training row. MM ruling D6: clause 1 (labelled < batch) is evaluated on ``rows`` =
    the run's OWN G-LIVE reading (the minting gate's smoke metrics rows that carry the labelled key), NOT on every training row; the term finiteness check runs on
    ``train_rows`` (the post-resume TRAINING rows; None -> ``rows``, the pre-D6 behaviour kept for the pure-rule tests).
    R10-SCR (PREREG_R10SCR.md:35): `r10_n_labelled` < the batch, or any head group at exactly 0.0 gradient (``head_re`` over the zerograd names). Its trainer
    logs NO batch-size key, so ``batch_parts`` = the other per-step counters that partition the batch (labelled + failed + no_parts, one of the three per set:
    refcv10_labeller.py:222/231/239); the batch is then labelled + sum(parts) and a row is short iff a part is > 0. A part key that is absent / non-finite is itself
    a reason (the batch cannot be established).
    R10-WPS (PREREG_R10WPS.md sec. 3 FAIL-BUILD): ``labelled_ne`` -> a row is bad iff labelled != batch (the card says NOT EQUAL, not below); ``nonzero_key`` -> the key
    (`r10_wps_n_wp`) summed over ``rows`` (the G-LIVE smoke rows) must be > 0, "= 0 over the smoke" is a reason, and a row without it is a reason; ``term_on_rows`` -> the
    term key (`r10_wps`) must also be present and finite on ``rows`` ("`r10_wps` absent / non-finite" is part of the G-LIVE reading). All three default off: R10-BEV / R10-SCR
    behave exactly as before. The labeller failure guard (card :35, third clause) raises inside the trainer (refcv10_labeller.py:241), so a run
    that tripped it never writes summary.json done; the reader refuses that run before this function is reached."""
    reasons = []
    term_rows = rows if train_rows is None else train_rows
    if batch_parts:
        bad = [r["step"] for r in rows if not all(finite(r.get(k)) for k in (labelled_key, *batch_parts))]
        n_short = [r["step"] for r in rows if r["step"] not in set(bad) and sum(float(r[k]) for k in batch_parts) > 0]
        if bad:
            reasons.append(f"{labelled_key} or a batch-partition counter {list(batch_parts)} absent / non-finite on {len(bad)} training rows (first step {bad[0]})")
        if n_short:
            reasons.append(f"{labelled_key} < batch on {len(n_short)} rows (first step {n_short[0]}; batch = labelled + {'+'.join(batch_parts)})")
    else:
        n_short = [r["step"] for r in rows if finite(r.get(labelled_key)) and finite(r.get(batch_key))
                   and ((r[labelled_key] != r[batch_key]) if labelled_ne else (r[labelled_key] < r[batch_key]))]
        if n_short:
            reasons.append(f"{labelled_key} {'!=' if labelled_ne else '<'} batch on {len(n_short)} rows (first step {n_short[0]})")
        n_nolab = [r["step"] for r in rows if labelled_key not in r]
        if n_nolab:
            reasons.append(f"{labelled_key} absent on {len(n_nolab)} training rows (first step {n_nolab[0]})")
    if nonzero_key is not None:
        nz_absent = [r["step"] for r in rows if not finite(r.get(nonzero_key))]
        if nz_absent:
            reasons.append(f"{nonzero_key} absent or non-finite on {len(nz_absent)} G-LIVE rows (first step {nz_absent[0]})")
        elif not rows or sum(float(r[nonzero_key]) for r in rows) <= 0.0:
            reasons.append(f"{nonzero_key} == 0 over the G-LIVE smoke rows (no waypoint was supervised)")
    if term_on_rows and term_key is not None:
        bad_g = [r["step"] for r in rows if not finite(r.get(term_key))]
        if bad_g:
            reasons.append(f"{term_key} absent or non-finite on {len(bad_g)} G-LIVE rows (first step {bad_g[0]})")
    bad_term = [] if term_key is None else [r["step"] for r in term_rows if not finite(r.get(term_key))]   # None: the card names no term check (R10-SCR)
    if bad_term:
        reasons.append(f"{term_key} absent or non-finite on {len(bad_term)} training rows (first step {bad_term[0]})")
    zg = sorted({n for n in zerograd_names if head_re.search(n)})
    if zg:
        reasons.append(f"zero-gradient head/BEV tensors in the run's zerograd record: {zg[:6]}")
    return {"fail_build": bool(reasons), "reasons": reasons, "n_clause1_rows": len(rows), "clause1_source": "G-LIVE smoke rows (MM ruling D6)" if train_rows is not None else "the rows passed in", "n_training_rows": len(term_rows)}


def outcome(*, fail_build_: bool, invalid_dose_, guard_fails: bool, lever_pass_: bool) -> str:
    """sec. 3 + S2.4 precedence: FAIL-BUILD (did not test the lever) > INVALID-DOSE (did not test the dose) > ADVERSE (guard fails) > PASS / NULL."""
    if fail_build_:
        return "FAIL-BUILD"
    if invalid_dose_:
        return "INVALID-DOSE"
    if guard_fails:
        return "ADVERSE"
    return "PASS" if lever_pass_ else "NULL"
