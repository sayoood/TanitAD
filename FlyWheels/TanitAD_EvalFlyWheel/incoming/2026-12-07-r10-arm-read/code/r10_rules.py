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


_HEAD_RE = re.compile(r"(r10_bev_sem|bev_pool|map_hires_pool|bev_feats)")


def fail_build(rows: list, zerograd_names: list, batch_key: str = "r10_bev_n_windows", labelled_key: str = "r10_bev_n_labelled",
               term_key: str = "r10_bev_sem", head_re=_HEAD_RE, batch_parts=None, train_rows=None) -> dict:
    """sec. 3 FAIL-BUILD: `r10_bev_n_labelled` < the batch on any logged row, or a head tensor / the BEV branch at exactly 0.0 gradient from the term
    (the run's zerograd record), or `r10_bev_sem` absent / non-finite on a logged training row. MM ruling D6: clause 1 (labelled < batch) is evaluated on ``rows`` =
    the run's OWN G-LIVE reading (the minting gate's smoke metrics rows that carry the labelled key), NOT on every training row; the term finiteness check runs on
    ``train_rows`` (the post-resume TRAINING rows; None -> ``rows``, the pre-D6 behaviour kept for the pure-rule tests).
    R10-SCR (PREREG_R10SCR.md:35): `r10_n_labelled` < the batch, or any head group at exactly 0.0 gradient (``head_re`` over the zerograd names). Its trainer
    logs NO batch-size key, so ``batch_parts`` = the other per-step counters that partition the batch (labelled + failed + no_parts, one of the three per set:
    refcv10_labeller.py:222/231/239); the batch is then labelled + sum(parts) and a row is short iff a part is > 0. A part key that is absent / non-finite is itself
    a reason (the batch cannot be established). The labeller failure guard (card :35, third clause) raises inside the trainer (refcv10_labeller.py:241), so a run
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
        n_short = [r["step"] for r in rows if finite(r.get(labelled_key)) and finite(r.get(batch_key)) and r[labelled_key] < r[batch_key]]
        if n_short:
            reasons.append(f"{labelled_key} < batch on {len(n_short)} rows (first step {n_short[0]})")
        n_nolab = [r["step"] for r in rows if labelled_key not in r]
        if n_nolab:
            reasons.append(f"{labelled_key} absent on {len(n_nolab)} training rows (first step {n_nolab[0]})")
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
