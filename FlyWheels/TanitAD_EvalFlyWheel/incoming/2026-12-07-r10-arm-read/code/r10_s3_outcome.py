#!/usr/bin/env python3
"""r10_s3_outcome -- the S3 OUTCOME logic of the refcv10 S3 pair (open item R10S3-OUTCOME; PREREG_R10S3.md DRAFT sec. 3, 4, 6, 9). CPU only, PURE: no score file is read here.
It takes ALREADY-COMPUTED read records and returns the card's verdict. NEW FILE, OPT-IN: nothing in r10_read / r10_s3 / dry_run imports it, so every existing byte path is unchanged.

INPUT (``compute_outcome(inp)``; a str value is a JSON path and is loaded):
  pairs            {"s0": <r10_s3.pair_hf output>, "s1": ...}   both training-seed pairs; each carries reads_x100 H/F per inference seed, delta_HF i0/i1, H_minus_A1XC.
  controls         {name: {"pass": bool}} for every name in REQUIRED_CONTROLS (card sec. 6.3, H4). C-EQHF / C-RUN / count guards ride in the pair records' own ``failed_controls``.
  families         {t: {i: {"tactical": {cell: c}, "strategic": {cell: c}}}}, c = {"status","delta","lo","hi"} (H - F; s3fam / paired_families_navsim rows), t, i in s0, s1.
  mechanism_check  {"K_SHUF": {"s0": "DECORATIVE"|"LIVE", "s1": ...}, "O_TGP4_headroom": {"s0": x, "s1": x}}   sec. 2.3 stop rule (sec. 9 item 1: BOTH seeds).
  cap_slices       {slice: {"n": int, "pdms": {"s0": rec, "s1": rec}}}   R10-H s0 vs A1X-C (r10_read capr shape) -- the CAP GUARD of R10-DD (sec. 3.3).
  strategic_loss   {t: {"H": [r10_str tail logged up to step 21,837], "F": [...]}}   sec. 9 item 6.
  convergence      {t: {"H": {"18717": {"s0": x, "s1": x}, "21837": {...}}, "F": {...}}}  navtrain-sample mean PDMS x100; needed iff H1-H4 hold (sec. 3.2 point 5).
  optional         dose, e5, stop_next, dd_attribution, dry_standin.

OUTPUT: H1-H4 with numbers, F_train, F_inf, convergence guard, family guard (H3), R10-DD, ``outcome`` (sec. 6.1 row) + ``named_next_arm``, beside-only reports, STRATEGIC-UNCONVERGED.
REFUSES (OutcomeRefusal, no outcome) on any missing / malformed input, on a (training seed, inference seed) cell that is absent, and on a separated claim that rests on ONE estimator only
(the log-level CI separates while the nuplan_drive level cannot rule; or a stored ``separated`` flag that disagrees with its own CI). ``presentable`` is False while
r10_s3.CARD_SEALED_SHA256 is None: the outcome is then computed and marked DRAFT-CARD.
ESTIMATOR / QUESTION: the PDMS cells are the pair_hf paired log-cluster bootstrap (another draw of LOGS); F_train answers another TRAINING run (data order + noise only), F_inf another INFERENCE run.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import r10_rules as RR   # noqa: E402  (pure; sep_above / sep_below / MIN_N_SLICE are the D3 definitions)
import r10_s3 as S3      # noqa: E402

SCHEMA = "r10_s3_outcome-1"
SEEDS = ("s0", "s1")                  # training seeds t and inference seeds i
READ_STEP = 21837
SNAP_A, SNAP_B = "18717", "21837"     # card sec. 3.2 point 1
DD_TARGET = 88.1                      # sec. 1 / 3.3 (D-a): PUBLISHED, DiffusionDrive v1, as cited by G-REFCV10-1
H2_MULT = 2.0                         # sec. 3.1 H2
STOP_HEADROOM = 1.0                   # sec. 2.3 / 9 item 1: O-TGP4 < 1.0 PDMS headroom
A1XC_SAMPLE_F_INF_BESIDE = 0.18363    # sec. 3.2: A1X-C's sample F_inf, quoted beside only
A1XC_NAVTEST_F_INF_BESIDE = 0.0709    # sec. 2.3 / 3.1, beside only
RECORD_TOL = 5e-3                     # a pair's delta must equal H - F of its own reads to rounding
MIN_LOSS_TAIL = 8
H4_DEFAULT_TIER = "T1-family navtest (NAVSIM v1.1 PDMS x100, B_POD, non-reactive open loop)"

#: sec. 4 DECIDING cells of H3: (family, worse side of H - F). "lower": a delta CI-hi < 0 is worse; "higher": CI-lo > 0 is worse.
DECIDING = {
    "TAC_traj_lat_correct": ("tactical", "lower"), "TAC_traj_lon_correct": ("tactical", "lower"), "tgp_err_m": ("tactical", "higher"),
    "s_dec_adherent": ("strategic", "lower"), "s_goal_endpoint_error_m": ("strategic", "higher"), "s_goal_heading_err_rad": ("strategic", "higher"),
}
#: sec. 4: reported, directionless, never deciding
BESIDE_CELLS = ("s_goal_route_progress_token_ratio", "s_goal_lateral_offset_m")
#: sec. 6.3 controls that gate H4 (C-ECHO is "reported, not gated"; C-EQHF / C-RUN / C-COUNT's per-pair parts live in the pair records)
REQUIRED_CONTROLS = ("C-ZG", "C-UPLINK", "C-LIVE", "C-DVB", "C-LEAK", "C-D1", "C-EQ", "C-PREM", "C-REACH", "C-RUN", "C-COUNT", "C-XTAC")

NEXT = {
    "PASS": "H-HIER-1 registered. Named follow-up (card sec. 6.1, Q10): an uplink-OFF R10-H (--uplink-grad off), to split the gain between the feeds and the uplink training",
    "PASS-OFF-UNCONVERGED": "the same pair trained to 24,956 + 6,239 (card sec. 6.1; new PI cost approval)",
    "NULL": "strategic on navhard / EPDMS rule terms (plan sec. 4.1); Rule Zero 4 cheapest experiment, same turn: the zero-training per-path read on R10-H s1 (K-SHUF, O-TGP4, O-HYP) to localise which path carries nothing",
    "NULL+STRATEGIC-UNCONVERGED": ("a strategic pre-fit: the six re-opened modules trained on A1's frozen features against the strategic labels before the S3 warm restart, then the same pair "
                                   "(HYPOTHESIS; PI to approve compute; card sec. 9 item 6)"),
    "NULL (FAMILY-GUARD)": "the uplink-OFF R10-H (--uplink-grad off): the planner gradient into phi_tac is the first suspect when PDMS rises while a TACTICAL / STRATEGIC cell falls (card sec. 6.1, sec. 9 item 4)",
    "ADVERSE": "tactical as a selection-only prior (plan sec. 4.1); every failing row to the PI",
    "FAIL-BUILD": "fix and relaunch that arm under a new gate token (a launch/ops failure, never a refutation; the other arm's run is not voided)",
    "STOPPED-BY-RULE": "the L8 redesign: the goal-allocated candidate group (GoalFlow goal-near anchor subset) if R10-H s0's fan lacks goal-consistent candidates, else attached hierarchy features",
    "INCOMPLETE_FAMILIES": "compute the missing deciding family cell(s) (a work item, CLAUDE.md rule 3); HIER-1 is not reported until then",
}
DD_NEXT_FAIL = {
    "ep_ttc": "L6 RL (EP / TTC is the sub-score that misses)", "e_fov": "L5 cameras (the E-FOV bound was large)", "g4_trunk": "L7 backbone (G4 says the trunk)",
    None: "plan sec. 4.1: name the sub-score that misses, read R10-H's fan ceiling, pick the next lever by attribution: L6 RL if EP/TTC; L5 cameras if the E-FOV bound was large; L7 backbone if G4 says the trunk",
}
DISCLOSURES = (
    "1: a reseeded warm restart varies data order and noise, never the init, so F_train UNDER-STATES the init-level floor (card sec. 5)",
    "2: A1X-C has no training-seed floor (BAND pending its replicate); D-b is a one-seed-each comparison (card sec. 5)",
    "3: F_inf from inference seeds 0/1 is one draw reused (H-ESTIM-SEED-DRAW, INHERITED); it may understate inference variance (card sec. 5)",
    "contrast: 'the live hierarchy including its uplink training' vs 'no hierarchy' (Q10); not 'a hierarchy beats a flat model trained alike from scratch' (card sec. 6.4)",
)


class OutcomeRefusal(S3.S3Refusal):
    """Missing / malformed input or an estimator-only separated claim: NO outcome is written."""


# ---------------------------------------------------------------------------------------------------------------------- input access
def _load(v):
    if isinstance(v, str):
        if not os.path.isfile(v):
            raise OutcomeRefusal(f"input file {v} does not exist")
        return json.load(open(v, encoding="utf-8"))
    return v


def _need(d, key, where):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        raise OutcomeRefusal(f"missing input: {where}[{key!r}]")
    return d[key]


def _num(v, where):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise OutcomeRefusal(f"{where}: {v!r} is not a finite number")
    return float(v)


def _ci(rec, level, where):
    r = _need(rec, level, where)
    if not isinstance(r, dict):
        raise OutcomeRefusal(f"{where}[{level!r}] is not a CI record")
    return r


def sep_flags(rec: dict, where: str) -> dict:
    """D3 'separated' of one paired PDMS record (log_name AND nuplan_drive), REFUSING a claim that rests on one estimator only."""
    log, drive = _ci(rec, "log", where), _ci(rec, "drive", where)
    lo, hi = _num(log.get("lo"), f"{where}.log.lo"), _num(log.get("hi"), f"{where}.log.hi")
    if drive.get("status") != "OK" and (lo > 0 or hi < 0):
        raise OutcomeRefusal(f"{where}: the log_name CI separates ({lo}, {hi}) but the nuplan_drive CI cannot rule ({drive.get('status')!r}): a separated claim on ONE estimator is refused (ruling D3)")
    r = {"status": "OK", "log": log, "drive": drive}
    return {"above": RR.sep_above(r), "below": RR.sep_below(r), "log": [lo, hi], "drive": [drive.get("lo"), drive.get("hi")], "drive_status": drive.get("status")}


def _cell_rec(cell: dict, where: str) -> dict:
    """a pair_hf delta_HF / H_minus_A1XC cell -> its sep flags, cross-checked against the cell's own stored flags."""
    _num(cell.get("delta_x100"), f"{where}.delta_x100")
    f = sep_flags(cell, where)
    for key, mine in (("separated_above_0_log_and_drive", f["above"]), ("separated_below_0_log_and_drive", f["below"])):
        if key in cell and bool(cell[key]) != mine:
            raise OutcomeRefusal(f"{where}: stored {key}={cell[key]} disagrees with its own CI ({mine}): an inconsistent record is refused")
    return {"delta_x100": float(cell["delta_x100"]), **f}


# ---------------------------------------------------------------------------------------------------------------------- validation of the pairs
def _check_pair(p: dict, t: str) -> dict:
    if not isinstance(p, dict) or p.get("id") != "R10S3_HF_PAIR":
        raise OutcomeRefusal(f"pairs[{t!r}] is not an R10S3_HF_PAIR record (r10_s3.pair_hf output)")
    if p.get("training_seed") != int(t[1:]):
        raise OutcomeRefusal(f"pairs[{t!r}] is training seed {p.get('training_seed')!r}")
    if p.get("read_step") != READ_STEP:
        raise OutcomeRefusal(f"pairs[{t!r}] read_step {p.get('read_step')!r} != {READ_STEP}: every S3 read is EMA 21,837 only (D1/D2)")
    reads = _need(p, "reads_x100", f"pairs[{t}]")
    r = {a: {i: _num(_need(_need(reads, a, f"pairs[{t}].reads_x100"), i, f"pairs[{t}].reads_x100.{a}"), f"pairs[{t}].reads_x100.{a}.{i}") for i in SEEDS} for a in ("H", "F")}
    dhf = _need(p, "delta_HF", f"pairs[{t}]")
    cells = {}
    for k, i in (("i0", "s0"), ("i1", "s1")):
        cells[i] = _cell_rec(_need(dhf, k, f"pairs[{t}].delta_HF"), f"pairs[{t}].delta_HF.{k}")
        diff = r["H"][i] - r["F"][i]
        if abs(diff - cells[i]["delta_x100"]) > RECORD_TOL:
            raise OutcomeRefusal(f"pairs[{t}].delta_HF.{k}: delta {cells[i]['delta_x100']} != H - F of its own reads {diff:.4f}: the record is inconsistent")
    hmc = _need(p, "H_minus_A1XC", f"pairs[{t}]")
    dd = {i: _cell_rec(_need(hmc, i, f"pairs[{t}].H_minus_A1XC"), f"pairs[{t}].H_minus_A1XC.{i}") for i in SEEDS}
    if "failed_controls" not in p or not isinstance(p["failed_controls"], list):
        raise OutcomeRefusal(f"pairs[{t!r}] carries no failed_controls list")
    gm = {}
    for m, by in (p.get("guard_metrics_HF") or {}).items():
        for i in SEEDS:
            rec = (by or {}).get(i)
            if isinstance(rec, dict) and rec.get("status") == "OK" and rec["log"]["hi"] < 0:
                gm[f"{m} {t} {i}"] = {"delta_x100": rec.get("delta_x100"), "ci_log": [rec["log"]["lo"], rec["log"]["hi"]], "ci_drive": rec.get("drive")}
    return {"reads": r, "cells": cells, "H_minus_A1XC": dd, "failed_controls": list(p["failed_controls"]), "status": p.get("status"), "gm_worse": gm,
            "dry_standin": bool(p.get("WARNING")), "inference_seed_gap_x100": p.get("inference_seed_gap_x100_per_arm")}


# ---------------------------------------------------------------------------------------------------------------------- the floors, H1, H2
def floors(pp: dict) -> dict:
    """F_train (sec. 3.1, as written) = max over a in {H, F} of |PDMS_a(s1) - PDMS_a(s0)|, PDMS_a(t) = mean over i. F_inf = max over the FOUR S3 reads of |PDMS_a(t, i0) - PDMS_a(t, i1)|."""
    pdms = {a: {t: sum(pp[t]["reads"][a][i] for i in SEEDS) / 2.0 for t in SEEDS} for a in ("H", "F")}
    f_train_terms = {a: abs(pdms[a]["s1"] - pdms[a]["s0"]) for a in ("H", "F")}
    f_inf_terms = {f"{a}_{t}": abs(pp[t]["reads"][a]["s0"] - pp[t]["reads"][a]["s1"]) for a in ("H", "F") for t in SEEDS}
    return {"PDMS_by_arm_and_training_seed": pdms, "F_train": max(f_train_terms.values()), "F_train_terms": f_train_terms, "F_inf": max(f_inf_terms.values()), "F_inf_terms": f_inf_terms,
            "F_inf_a1xc_navtest_beside": A1XC_NAVTEST_F_INF_BESIDE,
            "F_train_disclosure": "UNDER-STATES the init-level floor (a reseeded warm restart varies data order and noise only; card sec. 5 disclosure 1)"}


def clause_h1_h2(pp: dict, fl: dict) -> dict:
    cells = {(t, i): pp[t]["cells"][i] for t in SEEDS for i in SEEDS}
    h1_rows = {f"{t}/{i}": {"delta_x100": c["delta_x100"], "ci_log": c["log"], "ci_drive": c["drive"], "separated_above": c["above"], "separated_below": c["below"]} for (t, i), c in cells.items()}
    h1 = all(c["above"] for c in cells.values())
    mean_delta = sum(c["delta_x100"] for c in cells.values()) / 4.0
    need = H2_MULT * max(fl["F_train"], fl["F_inf"])
    return {"H1": {"holds": h1, "rule": "Delta(t, i) CI-lo > 0 at log AND drive level for every (t, i) (sec. 3.1)", "cells": h1_rows},
            "H2": {"holds": bool(mean_delta >= need), "rule": "mean Delta >= 2 x max(F_train, F_inf) (sec. 3.1)", "mean_delta_x100": mean_delta, "required_x100": need,
                   "F_train": fl["F_train"], "F_inf": fl["F_inf"]},
            "adverse": all(c["below"] for c in cells.values())}


# ---------------------------------------------------------------------------------------------------------------------- H3 (the FAMILY GUARD)
def _fam_rec(c, where: str) -> dict:
    if not isinstance(c, dict) or "status" not in c:
        raise OutcomeRefusal(f"{where}: a family cell needs a status (OK / UNAVAILABLE / CANNOT-RULE)")
    if c["status"] != "OK":
        return {"status": c["status"], "reason": c.get("reason")}
    ci = c.get("ci95")
    lo, hi = (c.get("lo"), c.get("hi")) if "lo" in c else ((ci[0], ci[1]) if isinstance(ci, (list, tuple)) and len(ci) == 2 else (None, None))
    return {"status": "OK", "delta": _num(c.get("delta"), f"{where}.delta"), "lo": _num(lo, f"{where}.lo"), "hi": _num(hi, f"{where}.hi")}


def family_guard(fams: dict) -> dict:
    """H3 (sec. 3.1, PROPOSED reading ACCEPTED by sec. 9 item 1): trips iff a DECIDING cell is separated on its WORSE side at BOTH inference seeds of BOTH training-seed pairs.
    A cell that exists but is UNAVAILABLE / CANNOT-RULE makes the verdict INCOMPLETE_FAMILIES (sec. 4); a cell ABSENT from the input is a refusal."""
    recs, missing, pi_rows, tripped = {}, [], [], []
    for name, (fam, worse) in DECIDING.items():
        worse_at = {}
        for t in SEEDS:
            for i in SEEDS:
                blk = _need(_need(_need(fams, t, "families"), i, f"families[{t}]"), fam, f"families[{t}][{i}]")
                rec = _fam_rec(_need(blk, name, f"families[{t}][{i}][{fam}]"), f"families[{t}][{i}][{fam}][{name}]")
                recs[f"{name} {t} {i}"] = rec
                if rec["status"] != "OK":
                    missing.append({"cell": name, "t": t, "i": i, "status": rec["status"], "reason": rec.get("reason")})
                    continue
                w = (rec["hi"] < 0) if worse == "lower" else (rec["lo"] > 0)
                worse_at[(t, i)] = w
                if w:
                    pi_rows.append({"row": f"{name} {t} {i}", "family": fam, "delta_H_minus_F": rec["delta"], "ci": [rec["lo"], rec["hi"]], "worse_side": worse})
        if len(worse_at) == 4 and all(worse_at.values()):
            tripped.append(name)
    beside = {}
    for t in SEEDS:
        for i in SEEDS:
            b = (fams[t][i].get("strategic") or {})
            for name in BESIDE_CELLS:
                if name in b:
                    beside[f"{name} {t} {i}"] = _fam_rec(b[name], f"families[{t}][{i}][strategic][{name}]")
    return {"holds": not tripped, "tripped_cells": tripped, "incomplete": bool(missing), "missing_cells": missing, "cells": recs,
            "pi_list_separated_worse_rows": pi_rows, "beside_directionless_cells": beside,
            "rule": "no DECIDING cell separated on its WORSE side at both inference seeds of both training-seed pairs (sec. 3.1 H3, sec. 9 item 1)"}


# ---------------------------------------------------------------------------------------------------------------------- H4
def validity(controls: dict, pp: dict) -> dict:
    if not isinstance(controls, dict):
        raise OutcomeRefusal("controls must be a dict {name: {'pass': bool}}")
    ctrl = controls
    bad, rows = [], {}
    for name in REQUIRED_CONTROLS:
        c = _need(ctrl, name, "controls")
        if not isinstance(c, dict) or not isinstance(c.get("pass"), bool):
            raise OutcomeRefusal(f"controls[{name!r}] must be {{'pass': bool}}")
        rows[name] = c["pass"]
        if not c["pass"]:
            bad.append(name)
    for t in SEEDS:
        if pp[t]["failed_controls"] or pp[t]["status"] != "OK":
            bad.append(f"pair {t}: status {pp[t]['status']!r}, failed {pp[t]['failed_controls']}")
    return {"holds": not bad, "failed": bad, "controls": rows, "echo_beside": (controls.get("C-ECHO") if isinstance(controls, dict) else None),
            "rule": "every sec. 6.3 control reads its known value; a failed control means no HIER-1 verdict (sec. 3.1 H4)"}


# ---------------------------------------------------------------------------------------------------------------------- convergence guard
def _snap(conv, t, a, step):
    s = _need(_need(_need(_need(conv, t, "convergence"), a, f"convergence[{t}]"), step, f"convergence[{t}][{a}]"), "s0", f"convergence[{t}][{a}][{step}]")
    s1 = _need(conv[t][a][step], "s1", f"convergence[{t}][{a}][{step}]")
    return _num(s, f"convergence[{t}][{a}][{step}].s0"), _num(s1, f"convergence[{t}][{a}][{step}].s1")


def convergence_guard(conv) -> dict:
    """sec. 3.2 (ADOPTED): slope = mean-PDMS(EMA 21,837) - mean-PDMS(EMA 18,717) (mean over the two inference seeds, PDMS x100). Trips at EITHER pair iff
    slope_F - slope_H > the S3 sample F_inf, the max over the four runs of A1X-C's definition (mean over the supplied snapshots of |s0 - s1|)."""
    slopes, f_inf_runs = {}, {}
    for t in SEEDS:
        sl = {}
        for a in ("H", "F"):
            a0, a1 = _snap(conv, t, a, SNAP_A), _snap(conv, t, a, SNAP_B)
            sl[a] = (a1[0] + a1[1]) / 2.0 - (a0[0] + a0[1]) / 2.0
            f_inf_runs[f"{a}_{t}"] = (abs(a0[0] - a0[1]) + abs(a1[0] - a1[1])) / 2.0
        slopes[t] = {"slope_H": sl["H"], "slope_F": sl["F"], "F_slope_exceeds_H_by": sl["F"] - sl["H"]}
    thr = max(f_inf_runs.values())
    trips = {t: bool(slopes[t]["F_slope_exceeds_H_by"] > thr) for t in SEEDS}
    return {"tripped": any(trips.values()), "trips_by_pair": trips, "slopes_x100": slopes, "threshold_sample_F_inf_x100": thr, "sample_F_inf_by_run": f_inf_runs,
            "a1xc_sample_F_inf_beside": A1XC_SAMPLE_F_INF_BESIDE, "evaluated": True,
            "rule": "R10-F's slope exceeds R10-H's by more than the sample F_inf at EITHER pair (sec. 3.2 points 2-4)"}


# ---------------------------------------------------------------------------------------------------------------------- STRATEGIC-UNCONVERGED (sec. 9 item 6)
def strategic_unconverged(loss: dict) -> dict:
    """PROPOSED reading of 'still falling by more than its own step-to-step noise at 21,837': over the logged tail, drop = mean(first half) - mean(second half) of ``r10_str``;
    noise = sample std of the step-to-step differences. Flagged iff drop > noise. The OVERALL flag is R10-H's (either training seed); R10-F's is reported beside."""
    per = {}
    for t in SEEDS:
        for a in ("H", "F"):
            v = _need(_need(loss, t, "strategic_loss"), a, f"strategic_loss[{t}]")
            if not isinstance(v, list) or len(v) < MIN_LOSS_TAIL:
                raise OutcomeRefusal(f"strategic_loss[{t}][{a}] needs a logged tail of >= {MIN_LOSS_TAIL} values")
            x = [_num(e, f"strategic_loss[{t}][{a}]") for e in v]
            h = len(x) // 2
            drop = sum(x[:h]) / h - sum(x[len(x) - h:]) / h
            d = [x[k + 1] - x[k] for k in range(len(x) - 1)]
            md = sum(d) / len(d)
            noise = math.sqrt(sum((e - md) ** 2 for e in d) / (len(d) - 1))
            per[f"{a}_{t}"] = {"drop": drop, "step_noise": noise, "still_falling": bool(drop > noise), "n": len(x)}
    return {"flag": any(per[f"H_{t}"]["still_falling"] for t in SEEDS), "per_run": per,
            "rule": "r10_str still falling by more than its own step-to-step noise at 21,837 (sec. 9 item 6; reading PROPOSED here)"}


# ---------------------------------------------------------------------------------------------------------------------- R10-DD
def cap_guard(slices: dict) -> dict:
    out, trips, under, pi = {}, [], [], []
    if not isinstance(slices, dict) or not slices:
        raise OutcomeRefusal("missing input: cap_slices (R10-H s0 vs A1X-C slice PDMS records)")
    for name, r in slices.items():
        n = int(_need(r, "n", f"cap_slices[{name}]"))
        if n < RR.MIN_N_SLICE:
            under.append(name)
            out[name] = {"n": n, "status": "UNDERPOWERED"}
            continue
        flags = {}
        for i in SEEDS:
            rec = _need(_need(r, "pdms", f"cap_slices[{name}]"), i, f"cap_slices[{name}].pdms")
            if rec.get("status") != "OK":
                raise OutcomeRefusal(f"cap_slices[{name}].pdms.{i}: status {rec.get('status')!r} on a slice with n {n} >= {RR.MIN_N_SLICE}: the CAP GUARD cannot be read")
            flags[i] = sep_flags(rec, f"cap_slices[{name}].pdms.{i}")["below"]
        out[name] = {"n": n, "separated_worse": flags}
        if all(flags.values()):
            trips.append(name)
        if any(flags.values()):
            pi.append({"row": f"{name} PDMS", "n": n, "separated_worse_at": [i for i in SEEDS if flags[i]], "deciding": all(flags.values())})
    return {"holds": not trips, "tripped_slices": trips, "underpowered_slices": under, "slices": out, "pi_list": pi,
            "rule": "R10-H s0 vs A1X-C: not separated worse on any slice with n >= 50 at BOTH inference seeds, slice PDMS (sec. 3.3; ruling D3/D4)"}


def r10_dd(pp: dict, fl: dict, controls: dict, slices: dict, attribution) -> dict:
    mean_h = (fl["PDMS_by_arm_and_training_seed"]["H"]["s0"] + fl["PDMS_by_arm_and_training_seed"]["H"]["s1"]) / 2.0
    dd = pp["s0"]["H_minus_A1XC"]
    d_b = all(dd[i]["above"] for i in SEEDS)
    cg = cap_guard(slices)
    eq = bool(controls["C-EQ"]["pass"])
    holds = bool(mean_h >= DD_TARGET and d_b and cg["holds"] and eq)
    res = {"D_a": {"holds": bool(mean_h >= DD_TARGET), "mean_H_over_training_seeds_x100": mean_h, "target": DD_TARGET, "class": "PUBLISHED target (arXiv 2411.15139, as cited by G-REFCV10-1; not re-read)"},
           "D_b": {"holds": d_b, "H_s0_minus_A1XC": {i: dd[i] for i in SEEDS}, "needs": "EQ-A1XC PASS under R10-H s0's tree (C-EQ)", "C_EQ": eq,
                   "note": "one training seed each: a matched comparison at s0 only; R10-H s1 - A1X-C is cross-seed, beside, never deciding",
                   "H_s1_minus_A1XC_beside": {i: pp["s1"]["H_minus_A1XC"][i] for i in SEEDS}},
           "CAP_GUARD": cg, "outcome": "PASS" if holds else "FAIL", "R10_SOTA_91_2_beside": bool(mean_h >= 91.2)}
    if holds:
        res["named_next_arm"] = "none: refcv10 is the programme's first hierarchical model at DD level; the capability verdict per CAPABILITY_CRITERIA.md sec. 0.5"
    else:
        a = (attribution or {}) if isinstance(attribution, dict) else {}
        key = "ep_ttc" if a.get("ep_ttc_misses") else "e_fov" if a.get("e_fov_bound_large") else "g4_trunk" if a.get("g4_trunk") else None
        res["named_next_arm"] = DD_NEXT_FAIL[key] + ("; a CAP trip sends every failing slice to the PI" if not cg["holds"] else "")
    return res


# ---------------------------------------------------------------------------------------------------------------------- the stop rule
def stop_rule(mc) -> dict:
    ks, hd = _need(mc, "K_SHUF", "mechanism_check"), _need(mc, "O_TGP4_headroom", "mechanism_check")
    dec = {i: _need(ks, i, "mechanism_check.K_SHUF") for i in SEEDS}
    for i, v in dec.items():
        if v not in ("DECORATIVE", "LIVE"):
            raise OutcomeRefusal(f"mechanism_check.K_SHUF.{i}: {v!r} is neither DECORATIVE nor LIVE")
    head = {i: _num(_need(hd, i, "mechanism_check.O_TGP4_headroom"), f"mechanism_check.O_TGP4_headroom.{i}") for i in SEEDS}
    fires = bool(all(v == "DECORATIVE" for v in dec.values()) and all(h < STOP_HEADROOM for h in head.values()))
    split = bool(len(set(dec.values())) > 1 or (min(head.values()) < STOP_HEADROOM <= max(head.values())))
    return {"fires": fires, "K_SHUF": dec, "O_TGP4_headroom": head, "split_across_inference_seeds_reported_to_PI": split and not fires,
            "rule": "K-SHUF DECORATIVE at BOTH inference seeds AND O-TGP4 < 1.0 PDMS headroom at both (sec. 2.3 as changed by sec. 9 item 1)"}


def _stop_next(inp) -> str:
    sn = inp.get("stop_next")
    if isinstance(sn, dict) and isinstance(sn.get("fan_has_goal_consistent_candidates"), bool):
        return ("attached hierarchy features (R10-H s0's fan HAS goal-consistent candidates)" if sn["fan_has_goal_consistent_candidates"]
                else "the goal-allocated candidate group (GoalFlow goal-near anchor subset; R10-H s0's fan LACKS goal-consistent candidates)")
    return NEXT["STOPPED-BY-RULE"] + " [the choosing measure R10S3-STOP-NEXT was not supplied: OPEN]"


# ---------------------------------------------------------------------------------------------------------------------- beside-only
def dose_report(dose, pp_ids=SEEDS) -> dict:
    if not isinstance(dose, dict):
        return {"status": "NOT SUPPLIED (no dosed lever admitted, or not read)"}
    lo, hi = (float(dose["band"][0]), float(dose["band"][1])) if isinstance(dose.get("band"), (list, tuple)) and len(dose["band"]) == 2 else (None, None)
    sh = dose.get("shares") or {}
    rows = {k: {"share": v, "in_band": (None if lo is None else bool(lo <= float(v) <= hi))} for k, v in sh.items()}
    pi = [t for t in pp_ids if lo is not None and f"H_{t}" in sh and f"F_{t}" in sh and not rows[f"H_{t}"]["in_band"] and not rows[f"F_{t}"]["in_band"]]
    return {"status": "OK", "band": [lo, hi], "rows": rows, "outside_band_in_BOTH_arms_report_to_PI": pi, "role": "beside only, never a bar (sec. 9 item 3)"}


# ---------------------------------------------------------------------------------------------------------------------- the whole outcome
def compute_outcome(inp: dict) -> dict:
    inp = _load(inp)
    if not isinstance(inp, dict):
        raise OutcomeRefusal("the input must be a dict")
    sealed = S3.CARD_SEALED_SHA256 is not None
    head = {"id": "R10S3_OUTCOME", "schema": SCHEMA, "card": S3.CARD, "card_sealed": sealed, "tier": H4_DEFAULT_TIER, "disclosures": list(DISCLOSURES),
            "mark": None if sealed else "DRAFT-CARD", "evidence_class": "computed from MEASURED read records (paths in the pair records' `inputs`)"}
    stop = stop_rule(_load(_need(inp, "mechanism_check", "inputs")))
    if stop["fires"]:
        return {**head, "stop_rule": stop, "outcome": "STOPPED-BY-RULE", "named_next_arm": _stop_next(inp),
                "note": "R10-F s0 is stopped and the seed-1 pair is not launched; HIER-1 is not decidable (sec. 6.1)", "presentable": bool(sealed and not inp.get("dry_standin")), "status": "OK"}
    pairs = _load(_need(inp, "pairs", "inputs"))
    pp = {t: _check_pair(_load(_need(pairs, t, "pairs")), t) for t in SEEDS}
    controls = _load(_need(inp, "controls", "inputs"))
    h4 = validity(controls, pp)
    fl = floors(pp)
    c12 = clause_h1_h2(pp, fl)
    h3 = family_guard(_load(_need(inp, "families", "inputs")))
    su = strategic_unconverged(_load(_need(inp, "strategic_loss", "inputs")))
    slices = _load(_need(inp, "cap_slices", "inputs"))
    dd = r10_dd(pp, fl, controls, slices, inp.get("attribution") or inp.get("dd_attribution"))
    h1, h2, h3ok, h4ok = c12["H1"]["holds"], c12["H2"]["holds"], h3["holds"], h4["holds"]
    conv = {"evaluated": False, "tripped": None, "reason": "evaluated only when H1-H4 hold (sec. 3.2 point 5)"}
    if h1 and h2 and h3ok and h4ok and not h3["incomplete"]:
        conv = convergence_guard(_load(_need(inp, "convergence", "inputs (needed because H1-H4 hold: the convergence guard must be read)")))
    if not h4ok:
        oc = "FAIL-BUILD"
    elif h3["incomplete"]:
        oc = "INCOMPLETE_FAMILIES"
    elif c12["adverse"]:
        oc = "ADVERSE"
    elif h1 and h2 and not h3ok:
        oc = "NULL (FAMILY-GUARD)"
    elif h1 and h2:
        oc = "PASS-OFF-UNCONVERGED" if conv["tripped"] else "PASS"
    else:
        oc = "NULL"
    nxt = NEXT["NULL+STRATEGIC-UNCONVERGED"] if (oc == "NULL" and su["flag"]) else NEXT[oc]
    res = {**head, "status": "OK", "training_seeds": list(SEEDS), "floors": fl, "H1": c12["H1"], "H2": c12["H2"], "H3": h3, "H4": h4, "convergence_guard": conv,
           "stop_rule": stop, "outcome": oc, "named_next_arm": nxt,
           "named_next_arm_also": ([NEXT["NULL"]] if (oc == "NULL" and su["flag"]) else []),
           "STRATEGIC_UNCONVERGED": su, "R10_DD": dd,
           "beside_only": {"dose": dose_report(inp.get("dose")), "E5_tac_situation_mixing": ({"report": inp["e5"], "role": "reported to the PI, beside, never a bar (sec. 7 item 2, sec. 9)"} if inp.get("e5") is not None
                                                                                                  else {"status": "NOT SUPPLIED"}),
                           "inference_seed_gap_x100": {t: pp[t]["inference_seed_gap_x100"] for t in SEEDS}},
           "pi_list_every_separated_worse_row": {"families": h3["pi_list_separated_worse_rows"], "pdms_H_minus_F_separated_below": [f"{t}/{i}" for t in SEEDS for i in SEEDS if pp[t]["cells"][i]["below"]],
                                                 "guard_metrics_H_minus_F": {k: v for t in SEEDS for k, v in pp[t]["gm_worse"].items()}, "cap_slices": dd["CAP_GUARD"]["pi_list"]}}
    if oc in ("FAIL-BUILD", "INCOMPLETE_FAMILIES"):
        res["verdict_withheld_reason"] = ("a control did not read its known value: no HIER-1 verdict is drawn: " + "; ".join(h4["failed"])) if oc == "FAIL-BUILD" else \
            "a DECIDING family cell is unavailable: HIER-1 is not reported until it is computed (sec. 4)"
        res["R10_DD"] = {**dd, "outcome": "NOT-DECIDED (" + oc + ")"} if oc == "FAIL-BUILD" else dd
    dry = bool(inp.get("dry_standin") or any(pp[t]["dry_standin"] for t in SEEDS))
    res["presentable"] = bool(sealed and not dry and oc not in ("FAIL-BUILD", "INCOMPLETE_FAMILIES"))
    if not sealed:
        res["not_presentable_reason"] = "the S3 card is a DRAFT (r10_s3.CARD_SEALED_SHA256 is None): the outcome is computed and marked DRAFT-CARD"
    if dry:
        res["WARNING"] = "built on STAND-IN data. NOT A RESULT. Never quote."
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="r10_s3_outcome.py", description="the S3 outcome (HIER-1 H1-H4, guards, R10-DD, sec. 6.1 / 6.2 row) from already-computed read records")
    ap.add_argument("--inputs", required=True, help="JSON file of the input record (see the module docstring)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    try:
        res = compute_outcome(json.load(open(a.inputs, encoding="utf-8")))
    except (S3.S3Refusal, ValueError, OSError) as e:
        print(f"[r10_s3_outcome] REFUSED: {e}", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "R10S3_OUTCOME.json")
    json.dump(res, open(path, "w", encoding="utf-8"), indent=1, default=str)
    print(json.dumps({"outcome": res["outcome"], "presentable": res["presentable"], "out": path}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
