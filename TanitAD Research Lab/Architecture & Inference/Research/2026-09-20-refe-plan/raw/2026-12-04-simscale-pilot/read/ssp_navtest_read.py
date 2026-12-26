#!/usr/bin/env python3
"""SSPOOL navtest reader (PREREG_SSPOOL.md 4.3 / 5 / 6; AMENDMENT_1_SSPOOL + NOTE_1).  ADAPTED from level2/navtest/l2_navtest_read.py (untouched).  Mechanics only: it prints every measure of card 4.3 / 5 and every
control of card 6 that the read owns, and DECIDES NOTHING after the numbers: bars and outcomes are typed ONCE below (BARS, OUTCOME_ORDER, outcome_of), before any number is read.

  python ssp_navtest_read.py --p5c-dir <eval/p5c> --out-dir <dir> [--config <json>]      (reads <out-dir>/gate.json, ctrl_det.json, picks.npz and the p5c-stage outputs)

Judged route (card 4.3) = PDMS by TABLE LOOKUP at the pick on the sha-pinned banked C1 64-proposal tables full_C1_s{0,1}of2.jsonl, tier T1 (NAVSIM v1.1, LQR-tracked); CTRL-T checks the pinned harness
(CSV == table at the pick <= 1e-6; pass-1 identity).  Estimator = p5c_read.Boot (paired log-cluster bootstrap over the 136 navtest logs, 10,000 draws, seed 20260927, 95 % percentile).  x100 units.
WHICH VARIANCE EACH INTERVAL ANSWERS: logs = the bootstrap; TRAINING = SS_s1 / F_L2 / F_L2p (through F and R: the bootstrap is blind to it); DEVICE + nondeterminism = D_dev (through F); INFERENCE = zero by
CTRL-DET (argmax, no sampling).  A stage that has not run is PENDING, never a pass.  Any control FAIL = INVALID (numbers descriptive); PENDING with no FAIL = PROVISIONAL and ADOPT is withheld.
D_dev FORM is chosen by the gate (gate.json `d_dev_form`) and STATED in the verdict: 'navtest' only with a VALID Level 2 navtest read, else 'pool' (the OOF analogue, from oof_paired.json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssp_read_common as RC  # noqa: E402
import ssp_regret as RG  # noqa: E402

ctrl, sep, fmt, fmtl, jload = RC.ctrl, RC.sep, RC.fmt, RC.fmtl, RC.jload

# ---------------------------------------------------------------------------------------------- typed ONCE, before any number (card 5)
CARD = "PREREG_SSPOOL.md (sha256 67f8a7d7...) + AMENDMENT_1_SSPOOL (+ NOTE_1) + R1-R8 + Q1-Q9"
F_REFE, GOAL = 0.1158, 94.55
BARS = {"P1": "CI-lo(D0) > 0, D0 = PDMS(SS_s0) - PDMS(comp_0), paired, x100",
        "P2": "D0 >= 2*max(F, F_REFe); F_REFe = 0.1158; comp = C1: F = |PDMS(SS_s0)-PDMS(SS_s1)|; comp = L2p: F = max(F_SS, F_L2, F_L2p, D_dev) (R3, R5, Q8)",
        "G": "none of NC, DAC, TTC, EP, C on SS_s0 is separated worse than comp_0 (CI-hi(delta) < 0)",
        "R": "D1 > 0 with no separated-adverse PDMS or sub-score of SS_s1 against comp_1 (SS_s1 vs L2p_s1 when comp is L2p; vs C1 when comp is C1)",
        "T": "T fires iff mean(D_ttc) > 0 AND CI-lo(mean(D0,i - D_ttc,i)) <= 0 (REGRET-L2 decomposition on the two navtest picks, same draws as D0) (R6)",
        "D": "when comp is a trained comparator, ADOPT also needs CI-lo(PDMS(SS_s0) - PDMS(deployed)) > 0 and none of NC, DAC, TTC, EP, C separated worse vs deployed (deployed = C1, or L2_s0 if Level 2 ADOPTED: Q4)",
        "FAMILIES": "LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC in full, SS_s0 against comp_0, none separated worse on a binding component (A4 sec 3 set)"}
OUTCOME_ORDER = ("INVALID", "NULL-CV", "ADVERSE", "NULL", "SEPARATED-SMALL", "NOT SEPARABLE FROM THE TTC SHIM", "ADOPT")          # precedence, card 5
NEXT = {"INVALID": "fix the failed control under a dated amendment and re-read; no bar moves",
        "SEPARATED-SMALL": "SS_s2, by these bars (card 9)",
        "NOT SEPARABLE FROM THE TTC SHIM": "SS_ttcmask: this recipe with the qfl TTC row weighted 0 on SimScale rows only; one new trainer flag with its G-DVB entry and regression arm; same comparator, same bars (card 9)",
        "ADOPT": "PI decision on option B (full pdm_v1.0-0 round, 613 GB egress) and a planner fine-tune on the union (its own card); SS_s0 becomes C1's read-out via a SPEC amendment + registry row (landed by the MM)"}
SUBS, JUDGED = RC.SUBS, RC.JUDGED
COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress", "ttc": "time_to_collision_within_bound", "c": "comfort", "ddc": "driving_direction_compliance", "pdms": "score"}
NEW = "SSs0"                                             # the p5c-chain arm label of the decision arm
DATA = "E:/Projects/TanitAD/data/refe_navtest"
PROP = "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore"
REAL = {"rehearsal": None, "n_tokens": 12146, "n_logs": 136,
        "tbl": [PROP + "/full_C1_s0of2.jsonl", PROP + "/full_C1_s1of2.jsonl"],
        "tbl_sha": ["9d1239a250c021b89480b0079f2d66ac7b319a3eaee73c80a3deac208b89b42e", "77588849ce5a3080e5ec941f71ba1b52f380fdc04d406849416e8c73c99a99d0"],
        "csv_c1": DATA + "/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv", "csv_c1_sha": "7ae39f85d3c3dc875ccbbb43036f59b03fe953d09f47356ad134dd30e9a49d25",
        "csv_arm": DATA + "/score/refe_stage2_{name}/refe_stage2_{name}.csv", "csv_lines": 12148,
        "pod_run": None,                                # dir with the pod chain's outputs pulled to the dev box ($RUN of ssp_chain.sh: ctrl_repro_pod.json ... run_ss_s0red/ctrl_frozen.json ...)
        "dev_controls": {},                             # {"CTRL-UNION": "path.json", "CTRL-FOLDMAP": ..., "CTRL-LEAK-SS": ..., "CTRL-LABEL-ID": ..., "CTRL-RELABEL-SCOPE"/"-425"/"-COVER"/"-DET": ..., "CTRL-OOFREAL": ..., "CTRL-PASS": ...}
        "oof_paired": None,                             # oof_paired.json of ssp_oof_paired.py (D_dev pool form, section 9 rules)
        "l2_cv": {"s0": "F:/l2_run/cv_select_s0.json", "s1": "F:/l2_run/cv_select_s1.json"},       # Level 2's own selections (F_L2 when its read reports none)
        "l2_read": "F:/l2_run/navtest/out/read_L2.json"}


def sha256_file(p, chunk=1 << 22):
    return RC.sha256_file(p, chunk)


def read_csv(p):
    import csv
    out = {}
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["token"] == "average":
                continue
            if r["valid"] != "True":
                raise SystemExit(f"REFUSED: invalid row {r['token']} in {p}")
            out[r["token"]] = {k: float(r[c]) for k, c in COLS.items()}
    return out


def load_tables(paths):
    T = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                j = json.loads(line)
                T[j["token"]] = {"log": j["log"], "tr": {m: np.asarray(v, float) for m, v in j["tr"].items()}}
    return T


# ---------------------------------------------------------------------------------------------- the pure decision pieces (typed once; tested on synthetic numbers)
def f_terms(gate: dict, lev: dict, f_l2, d_dev) -> dict:
    """Card 5 / R3 / R5 / Q8.  `lev` = {label: {metric: point x100}} for the arms read; f_l2 / d_dev = {'value', 'source'} or None.  -> {F, terms, missing}.
    comp = C1: F = F_SS.  comp = L2p: F = max over the terms that EXIST BY THE CARD; a term the card requires that is unavailable goes to `missing` and F is None (P2 PENDING, never guessed)."""
    terms, missing = {}, []
    if gate["s1_trained"]:
        terms["F_SS"] = abs(lev["ss_s0"]["pdms"] - lev["ss_s1"]["pdms"])
    else:
        missing.append("F_SS (SS_s1 not trained / not read)")
    if gate["comp_is_l2p"]:
        if f_l2 is None:
            missing.append("F_L2 (Level 2's replicate gap)")
        else:
            terms["F_L2"] = float(f_l2["value"])
        if gate["f_terms"]["F_L2p"]:
            if "l2p_s1" in lev:
                terms["F_L2p"] = abs(lev["l2p_s0"]["pdms"] - lev["l2p_s1"]["pdms"])
            else:
                missing.append("F_L2p (L2p_s1 trained but not read)")
        if d_dev is None:
            missing.append("D_dev")
        else:
            terms["D_dev"] = float(d_dev["value"])
    F = None if missing else max(terms.values())
    return {"F": F, "terms": terms, "missing": missing, "F_REFe": F_REFE}


def bars_from_deltas(d0, d1, F):
    """d0 / d1: {metric: {point, lo, hi}} for 'pdms' and SUBS (arm - comp, x100); d1 None when SS_s1 is not read.  F: float or None (-> P2 and R's partner undecidable = None)."""
    p2_bar = None if F is None else 2.0 * max(float(F), F_REFE)
    g_adv = [m for m in JUDGED if d0[m]["hi"] < 0]
    r_adv = None if d1 is None else [m for m in ("pdms",) + JUDGED if d1[m]["hi"] < 0]
    return {"P1": bool(d0["pdms"]["lo"] > 0), "P2": None if p2_bar is None else bool(d0["pdms"]["point"] >= p2_bar), "P2_threshold": p2_bar, "F": F, "G": not g_adv, "G_separated_adverse": g_adv,
            "R": None if d1 is None else bool(d1["pdms"]["point"] > 0 and not r_adv), "R_separated_adverse": r_adv,
            "CI_contains_0": bool(d0["pdms"]["lo"] <= 0 <= d0["pdms"]["hi"]), "ADVERSE_CIhi_lt_0": bool(d0["pdms"]["hi"] < 0)}


def bar_d(dc1: dict, applies: bool) -> dict:
    """Bar D (R2, Q4): SS_s0 against the deployed read-out.  `dc1` = {metric: ci} SS_s0 - deployed, or None when deployed is not computable."""
    if not applies:
        return {"applies": False, "ok": True, "reason": "comp is C1 (the deployed read-out): bar D is the same comparison as P1 / G"}
    if dc1 is None:
        return {"applies": True, "ok": None, "reason": "deployed read-out not computable (Level 2 ADOPTED but no L2_s0 pick in this pass)"}
    adv = [m for m in JUDGED if dc1[m]["hi"] < 0]
    return {"applies": True, "ok": bool(dc1["pdms"]["lo"] > 0 and not adv), "ci_lo_pdms": dc1["pdms"]["lo"], "separated_worse": adv}


def outcome_of(b, *, null_cv, invalid, t_fires, d_ok, families_ok, ctrl_t_pass, pending):
    """Card 5, precedence order.  Returns (outcome, note).  Any None is PENDING: never a pass.  Two failure modes the card names no outcome for (bar D failing, a family separated worse, with P1 P2 G R T all
    clear) are reported as 'NOT ADOPTED (...)' and flagged as a card gap in HANDOFF: ADOPT is simply not met."""
    if invalid:
        return "INVALID", "a control FAILED"
    if null_cv:
        return "NULL-CV", "no step is eligible for SS_s0: navtest is not read for a decision"
    if b["ADVERSE_CIhi_lt_0"] or not b["G"]:
        return "ADVERSE", "CI-hi(D0) < 0" if b["ADVERSE_CIhi_lt_0"] else "G fails: " + ",".join(m.upper() for m in b["G_separated_adverse"])
    if b["CI_contains_0"] or not b["P1"]:
        return "NULL", "the CI of D0 contains 0"
    if b["P2"] is None or b["R"] is None:
        return "PENDING (P1 and G hold)", "P2 / R need F and SS_s1: " + ("F unavailable " if b["P2"] is None else "") + ("SS_s1 not read" if b["R"] is None else "")
    if not (b["P2"] and b["R"]):
        return "SEPARATED-SMALL", "P1 and G hold; " + ", ".join(n for n, v in (("P2", b["P2"]), ("R", b["R"])) if not v) + " fails"
    if t_fires is None:
        return "PENDING (P1, P2, G, R hold)", "clause T not computed"
    if t_fires:
        return "NOT SEPARABLE FROM THE TTC SHIM", "P1, P2, G, R hold and T fires"
    if pending or ctrl_t_pass is None or families_ok is None or d_ok is None:
        return "PENDING (P1, P2, G, R hold, T clear)", "ADOPT withheld: controls / CTRL-T / families / bar D " + ("PENDING" if (pending or ctrl_t_pass is None or families_ok is None or d_ok is None) else "")
    if d_ok is False:
        return "NOT ADOPTED (bar D)", "P1, P2, G, R hold, T clear; SS_s0 is not separated better than / is separated worse than the deployed read-out (card names no outcome: ADOPT not met)"
    if ctrl_t_pass is not True:
        return "INVALID", "CTRL-T"
    if families_ok is not True:
        return "NOT ADOPTED (families)", "P1, P2, G, R hold, T clear, D ok; a family is separated worse or absent (card names no outcome: ADOPT not met)"
    return "ADOPT", "P1, P2, G, R, T clear, D (when it applies), CTRL-T PASS, all four families present and none separated worse"


def next_arm_on_fail(outcome: str, *, cv_ss_s0: dict, pair_s0: dict) -> dict:
    """Card 9, NULL-CV / NULL / ADVERSE: the FIRST rule that matches decides.  Inputs are the card's own evidence: SS_s0's cv_select per_step, the paired OOF block (REGRET-L2, pool T)."""
    steps = {int(s): v["oof_pdms"] for s, v in (cv_ss_s0 or {}).get("per_step", {}).items()}
    if steps and max(steps, key=lambda s: (steps[s], -s)) == max(steps) and max(steps) > 0 and steps[max(steps)] > steps[0]:
        return {"rule": 1, "arm": "SS-SCHEDULE", "why": "SS_s0's OOF PDMS is largest at the last saved step (the table is still rising): matched real-row exposure, ~7,155 steps (card 9 rule 1)"}
    tp = (pair_s0 or {}).get("t_pool_form")
    if tp and tp["D_ttc"]["hi"] < 0:
        return {"rule": 2, "arm": "SS_ttcmask", "why": f"pool REGRET-L2: SS_s0's TTC-charged regret is separated worse than the comparator's (D_ttc CI-hi {tp['D_ttc']['hi']:+.4f} < 0)"}
    if outcome in ("NULL", "ADVERSE") and (cv_ss_s0 or {}).get("eligible_steps"):
        return {"rule": 3, "arm": "DATA-L2", "why": "SS_s0 was CV-eligible and navtest is NULL or ADVERSE: the navtrain -> navtest shift is the defect (a navtest-like pool; a PI download decision)"}
    ep = ((pair_s0 or {}).get("regret_l2") or {}).get("a", {}).get("ep_share")
    if ep is None:
        return {"rule": 4, "arm": None, "why": "REGRET-L2 on the SS_s0 pick is not available (no oof_paired.json): rule 4 undecided"}
    if ep >= 0.25:
        return {"rule": 4, "arm": "EP-HEAD-L2 on the union pool", "why": f"EP share {ep:.3f} >= 25 % (its own card, a GPU decision)"}
    return {"rule": 4, "arm": "new-information levers (VAGT-TRK / D7 / H-VAGT-FCAST-1); the SimScale line closes at this dose; option B is not requested", "why": f"EP share {ep:.3f} < 25 %: the remaining regret is safety-dominated"}


# ---------------------------------------------------------------------------------------------- families (stage outputs, discovered by fixed names; comparator = comp_0)
def families_block(O, R, cmp_name):
    low = "ss_s0"
    fam = {"longitudinal": None, "lateral": None, "tactical": None, "strategic": None}
    adverse = []
    fp = f"{O}/families_{low}/famci_{NEW}_vs_{cmp_name}.json"
    fj = jload(fp)
    if fj:
        fr = (fj.get("frames") or {}).get("executed_tracked")
        for fname in ("longitudinal", "lateral"):
            comps = (fr or {}).get("families", {}).get(fname)
            if not isinstance(comps, dict) or not comps:
                fam[fname] = {"status": "ABSENT", "reason": f"no {fname} components in {fp} (executed_tracked)"}
                continue
            rows, n_ok = {}, 0
            for k, e in comps.items():
                if isinstance(e, dict) and e.get("status") == "OK":
                    dd = e["diff_B_minus_A"]
                    adv = R.entry_adverse(k, e)
                    rows[k] = {"diff_arm_minus_comp": dd, "n_tokens": e.get("n_tokens"), "n_logs": e.get("n_logs"), "separated": sep(dd), "separated_worse": adv}
                    n_ok += 1
                    if adv:
                        adverse.append(f"{fname}:{k}")
                elif isinstance(e, dict):
                    rows[k] = {"status": e.get("status"), "reason": e.get("reason")}
            fam[fname] = {"status": "OK" if n_ok else "NO COMPONENT COMPUTED", "components": rows, "n_computed": n_ok}
    else:
        for fname in ("longitudinal", "lateral"):
            fam[fname] = {"status": "PENDING", "reason": f"NOT RUN: {fp} absent (pass-1 and p5c_families are stages of the read chain)"}
    tact = jload(f"{O}/tactical_{low}.json")
    if tact:
        ca = tact.get("command_adherence", {})
        try:
            ad = ca["paired_C1_minus_x"]["C1-C0"]["turn_active"]["accuracy_delta"]       # p5c_tactical names: C1 = the arm under test, C0 = the comparator seam (see the chain)
            w = bool(ad["hi"] < 0)
            if w:
                adverse.append("tactical:command_adherence.turn_active.accuracy")
            fam["tactical"] = {"status": ca.get("status", "OK"), "command_adherence_accuracy_delta_arm_minus_comp": ad, "separated_worse": w, "goal_setting": (tact.get("goal_setting") or {}).get("status"),
                               "goal_setting_reason": ((tact.get("goal_setting") or {}).get("reason") or "")[:160]}
        except (KeyError, TypeError) as e:
            fam["tactical"] = {"status": "UNDECIDED", "reason": f"tactical json has no paired accuracy delta ({e!r}); command_adherence status {ca.get('status')}"}
    else:
        fam["tactical"] = {"status": "PENDING", "reason": f"NOT RUN: tactical_{low}.json absent"}
    st = jload(f"{O}/strategic_{NEW}_vs_{cmp_name}.json")
    if st:
        try:
            pk = list(st["paired_vs_base"])[0]
            sd = st["paired_vs_base"][pk]["S_DEC"]["turn_active"]
            w = bool(sd["accuracy_delta"]["hi"] < 0)
            if w:
                adverse.append("strategic:S_DEC.turn_active.accuracy")
            goal = {sub: {"n": blk.get("n"), "endpoint_error_m": blk.get("endpoint_error_m"), "route_progress_ratio": blk.get("route_progress_ratio")}
                    for sub, blk in st["paired_vs_base"][pk].get("S_GOAL", {}).items() if isinstance(blk, dict) and "endpoint_error_m" in blk}
            fam["strategic"] = {"status": "OK", "pair": pk, "S_DEC_turn_active_accuracy_delta": sd["accuracy_delta"], "n": sd.get("n"), "separated_worse": w, "S_GOAL": goal}
        except (KeyError, TypeError, IndexError) as e:
            fam["strategic"] = {"status": "UNDECIDED", "reason": f"strategic json shape unexpected ({e!r})"}
    else:
        fam["strategic"] = {"status": "PENDING", "reason": f"NOT RUN: strategic_{NEW}_vs_{cmp_name}.json absent"}
    present = [k for k, v in fam.items() if v and v.get("status") not in ("PENDING", "ABSENT", "UNDECIDED", "NO COMPONENT COMPUTED")]
    any_pending = any(v.get("status") == "PENDING" for v in fam.values())
    ok = None if any_pending else bool(len(present) == 4 and not adverse)
    return {"families": fam, "all_four_present": len(present) == 4, "separated_worse_binding": adverse, "ok": ok, "comparator": cmp_name,
            "binding_components": "longitudinal/lateral: every component with a decidable polarity (p5c_read.entry_adverse); tactical: turn-active command-adherence accuracy; strategic: S_DEC turn-active accuracy"}


# ---------------------------------------------------------------------------------------------- earlier card-6 controls
def _read_pass(path, kind="pass"):
    j = jload(path)
    if j is None:
        return None
    if kind == "pass":
        return bool(j.get("pass") is True)
    if kind == "frozen":
        return bool(j["frozen"]["unchanged"] and j["frozen"]["optimizer_param_ids_in_trunk"] == 0 and j["zg"]["all_nonzero"])
    if kind == "cv":
        return bool((j.get("ctrl_cv") or {}).get("pass") is True)
    if kind == "step0":
        return bool((j.get("step0_recomputed") or {}).get("pass") is True and j.get("ctrl_step0_gain_zero_exactly") is True)
    raise ValueError(kind)


def earlier_controls(cfg, gate):
    C = {}
    run = cfg.get("pod_run")
    pod = [("CTRL-REPRO", "ctrl_repro_pod.json", "pass"), ("CTRL-REPRO-SS", "ctrl_repro_ss_pod.json", "pass"), ("CTRL-JUDGE-ALIGN", "ctrl_judge_align.json", "pass"),
           ("PRE-CHECK-l2p", "pre_check_l2p.json", "pass"), ("PRE-CHECK-ss", "pre_check_ss.json", "pass"), ("PRE-CHECK-judge", "pre_check_judge.json", "pass"),
           ("CTRL-FROZEN-ss_s0red", "run_ss_s0red/ctrl_frozen.json", "frozen"), ("CTRL-FROZEN-l2p_s0red", "run_l2p_s0red/ctrl_frozen.json", "frozen")]
    if gate.get("s1_trained"):
        pod += [("CTRL-FROZEN-ss_s1", "run_ss_s1/ctrl_frozen.json", "frozen")] + ([("CTRL-FROZEN-l2p_s1", "run_l2p_s1/ctrl_frozen.json", "frozen")] if gate["arms"].get("l2p_s1", {}).get("trained") else [])
    for nm, rel, kind in pod:
        p = f"{run}/{rel}" if run else None
        C[nm] = ctrl(None if p is None else _read_pass(p, kind), file=p)
    for lb, v in gate["arms"].items():
        if v.get("trained") and not lb.startswith("l2_"):
            C[f"CTRL-CV-{lb}"] = ctrl(None if not os.path.exists(v["cv_select"]) else _read_pass(v["cv_select"], "cv"), file=v["cv_select"])
            C[f"CTRL-STEP0-{lb}"] = ctrl(None if not os.path.exists(v["cv_select"]) else _read_pass(v["cv_select"], "step0"), file=v["cv_select"])
    for nm in ("red_ss", "red_l2p"):
        r = gate.get(nm)
        C["CTRL-RED-" + nm[4:]] = ctrl(None if not r else bool(r["pass"]), chosen_step=(r or {}).get("chosen_step"), card="the red arm must choose step 0")
    for nm in ("CTRL-UNION", "CTRL-FOLDMAP", "CTRL-LEAK-SS", "CTRL-LABEL-ID", "CTRL-RELABEL-SCOPE", "CTRL-RELABEL-425", "CTRL-RELABEL-COVER", "CTRL-RELABEL-DET", "CTRL-OOFREAL", "CTRL-PASS"):
        p = (cfg.get("dev_controls") or {}).get(nm)
        C[nm] = ctrl(None if p is None else _read_pass(p), file=p)
    return C


# ---------------------------------------------------------------------------------------------- Level 2's replicate gap F_L2 (card 5)
def f_l2_value(cfg, l2state: dict):
    """-> {'value','source','note'} or None.  (1) Level 2's own read when VALID and it reports F; (2) both L2 selections chose step 0 => both arms ARE C1 => the gap is 0 by identity (an INTERPRETATION of 'as Level 2's
    read reports it' when Level 2's read is NULL-CV and reports none: flagged in the verdict and in HANDOFF); else None (P2 PENDING)."""
    j = jload(cfg.get("l2_read"))
    if l2state.get("valid") and j and (j.get("F_abs_pdms_s0_minus_s1") or {}).get("point") is not None:
        return {"value": abs(float(j["F_abs_pdms_s0_minus_s1"]["point"])), "source": "Level 2 navtest read (read_L2.json F_abs_pdms_s0_minus_s1)"}
    cvs = [jload((cfg.get("l2_cv") or {}).get(k)) for k in ("s0", "s1")]
    if all(c is not None for c in cvs) and all(int(c["chosen_step"]) == 0 for c in cvs):
        return {"value": 0.0, "source": "INTERPRETATION: Level 2 NULL-CV (no navtest read); both L2_s0 and L2_s1 chose step 0 = both ARE C1, so their navtest PDMS gap is 0 by identity",
                "note": "the card says 'as Level 2's read reports it'; Level 2's read reports none. UNVERIFIED reading, MM to confirm"}
    return None


# ---------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p5c-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None, help="JSON overriding REAL (rehearsal / tests only); a config with 'rehearsal' set stamps the run REHEARSAL")
    a = ap.parse_args(argv)
    cfg = dict(REAL)
    if a.config:
        cfg.update(json.load(open(a.config, encoding="utf-8")))
    sys.path.insert(0, a.p5c_dir)
    import p5c_read as R
    O = a.out_dir
    os.makedirs(O, exist_ok=True)
    gate = jload(f"{O}/gate.json")
    if gate is None:
        msg = "gate.json absent: the CV gate (ssp_nav_arms.py gate) has not run; nothing computed"
        print("SS-NAVTEST-READ PENDING", msg)
        RC.jdump({"status": "NOT RUN", "reason": msg}, f"{O}/read_SS.json")
        return 2
    cvs0 = jload(gate["arms"]["ss_s0"]["cv_select"])
    pair = jload(cfg.get("oof_paired"))
    pair_s0 = ((pair or {}).get("pairs") or {}).get("s0")
    C = earlier_controls(cfg, gate)
    fails = [k for k, v in C.items() if v["pass"] is False]
    pend = [k for k, v in C.items() if v["pass"] is None and v.get("applicable", True)]
    reh = cfg.get("rehearsal")
    if gate["verdict"] != "ELIGIBLE":
        outcome = "INVALID" if fails else "NULL-CV"
        nxt = ("fix the failed control under a dated amendment and re-read" if fails else
               "card 9, first rule that matches: " + json.dumps(next_arm_on_fail("NULL-CV", cv_ss_s0=cvs0, pair_s0=pair_s0)))
        out = {"instrument": "ssp_navtest_read.py", "card": CARD, "outcome": outcome, "run_stamp": ("REHEARSAL: " + str(reh)) if reh else ("INVALID: " + ",".join(fails) if fails else "VALID (no navtest read)" if not pend else f"PROVISIONAL (controls pending: {','.join(pend)})"),
               "next": nxt, "gate": gate, "controls": C, "note": "SS_s0 is not CV-eligible: the arm IS C1 and navtest is NOT read for a decision (card 4.3 / 5.2); s1 is not trained (R7)"}
        RC.jdump(out, f"{O}/read_SS.json")
        v = f"SS-NAVTEST-READ outcome={outcome} (navtest not read) ss_s0 chosen_step={gate['s0']['step']} eligible={gate['s0']['eligible_steps']} next={nxt}"
        Path(f"{O}/VERDICT_SS.txt").write_text(v + "\n", encoding="utf-8")
        print(v)
        return 0
    # ---- table integrity + tokens
    th = [sha256_file(p) == s for p, s in zip(cfg["tbl"], cfg["tbl_sha"])]
    C["CTRL-TBL-SHA"] = ctrl(all(th), per_shard=th)
    T = load_tables(cfg["tbl"])
    det = jload(f"{O}/ctrl_det.json")
    pk = np.load(f"{O}/picks.npz", allow_pickle=False) if os.path.exists(f"{O}/picks.npz") else None
    C["CTRL-DET"] = ctrl(None if det is None else bool(det["CTRL-DET"]["pass"]), n=None if det is None else det["CTRL-DET"]["n"])
    C["CTRL-IDENTITY"] = ctrl(None if det is None else bool(det["CTRL-IDENTITY"]["pass"]), detail=None if det is None else {k: det["CTRL-IDENTITY"][k] for k in ("n_pick_mismatch", "max_abs_dlogit_vs_banked", "logits_within_tol")})
    C["CTRL-PICK-RECOMPUTE"] = ctrl(None if det is None else bool(det["CTRL-PICK-RECOMPUTE"]["pass"]))
    C["CTRL-SCORER-SET"] = ctrl(None if det is None else bool(det["CTRL-SCORER-SET"]["pass"]))
    cc = (det or {}).get("CTRL-COMP") if det else None
    C["CTRL-COMP"] = ({"pass": None, "applicable": False, "status": "NOT-APPLICABLE", "reason": (cc or {}).get("reason", gate.get("d_dev_form"))} if (cc is not None and cc.get("applicable") is False) or gate["d_dev_form"] != "navtest"
                      else ctrl(None if cc is None else cc["pass"]))
    if pk is None or det is None:
        print("SS-NAVTEST-READ PENDING: ctrl_det.json / picks.npz absent (the seam pass and ssp_nav_arms.py arms have not run)")
        RC.jdump({"status": "NOT RUN", "reason": "seam pass / arms stage absent", "controls": C}, f"{O}/read_SS.json")
        return 2
    tok = [str(t) for t in pk["token"]]
    if set(tok) != set(T) or len(tok) != cfg["n_tokens"]:
        raise SystemExit(f"REFUSED: the seam tokens ({len(tok)}) are not the banked tables' tokens ({len(T)}) / {cfg['n_tokens']}")
    log = [T[t]["log"] for t in tok]
    bt = R.Boot(log)
    n, idx = len(tok), np.arange(len(tok))
    tr = {m: np.stack([T[t]["tr"][m] for t in tok]) for m in COLS}                   # [n, 64] each, 0..1
    comp_is_l2p = bool(gate["comp_is_l2p"])
    ks = {"c1": pk["k_c1_banked"], "ss_s0": pk["k_ss_s0"]}
    for lb in ("ss_s1", "l2p_s0", "l2p_s1", "l2_s0", "l2_s1"):
        if "k_" + lb in pk.files:
            ks[lb] = pk["k_" + lb]
    ks["comp0"] = ks["l2p_s0"] if comp_is_l2p else ks["c1"]
    ks["comp1"] = ks.get("l2p_s1", ks["c1"]) if comp_is_l2p else ks["c1"]
    cmp_name = "L2ps0" if comp_is_l2p else "C1"
    lev = {w: {m: tr[m][idx, k] * 100.0 for m in COLS} for w, k in ks.items()}
    # ---- CTRL-T (c): table at pick == harness CSV (every arm whose seam was built + C1); (b) pass-1 identity for NEW and the comparator
    csv_names = {"c1": None, **{lb: lb for lb in ("ss_s0", "ss_s1", "l2p_s0", "l2p_s1") if lb in gate["scorers"]}}
    csvs = {"c1": cfg["csv_c1"], **{lb: cfg["csv_arm"].format(name=nm) for lb, nm in csv_names.items() if nm}}
    tc, csv_lev = {}, {}
    for w, p in csvs.items():
        if not os.path.exists(p):
            tc[w] = {"status": "PENDING", "reason": f"{p} absent"}
            continue
        lines = sum(1 for _ in open(p, encoding="utf-8"))
        A = read_csv(p)
        if set(A) == set(tok):
            csv_lev[w] = {m: np.array([A[t][m] for t in tok]) * 100.0 for m in COLS}
        mx = max(abs(tr[m][i, ks[w][i]] - A[t][m]) for i, t in enumerate(tok) for m in COLS) if set(A) == set(tok) else None
        tc[w] = {"status": "OK", "csv_lines": lines, "max_abs_table_at_pick_vs_csv": mx, "pass": bool(mx is not None and mx <= 1e-6 and lines == cfg["csv_lines"]), "csv_sha256": sha256_file(p)}
        if w == "c1":
            tc[w]["csv_sha_equal_pinned"] = tc[w]["csv_sha256"] == cfg["csv_c1_sha"]
            tc[w]["pass"] = bool(tc[w]["pass"] and tc[w]["csv_sha_equal_pinned"])
    C["CTRL-T-c"] = ctrl(None if any(v["status"] == "PENDING" for v in tc.values()) else all(v["pass"] for v in tc.values()), items=tc, note="table at the pick == pinned-harness CSV (<= 1e-6): C1 (banked pick, pinned csv sha) and every built arm")
    ids = {}
    for nm in {NEW, cmp_name}:
        j = jload(f"{O}/identity_{nm}.json")
        if j:
            ids[nm] = {"verdict": j["verdict"], "n": j["n_scored"], "bar": j["bar"], "max_abs_diff": max(j["max_abs_diff"].values())}
    C["CTRL-T-b"] = ctrl(None if any(k not in ids for k in (NEW, cmp_name)) else all(v["verdict"] == "PASS" and v["n"] == cfg["n_tokens"] and v["bar"] <= 1e-6 for v in ids.values()), items=ids,
                         note="harness CSV == pass-1 tracked rows (p5c_read_prep identity) for SS_s0 and the comparator; pass-1 not run => PENDING")
    C["CTRL-SET"] = ctrl(bool(n == cfg["n_tokens"] and bt.L == cfg["n_logs"]), n_tokens=n, n_logs=bt.L, expected=[cfg["n_tokens"], cfg["n_logs"]])
    # ---- measures
    d0 = {m: bt.ci(lev["ss_s0"][m] - lev["comp0"][m]) for m in COLS}
    s1_read = gate["s1_trained"] and "ss_s1" in lev
    d1 = {m: bt.ci(lev["ss_s1"][m] - lev["comp1"][m]) for m in COLS} if s1_read else None
    level = {w: {m: bt.ci(v[m]) for m in COLS} for w, v in lev.items()}
    pts = {w: {"pdms": float(np.mean(v["pdms"]))} for w, v in lev.items()}
    # F terms
    l2state = gate.get("level2_read") or {}
    fl2 = f_l2_value(cfg, l2state) if comp_is_l2p else None
    if comp_is_l2p:
        if gate["d_dev_form"] == "navtest":
            l2s0 = jload(cfg.get("l2_read")) or {}
            l2_pt = ((l2s0.get("level") or {}).get("s0") or {}).get("pdms", {}).get("point") if l2s0 else None
            l2_pt = float(l2_pt) if l2_pt is not None else (float(np.mean(lev["l2_s0"]["pdms"])) if "l2_s0" in lev else None)
            dd = None if l2_pt is None else {"value": abs(pts["l2p_s0"]["pdms"] - l2_pt), "source": "navtest form: |PDMS(L2p_s0, this pass) - PDMS(L2_s0, Level 2's read)|"}
        else:
            dp = ((pair or {}).get("d_dev_pool") or {}).get("D_dev_pool")
            dd = None if dp is None else {"value": float(dp), "source": "POOL form: |OOF PDMS(L2p_s0) - OOF PDMS(L2_s0)| from oof_paired.json (no valid Level 2 navtest read)"}
    else:
        dd = None
    FT = f_terms(gate, pts, fl2, dd)
    b = bars_from_deltas(d0, d1, FT["F"])
    # T on the navtest picks (R6)
    lab = {m: tr[m] for m in ("pdms",) + RG.ORDER}
    tcl = RG.t_clause(lab, ks["comp0"], ks["ss_s0"], log, boot=bt)
    # D: the deployed read-out (Q4)
    if comp_is_l2p:
        if l2state.get("adopted"):
            dep = ks.get("l2_s0")
            dname = "L2_s0 (Level 2 ADOPTED)"
        else:
            dep, dname = ks["c1"], "C1"
        dc1 = None if dep is None else {m: bt.ci(lev["ss_s0"][m] - tr[m][idx, dep] * 100.0) for m in COLS}
    else:
        dc1, dname = None, "C1"
    bd = bar_d(dc1, comp_is_l2p)
    bd["deployed"] = dname
    famb = families_block(O, R, cmp_name)
    # ---- validity / outcome
    fails = [k for k, v in C.items() if v["pass"] is False]
    pend = [k for k, v in C.items() if v["pass"] is None and v.get("applicable", True)]
    stamp = ("REHEARSAL: " + str(reh)) if reh else ("INVALID (numbers descriptive): " + ",".join(fails) if fails else (f"PROVISIONAL (controls pending: {','.join(pend)})" if pend else "VALID"))
    ct = (C["CTRL-T-b"]["pass"] and C["CTRL-T-c"]["pass"]) if (C["CTRL-T-b"]["pass"] is not None and C["CTRL-T-c"]["pass"] is not None) else None
    outcome, onote = outcome_of(b, null_cv=False, invalid=bool(fails), t_fires=tcl["T_fires"], d_ok=bd["ok"], families_ok=famb["ok"], ctrl_t_pass=ct, pending=bool(pend))
    adv_names = [m.upper() for m in SUBS + ("pdms",) if d0[m]["hi"] < 0]
    base_out = outcome.split(" (")[0]
    nxt = NEXT.get(base_out) or (json.dumps(next_arm_on_fail(base_out, cv_ss_s0=cvs0, pair_s0=pair_s0)) if base_out in ("NULL", "ADVERSE") else "ADOPT needs the pending controls / families / T first")
    goal_status = "BELOW GOAL" if level["ss_s0"]["pdms"]["point"] < GOAL else "AT/ABOVE GOAL (level half only)"
    sw = {w: int((ks[w] != ks["c1"]).sum()) for w in ("ss_s0", "ss_s1", "comp0") if w in ks}
    out = {"instrument": "ssp_navtest_read.py", "card": CARD, "run_stamp": stamp, "outcome": outcome, "outcome_note": onote, "next": nxt, "outcome_precedence": list(OUTCOME_ORDER), "bars_typed_once": BARS,
           "tier": "T1 (NAVSIM v1.1, LQR-tracked): PDMS by table lookup at the pick on the sha-pinned banked C1 tables; CTRL-T on the pinned harness", "evidence": "MEASURED (this run)", "units": "PDMS and sub-scores x 100",
           "estimator": "paired log-cluster bootstrap, 10,000 draws, seed 20260927, 95 % percentile; answers 'another draw of LOGS' only",
           "variance": {"logs": "the bootstrap (these intervals)", "training": "SS_s1 / F_L2 / F_L2p (through F and R): the bootstrap is blind to it", "device_and_nondeterminism": f"D_dev, {gate['d_dev_form']} form (through F)",
                        "inference": "zero by CTRL-DET (argmax, no sampling)"},
           "n_tokens": n, "n_logs": bt.L, "gate": gate, "comparator": {"comp0": gate["comp0"], "comp1": gate["comp1"], "name": cmp_name}, "switches_vs_c1": sw,
           "D0_ss_s0_minus_comp0": d0, "D1_ss_s1_minus_comp1": d1, "F": FT, "F_L2_source": fl2, "D_dev": dd, "D_dev_form": gate["d_dev_form"], "bars": b, "bar_D": bd, "T": tcl, "goal": GOAL, "goal_status": goal_status,
           "separated_adverse_ss_s0": adv_names, "level": level, "controls": C, "families": famb, "next_arm_on_fail_if_applicable": next_arm_on_fail(base_out, cv_ss_s0=cvs0, pair_s0=pair_s0) if base_out in ("NULL", "ADVERSE") else None,
           "pool_descriptive": ({"paired_oof_delta_pdms": pair_s0["delta_a_minus_b"]["pdms"], "t_pool_form": {k: pair_s0["t_pool_form"][k] for k in ("T_fires", "D_ttc", "Delta0")}} if pair_s0 else "PENDING (no oof_paired.json)"),
           "descriptive_harness_csv_delta": ({w: {m: bt.ci(csv_lev[w][m] - csv_lev["c1"][m]) for m in COLS} for w in csv_lev if w != "c1"} if "c1" in csv_lev else "PENDING (no C1 CSV)")}
    RC.jdump(out, f"{O}/read_SS.json")
    L = [f"SS-NAVTEST-READ ss_s0 vs {cmp_name}  stamp: {stamp}", f"outcome (card 5, precedence {' > '.join(OUTCOME_ORDER)}): {outcome} ({onote})", f"next: {nxt}",
         f"tier T1; n={n} tokens, {bt.L} logs; paired log-cluster bootstrap 10,000 draws seed 20260927 95 % percentile; MEASURED; steps ss_s0={gate['s0']['step']}; comp0={gate['comp0']}; D_dev form: {gate['d_dev_form']}",
         "variance answered: logs = the bootstrap; training = SS_s1 / F_L2 / F_L2p; device = D_dev; inference = zero by CTRL-DET",
         f"D0 = ss_s0 - comp0 PDMS = {fmt(d0['pdms'])}  ({sw.get('ss_s0')} tokens switched vs C1)   D1 = " + (fmt(d1["pdms"]) if d1 else "PENDING (SS_s1 not read)"),
         f"F terms: {json.dumps(FT['terms'], default=float)}  missing {FT['missing']}  F={FT['F']}  P2 threshold {b['P2_threshold']}   F_L2 source: {(fl2 or {}).get('source')}   D_dev source: {(dd or {}).get('source')}",
         f"levels: C1 {fmtl(level['c1']['pdms'])}  ss_s0 {fmtl(level['ss_s0']['pdms'])}  comp0 {fmtl(level['comp0']['pdms'])}   goal {GOAL}: {goal_status}",
         "ss_s0 sub-score deltas vs comp0: " + "  ".join(f"{m.upper()} {fmt(d0[m])}" for m in SUBS),
         f"bars: P1 {b['P1']}  P2 {b['P2']}  G {b['G']} {b['G_separated_adverse']}  R {b['R']} {b['R_separated_adverse']}  T fires {tcl['T_fires']} (D_ttc {fmt(tcl['D_ttc'])}; D0-D_ttc {fmt(tcl['Delta0_minus_D_ttc'])})  D {bd}"]
    for fname in ("longitudinal", "lateral", "tactical", "strategic"):
        v = famb["families"][fname]
        L.append(f"family {fname.upper()}: {v.get('status')} " + (v.get("reason", "") if v.get("status") != "OK" else ""))
        for k, e in (v.get("components") or {}).items():
            L.append(f"    {k}: " + (f"{fmt(e['diff_arm_minus_comp'])} n={e['n_tokens']} logs={e['n_logs']}{' SEPARATED' if e['separated'] else ''}{' WORSE' if e.get('separated_worse') else ''}" if "diff_arm_minus_comp" in e else f"{e.get('status')} {e.get('reason')}"))
    L.append(f"families: all four present {famb['all_four_present']}; separated worse (binding) {famb['separated_worse_binding']}; ok {famb['ok']}")
    L.append("CONTROLS: " + "  ".join(f"{k}={v['status']}" for k, v in C.items()))
    for k, v in C.items():
        L.append(f"  {k}: {json.dumps(v, default=float)[:400]}")
    Path(f"{O}/report_SS.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    v1 = (f"SS-NAVTEST-READ {stamp} n={n} logs={bt.L} D0={fmt(d0['pdms'])} D1={fmt(d1['pdms']) if d1 else 'PENDING'} F={FT['F']} D_dev_form={gate['d_dev_form']} outcome={outcome} P1={b['P1']} P2={b['P2']} G={b['G']} R={b['R']} "
          f"T={tcl['T_fires']} D={bd['ok']} level={fmtl(level['ss_s0']['pdms'])} {goal_status}; controls " + ",".join(f"{k}={v['status']}" for k, v in C.items()))
    Path(f"{O}/VERDICT_SS.txt").write_text(v1 + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L[:14]))
    print(v1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
