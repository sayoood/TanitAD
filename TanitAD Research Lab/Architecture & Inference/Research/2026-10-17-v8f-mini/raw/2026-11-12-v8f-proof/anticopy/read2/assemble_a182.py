#!/usr/bin/env python3
r"""assemble_a182.py -- ADD182 (ACTCONS-U2-LOWDOSE) assembler, card PREREG_V8F_PROOF_ADD182.md sections 4 to 6, written before any read exists; NOT run on real data by its author.
Derived from assemble_a181.py (itself from assemble_a180.py; neither edited; assemble_a180.py is imported as a module for its shared helpers: strip, maxrel, sha_file, a3_label, a4_label, worse_than_copy_cells, and3, load_floors, load_neg3, the K_* cell keys).
Two arms, BOTH level 2 (cell L2 k5): U2D10_s0 (W 1.66717e-05 = W_U2 / 10, pseudo seed 9038) and U2D30_s0 (W 5.55723e-06 = W_U2 / 30, pseudo seed 9039). Reused banked reads, never recomputed:
  C0R0_s0  ADD157 REUSED/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json (W = 0 point)         C0R0b_s0 ADD157 (floor pair, families)
  U2D3_s0, U2M77_s0  ADD181 A181DIR (anticopy/A181_<RUN>/imag, ceiling/A181_<RUN>/READER_CEILING_L2.json; dose-curve points W 5.55723e-05 and 1.28372e-04, source check vs RESULT_A181.json)
  NEG3_s0  ADD179 (bar 5 source, RESULT_A179.json bar5)                                           U2_s0    ADD180 A180DIR/anticopy/A180_U2_s0/imag/RESULT_IMAG_s<seed of A180_U2_s0>.json + ceiling/A180_U2_s0/READER_CEILING_L2.json (dose-curve point W 1.66717e-04)
Inputs (READ_DIR = $A182_READ_DIR or C:/Users/Admin/v8proof_reads_a182): anticopy/A182_<RUN>/imag/RESULT_IMAG_s<P>.json, anticopy_r1/A182_<RUN>/R1_RESULT.json, anticopy/r3/imag/RESULT_IMAG_s9008.json, ceiling/A182_<RUN>/READER_CEILING_L2.json,
  ceiling/A157_C0R0_s0/READER_CEILING_L2.json, fam/read/acfam_a182/READ_ACFAM.json (bar 3 pairs U2D10-C0R0, U2D30-C0R0, floor pair beside), fam/read/hw_a182/RESULT_HEADWAY.json (beside), beside/OWN_PROBE_READ_A182.json (own u-probe readings, beside),
  trainer: C:/Users/Admin/v8proof_runs/A182_<RUN>/{selfcheck.json, PASS.json, RUN_RECORD.json, train_log.jsonl}; build: actcons180/probe/PROBE180_U2_RH_s0.pt, U2PROBE180_s0.json, next_arms/a182code/PROBES_ADD182.json.
Bars (card section 5, as ADD180 section 5 for U2; X in U2D10_s0, U2D30_s0; C0R0 = C0R0_s0): 1 response (A4 L2 k5 lead-gap slope s_X lower bound > 0 AND s_X / c*_X in [0.5, 1.5], c*_X from the arm's own extraction); 2 level kept (no lead_gap / speed A3 cell at levels 1 and 2 WORSE-THAN-COPY,
  and the A3 lead_gap skill at L1 k10 and L2 k5 not separated worse than C0R0_s0's); 3 cost (no family cell separated worse than C0R0_s0); 4 floor (s_X - s_C0R0_s0 above 0.257 at L2 k5); 5 regression (NEG3_s0 slope below C0R0_s0's by more than 0.257).
Names per arm: ACTCONS-U2L-PASS; else -INVALID (a control or bar 5), -FAIL-COST, -FAIL-LEVEL, -FAIL-RESPONSE, in that order. Suffix -WRONG-SIGN when s_X < 0 and suffix -OVER when s_X / c*_X > 1.5 are attached to every FAIL name (not to INVALID or a PENDING line);
  instrument decision of ADD182, differing from ADD180's (which attached -WRONG-SIGN to FAIL-RESPONSE only): the card sentence is general, and the flags are always printed beside as well.
A name is written only when no EARLIER check is pending; otherwise a PENDING line shows the first failing check so far.
New beside items: the dose curve s(W) over the six points W in {0 (C0R0_s0), 5.55723e-06 (U2D30), 1.66717e-05 (U2D10), 5.55723e-05 (U2D3, ADD181), 1.28372e-04 (U2M77, ADD181), 1.66717e-04 (U2_s0, ADD180)} with intervals; the mechanism prediction read (beside/ADAM_SAT_A182.json, ratio / prediction in [0.75, 1.25]); each arm's own u-probe reading; the family cells of each arm beside the floor pair C0R0b - C0R0.
Committed consequences of card section 5 (printed as "fired"): see consequences(). New control: the built W of the two runs differ by the factor 30 / 10 = 3 (relative 1e-4), read from each run's selfcheck levers (a swapped argv reads INVALID).
Writes READ_DIR/RESULT_A182.json and VERDICT_A182.md."""
import importlib.util, io, json, math, os, sys
import numpy as np

V = "F:/TanitAD-scratch/v8proof"
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("assemble_a180_base", V + "/anticopy/read2/assemble_a180.py")
B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)

OUT = os.environ.get("A182_READ_DIR", "C:/Users/Admin/v8proof_reads_a182")
REUSED = os.environ.get("A182_REUSED_DIR", "C:/Users/Admin/v8proof_reads_a157")
A179 = os.environ.get("A182_A179_DIR", "C:/Users/Admin/v8proof_reads_a179")
A180D = os.environ.get("A182_A180_DIR", "C:/Users/Admin/v8proof_reads_a180")
A181D = os.environ.get("A182_A181_DIR", "C:/Users/Admin/v8proof_reads_a181")
RUNS = os.environ.get("A182_RUNS_DIR", "C:/Users/Admin/v8proof_runs")
ADD155 = V + "/wua/results/RESULT_IMAG_s0.json"
PROBE_DIR = os.environ.get("A182_PROBE_DIR", V + "/actcons180/probe")
PROBES_JSON = os.environ.get("A182_PROBES_JSON", V + "/next_arms/a182code/PROBES_ADD182.json")
PROBES181_JSON = os.environ.get("A182_PROBES181_JSON", V + "/next_arms/a181code/PROBES_ADD181.json")
ADAM_SAT_JSON = os.environ.get("A182_ADAM_SAT_JSON", OUT + "/beside/ADAM_SAT_A182.json")
RUNLIST = ["U2D10_s0", "U2D30_s0"]
REUSED181 = ["U2M77_s0", "U2D3_s0"]          # ADD181 arms: dose-curve points read from the ADD181 reads folder (their labels sit between ADD180 and ADD182 in the pseudo-seed order)
PSEUDO = list(B.PSEUDO) + ["A181_" + r for r in REUSED181] + ["A182_" + r for r in RUNLIST]
SEED = lambda label: 9000 + PSEUDO.index(label)
W_ARM = {"U2D10_s0": 1.66717e-05, "U2D30_s0": 5.55723e-06}
W_U2 = 1.66717e-04
W_REUSED = {"U2D3_s0": 5.55723e-05, "U2M77_s0": 1.28372e-04}
MECH_PRED = {"U2D10_s0": 1.33, "U2D30_s0": 1.04}      # card section 5: predictors.1 sqrt(v) ratio to C0R0_s0, sqrt(1 + (52,700 W)^2)
MECH_BAND = (0.75, 1.25)                                # met when ratio / prediction lies in it (within 25 %)
MECH_GROUP = "predictor_L2"                             # predictors.1 in adam_sat182.py
W_RATIO = 3.0                       # 30 / 10
W_RATIO_TOL = 1e-4                  # relative
PROBE_SHA_PREFIX = "03c9abe3"
K2 = B.K_A4_L2
K3_L1, K3_L2 = B.K_A3_L1GAP, B.K_A3_L2GAP
BAND = (0.084, 0.252)               # card section 1: the s band that makes bar 1 satisfiable (ESTIMATED)
RATIO_BAND = B.RATIO_BAND
CEIL_CARD_L2 = B.CEIL_CARD[2]
FLOOR_CARD_L2 = B.FLOOR_CARD[2]
J = B.J
PREFIX = "ACTCONS-U2L-"
BASES = ("INVALID", "FAIL-COST", "FAIL-LEVEL", "FAIL-RESPONSE")
S_OF = lambda R, k=K2: None if R is None else R["A4"][k]["slope"]


# ---------------------------------------------------------------- decision (pure)
def arm_name(first_fail, pending, s_x, ratio):
    if first_fail is None and not pending:
        return PREFIX + "PASS"
    if pending:
        return None
    suf = ""
    if first_fail != "INVALID":
        if s_x is not None and s_x < 0: suf += "-WRONG-SIGN"
        if ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]: suf += "-OVER"
    return PREFIX + first_fail + suf


def decide_arm(arm, imag, ceil, fam, controls_ok, floor, neg3):
    g = imag.get(arm); ref = imag.get("C0R0_s0")
    have = g is not None and ref is not None
    b = {"complete_inputs": have, "level": 2, "cell": K2, "W": W_ARM[arm]}
    s_x, s_c = S_OF(g), S_OF(ref)
    c = (ceil or {}).get(arm)
    ratio = None
    if g is None or c is None:
        b["bar1"] = {"slope": s_x, "ceiling": c, "pass": None, "band": list(RATIO_BAND)}
    else:
        c4 = g["A4"][K2]; ratio = c4["slope"] / c if c else float("nan")
        lb, inb = bool(c4["ci"][0] > 0), bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1])
        b["bar1"] = {"slope": c4["slope"], "ci": c4["ci"], "ceiling": c, "ratio_s_over_cstar": ratio, "lower_bound_positive": lb, "ratio_in_band": inb, "pass": bool(lb and inb), "band": list(RATIO_BAND)}
    if have:
        worse, keys = B.worse_than_copy_cells(g)
        sw = {kk: bool(g["A3"][kk]["ci"][1] < ref["A3"][kk]["ci"][0]) for kk in (K3_L1, K3_L2)}
        b["bar2"] = {"worse_than_copy_cells": worse, "cells_checked": keys, "A3_skill_L1k10_L2k5_lead_gap": {kk: g["A3"][kk]["skill"] for kk in sw}, "C0R0_skill": {kk: ref["A3"][kk]["skill"] for kk in sw},
                     "separated_worse_than_C0R0": sw, "pass": (not worse) and not any(sw.values())}
        b["A4_uncalibrated_ADD155_label_beside"] = B.a4_label([g["A4"][K2]])
        b["A4_L1_cell_beside"] = {"cell": B.K_A4_L1, "slope": g["A4"][B.K_A4_L1]["slope"], "ci": g["A4"][B.K_A4_L1]["ci"], "C0R0_s0_slope": ref["A4"][B.K_A4_L1]["slope"]}
    else:
        b["bar2"] = {"pass": None}
    d4 = None if s_x is None or s_c is None else s_x - s_c
    b["bar4"] = {"diff_X_minus_C0R0_s0": d4, "floor": floor, "pass": (None if d4 is None or floor is None else bool(d4 > floor))}
    pr = ((((fam or {}).get("bar3") or {}).get("ADD182") or {}).get("pairs", {})).get(arm.split("_")[0] + "-C0R0")
    st = None if pr is None else pr["bar3"]
    b["bar3"] = {"status": st or "PENDING (no READ_ACFAM)", "separated_worse_cells": (pr or {}).get("separated_worse_cells"), "pass": (False if st == "FAIL" else (True if st == "PASS" else None))}
    drop = None if not neg3 or neg3.get("neg3") is None or neg3.get("c0r0") is None else neg3["c0r0"] - neg3["neg3"]
    b5 = None if drop is None else bool(drop > B.NEG3_FLOOR_BAR5)
    b["bar5"] = {"NEG3_s0_slope": (neg3 or {}).get("neg3"), "C0R0_s0_slope": (neg3 or {}).get("c0r0"), "drop_C0R0_minus_NEG3": drop, "bar": B.NEG3_FLOOR_BAR5, "pass": b5}
    resp = B.and3(b["bar1"]["pass"], b["bar4"]["pass"])
    chk = [("INVALID", B.and3(controls_ok, b5)), ("FAIL-COST", b["bar3"]["pass"]), ("FAIL-LEVEL", b["bar2"]["pass"]), ("FAIL-RESPONSE", resp)]
    first_fail = None; pending = []
    for nm, v in chk:
        if v is False: first_fail = nm; break
        if v is None: pending.append(nm)
    if pending:                                  # a name needs every EARLIER check decided (the loop stops at the first failing check)
        name = "PENDING (undecided checks: %s)" % ", ".join(pending)
        if first_fail is not None: name += "; first failing so far: %s" % arm_name(first_fail, [], s_x, ratio)
    else:
        name = arm_name(first_fail, [], s_x, ratio)
    b["flags_beside"] = {"wrong_sign": bool(s_x is not None and s_x < 0), "over_1p5": bool(ratio is not None and ratio == ratio and ratio > RATIO_BAND[1]), "s_over_cstar": ratio}
    return b, name, first_fail, pending


def dose_curve(imag, ceil):
    """s(W) at A4 L2 k5 over the six doses W in {0, W/30, W/10, W/3, 0.77 W, W}; each point carries its slope, interval, c* (where read) and the source"""
    pts = []
    for lab, arm, w, src in (("C0R0_s0", "C0R0_s0", 0.0, "ADD157 (reused)"), ("U2D30_s0", "U2D30_s0", W_ARM["U2D30_s0"], "ADD182"), ("U2D10_s0", "U2D10_s0", W_ARM["U2D10_s0"], "ADD182"),
                             ("U2D3_s0", "U2D3_s0", W_REUSED["U2D3_s0"], "ADD181 (reused)"), ("U2M77_s0", "U2M77_s0", W_REUSED["U2M77_s0"], "ADD181 (reused)"), ("U2_s0", "U2_s0", W_U2, "ADD180 (reused)")):
        R = imag.get(arm)
        if R is None: pts.append({"arm": lab, "W": w, "slope": None, "source": src}); continue
        c4 = R["A4"][K2]; c = (ceil or {}).get(arm)
        pts.append({"arm": lab, "W": w, "slope": c4["slope"], "ci": c4["ci"], "c_star": c, "ratio_s_over_cstar": (c4["slope"] / c if c else None), "source": src, "in_band_0.084_0.252": bool(BAND[0] <= c4["slope"] <= BAND[1])})
    return pts


def interpolate(doses):
    """doses: the dose-curve points (W, s, c*, W = 0 included); each pair adjacent in W whose s crosses the target c* (mean of the pair's c*) -> interpolation of W onto s = c*, linear in log W.
    A pair that contains W = 0 has no log W: it is listed with W_interpolated None and a note (the dose then lies between 0 and the pair's other W)."""
    d = sorted(doses, key=lambda x: x["W"]); out = []
    for a, b in zip(d[:-1], d[1:]):
        cs = [x["c_star"] for x in (a, b) if x.get("c_star") is not None]
        if not cs: continue
        c = float(np.mean(cs))
        if (a["slope"] - c) * (b["slope"] - c) <= 0 and b["slope"] != a["slope"]:
            fr = (c - a["slope"]) / (b["slope"] - a["slope"])
            row = {"pair": [a["arm"], b["arm"]], "c_star_target": c, "W_a": a["W"], "s_a": a["slope"], "W_b": b["W"], "s_b": b["slope"], "fraction_in_log_W": fr}
            if a["W"] > 0 and b["W"] > 0:
                row["W_interpolated"] = float(math.exp(math.log(a["W"]) + fr * (math.log(b["W"]) - math.log(a["W"]))))
            else:
                row["W_interpolated"] = None; row["note"] = "the pair contains W = 0: log W is undefined, so no interpolated W; the dose lies between %.5e and %.5e" % (a["W"], b["W"])
            out.append(row)
    return out


def mechanism_summary(path=None):
    """card section 5 mechanism prediction (beside): predictors.1 sqrt(v) ratio to C0R0_s0 per new arm over its prediction; met when the quotient lies in [0.75, 1.25]. None when the file is absent."""
    path = path or ADAM_SAT_JSON
    if not os.path.exists(path): return None
    arms = J(path).get("arms", {}); out = {}
    for a in RUNLIST:
        e = (arms.get("A182_" + a) or {}).get("ratio_vs_C0R0_s0") or {}
        r = e.get(MECH_GROUP)
        if r is None: out[a] = {"ratio": None, "prediction": MECH_PRED[a], "ratio_over_prediction": None, "met": None}; continue
        q = float(r) / MECH_PRED[a]
        out[a] = {"ratio": float(r), "prediction": MECH_PRED[a], "ratio_over_prediction": q, "met": bool(MECH_BAND[0] <= q <= MECH_BAND[1])}
    out["all_met"] = (None if any(out[a]["met"] is None for a in RUNLIST) else all(out[a]["met"] for a in RUNLIST))
    return out


def consequences(names, firsts, bars, pend_any, dose, own, mech=None, fambeside=None):
    """card section 5 committed consequences; returns the fired list in card order (INVALID first and exclusive: no dose moves).
    mech: mechanism_summary() or None when ADAM_SAT_A182.json is absent (then the -OVER consequences print PENDING-MECHANISM-READ and do not fire); fambeside: family_beside() (the FAIL-COST floor cases)."""
    fired = []
    if pend_any:
        return [{"id": "UNDECIDED", "text": "a check is pending: no consequence is decided until every name is written"}]
    inv = [a for a in RUNLIST if firsts[a] == "INVALID"]
    if inv:
        return [{"id": "INVALID", "arms": inv, "text": "the reader or the build is fixed first; no dose moves"}]
    passes = [a for a in RUNLIST if names[a] == PREFIX + "PASS"]
    if len(passes) == 2:
        fired.append({"id": "BOTH-PASS", "carry": "U2D30_s0", "W": W_ARM["U2D30_s0"], "text": "the lower W (U2D30) is carried; replicate at RH_s1 and RH_s2 (u fitted per base), own note; the U2 term is the world-model term of the scaled-run candidate"})
    elif len(passes) == 1:
        a = passes[0]
        fired.append({"id": "ONE-PASS", "carry": a, "W": W_ARM[a], "text": "that W is the level-2 term's dose; replicate at RH_s1 and RH_s2 (u fitted per base), own note; PASS is PENDING until replicated"})
    else:
        pts = [p for p in dose if p.get("slope") is not None]
        if len(pts) < len(dose):
            fired.append({"id": "UNDECIDED-DOSE-CURVE", "missing": [p["arm"] for p in dose if p.get("slope") is None], "text": "a reused dose-curve point is absent: the bracket consequence cannot be decided; coordinator decides"})
        else:
            below = [p["arm"] for p in pts if p["slope"] < BAND[0]]; above = [p["arm"] for p in pts if p["slope"] > BAND[1]]
            if below and above:
                ip = interpolate(pts); usable = [r for r in ip if r.get("W_interpolated") is not None]
                fired.append({"id": "BRACKET-INTERPOLATE", "below_0.084": below, "above_0.252": above, "interpolations": ip, "next_W": (usable[0]["W_interpolated"] if usable else None),
                              "text": "the next dose is the interpolation of the bracketing pair onto s = c*, linear in log W, own note"
                                      + ("" if ip else "; NO ADJACENT PAIR CROSSES c* (non-monotone): no interpolation, coordinator decides")
                                      + ("; the crossing pair contains W = 0 (log W undefined): no interpolated W, coordinator decides" if ip and not usable else "")})
    for a in RUNLIST:
        r = (bars[a]["bar1"] or {}).get("ratio_s_over_cstar")
        if r is not None and RATIO_BAND[0] <= r <= RATIO_BAND[1] and bars[a]["bar2"].get("pass") is False:
            fired.append({"id": "IN-BAND-FAILS-BAR2", "arm": a, "ratio": r, "text": "the level cost travels with the response itself; the next lever is the vector (direction-space) target of ADD180 section 8 Q2, own card"})
    over = {a: names[a].endswith("-OVER") for a in RUNLIST}
    if all(over.values()):
        if mech is None or mech.get("all_met") is None:
            fired.append({"id": "PENDING-MECHANISM-READ", "arms": list(RUNLIST), "text": "both arms are -OVER; which consequence fires depends on the mechanism prediction read (beside/ADAM_SAT_A182.json), which is absent or incomplete: nothing fires until it is read"})
        elif mech["all_met"]:
            fired.append({"id": "BOTH-OVER-MECH-MET", "mechanism": mech, "text": "the response does not follow the step size even where W sets it; the direction itself carries the over-response, and the next lever is the vector (direction-space) target of ADD180 section 8 Q2, own card"})
        else:
            fired.append({"id": "BOTH-OVER-MECH-MISSED", "mechanism": mech, "text": "the optimizer account is re-measured first (per-parameter census, both checkpoints and C0R0b_s0), no dose moves"})
    for a in RUNLIST:
        if names[a].startswith(PREFIX + "FAIL-COST"):
            fb = (fambeside or {}).get(a)
            rows = None if fb is None else fb["separated_worse"]
            if not rows or any(r["abs_D_within_floor"] is None for r in rows):
                fired.append({"id": "FAIL-COST-FLOOR-UNREAD", "arm": a, "text": "not promoted; the floor pair's |D| is not available on every separated-worse cell: neither floor case can be decided, coordinator decides"})
            elif all(r["abs_D_within_floor"] for r in rows):
                fired.append({"id": "FAIL-COST-WITHIN-FLOOR", "arm": a, "separated_worse_cells": [r["cell"] for r in rows],
                              "text": "not promoted; every separated-worse cell's |D| lies inside the floor pair's |D| on that cell: the next card replicates this arm and C0R0_s0 at a second training seed (two-seed floor, H-ESTIM-SEED-1)"})
            else:
                out_cells = [r["cell"] for r in rows if not r["abs_D_within_floor"]]
                fired.append({"id": "FAIL-COST-OUTSIDE-FLOOR", "arm": a, "separated_worse_cells": [r["cell"] for r in rows], "cells_outside_floor": out_cells, "families": sorted({c.split(":")[0] for c in out_cells}),
                              "text": "not promoted; at least one separated-worse cell lies outside the floor pair's |D|: that family decides the next card"})
    if not fired:
        fired.append({"id": "NONE-COMMITTED", "text": "no committed consequence matches this combination (for example every dose off the band on one side); coordinator decides, nothing is invented here"})
    return fired


def decide(imag, ceil, fam, controls_ok, floors, neg3, own=None, hw=None, mech=None):
    """imag: {arm: RESULT_IMAG or None} for U2D10_s0, U2D30_s0, C0R0_s0 and (dose curve) U2D3_s0, U2M77_s0, U2_s0; ceil: {arm: c*}; fam: READ_ACFAM-like dict; controls_ok: {arm: True/False/None}; floors: {2: floor}; neg3: {"neg3","c0r0"};
    own: {arm: {"slope","ci","on_target"}}; mech: mechanism_summary() or None. Pure; the tests drive it with planted inputs."""
    out = {"bars": {}, "names": {}, "first_fail": {}, "floors": floors}
    pend_any = False
    for arm in RUNLIST:
        b, name, ff, pend = decide_arm(arm, imag, ceil, fam, (controls_ok or {}).get(arm), (floors or {}).get(2), neg3)
        out["bars"][arm] = b; out["names"][arm] = name; out["first_fail"][arm] = ff
        if name.startswith("PENDING"): pend_any = True
    out["dose_curve"] = dose_curve(imag, ceil)
    fb = family_beside(fam) if fam else None
    out["consequences"] = consequences(out["names"], out["first_fail"], out["bars"], pend_any, out["dose_curve"], own, mech, fb)
    out["mechanism_prediction_beside"] = mech if mech is not None else "NOT READ (beside/ADAM_SAT_A182.json absent)"
    out["headway_beside"] = ("read" if hw else "not read")
    return out


# ---------------------------------------------------------------- controls
def build_controls(probe_dir=None, probes_json=None, probes181_json=None):
    probe_dir = probe_dir or PROBE_DIR; probes_json = probes_json or PROBES_JSON; probes181_json = probes181_json or PROBES181_JSON
    import torch
    pj = J(probes_json); fn = "PROBE180_U2_RH_s0.pt"; pf = f"{probe_dir}/{fn}"; exist = os.path.exists(pf)
    C = {a: {} for a in RUNLIST}
    lp = torch.load(pf, map_location="cpu", weights_only=False) if exist else None
    up = f"{probe_dir}/U2PROBE180_s0.json"
    u = J(up) if os.path.exists(up) else None
    for a in RUNLIST:
        c = C[a]
        c["probe_file_sha_equals_PROBES_ADD182"] = bool(exist and B.sha_file(pf) == pj["probes"].get(a))
        c["probe_sha_is_03c9abe3"] = bool(str(pj["probes"].get(a, "")).startswith(PROBE_SHA_PREFIX))
        c["probes_json_level_2"] = pj.get("level", {}).get(a) == 2
        c["probes_json_W_equals_card_section_2"] = abs(float(pj["w"][a]) / W_ARM[a] - 1.0) <= 1e-6
        c["probes_json_W_is_factor_times_parent"] = abs(float(pj["w"][a]) / float(pj["w_parent"]["U2_s0"]) - float(pj["factor"][a])) <= 1e-4
        c["probe_meta_base_sha256_equals_RH_s0"] = bool(lp is not None and lp["meta"].get("base_sha256") == B.RH_SHA)
        c["probe_b_zero_and_form_u_response_direction"] = bool(lp is not None and float(lp["b"]) == 0.0 and lp["meta"].get("probe_form") == "u_response_direction")
        c["probe_norm_equals_build_record"] = bool(lp is not None and u is not None and abs(float(lp["w"].double().norm()) - float(u["norm_w_probe180_U2"])) <= 1e-4 * float(u["norm_w_probe180_U2"]))
        c["probe_sha_equals_ADD180_build_record"] = bool(u is not None and u.get("probe_sha256") == pj["probes"].get(a))
    ok181 = os.path.exists(probes181_json) and B.sha_file(probes181_json) == pj.get("sources", {}).get("PROBES_ADD181.json")
    for a in RUNLIST:
        C[a]["probes_add181_source_sha_equals_file"] = bool(ok181)
        C[a]["PASS"] = all(v is True for k, v in C[a].items() if k != "PASS")
    exp = {"files": {a: pj["probes"].get(a) for a in RUNLIST}, "W": {a: float(pj["w"][a]) for a in RUNLIST}}
    return C, exp


def run_controls(runs_dir, exp):
    C = {}
    for r in RUNLIST:
        d = f"{runs_dir}/A182_{r}"
        e = {"present": all(os.path.exists(f"{d}/{n}") for n in ("selfcheck.json", "PASS.json", "RUN_RECORD.json", "train_log.jsonl"))}
        if e["present"]:
            sc = J(f"{d}/selfcheck.json"); lv = sc["levers"]; ini = lv["init_ckpt"]; pas = J(f"{d}/PASS.json"); rr = J(f"{d}/RUN_RECORD.json")
            terms = (sc.get("live") or {}).get("terms") or {}
            e["selfcheck_declared_vs_built_PASS"] = sc.get("declared_vs_built") == "PASS" and (sc.get("live") or {}).get("pass") is True
            e["glive_terms_finite"] = bool(terms) and all(math.isfinite(float(v)) for v in terms.values()) and not (sc["live"].get("missing_terms")) and not (sc["live"].get("unexpected_terms"))
            e["PASS_json_pass"] = pas.get("PASS") is True and pas.get("run") == r
            e["run_record_argv_equals_PASS"] = rr.get("argv_sha256") == pas.get("argv_sha256") and rr.get("run") == r
            e["init_step0_equals_RH"] = bool(ini["sha256"] == B.RH_SHA and ini["n_mismatch_after_load"] == 0 and ini["applied"] is True)
            e["dagger_p_zero"] = lv.get("dagger_p") == 0.0
            rows = [json.loads(l) for l in io.open(f"{d}/train_log.jsonl", encoding="utf-8") if l.strip()]
            has = [("act_cons" in x, "act_cons_n" in x) for x in rows]
            want_sha, want_w = exp["files"].get(r), exp["W"].get(r)
            e["w_act_cons_equals_section_2_W"] = lv.get("w_act_cons") == want_w and abs(float(lv.get("w_act_cons", 0)) / W_ARM[r] - 1.0) <= 1e-6
            e["probe_sha_declared"] = lv.get("act_cons_probe_sha256") == want_sha and pas.get("probe_sha256") == want_sha
            e["logs_act_cons_finite"] = bool(rows) and all(a and b for a, b in has) and all(math.isfinite(float(x["act_cons"])) and math.isfinite(float(x["act_cons_n"])) for x in rows)
            ap = sc.get("act_cons_probe", {}); built = sc.get("act_cons", {})
            e["selfcheck_n_valid_positive"] = bool(ap.get("n_valid", 0) > 0)
            e["grad_abs_sum_elsewhere_exactly_zero"] = ap.get("grad_abs_sum_elsewhere") == 0.0
            e["all_invalid_control_exactly_zero_no_graph"] = ap.get("control_all_invalid_term") == 0.0 and ap.get("control_all_invalid_has_graph") is False
            e["act_cons_probe_pass"] = ap.get("pass") is True
            e["grad_norms_positive_L2_predictor_macro_actembed"] = bool(ap.get("grad_norm_predictor_L2", 0) > 0 and ap.get("grad_norm_macro_L2", 0) > 0 and ap.get("grad_norm_act_embed", 0) > 0)
            e["no_level1_reach_key"] = "grad_norm_predictor_L1" not in ap
            e["built_record_level2_k5"] = bool(built.get("level") == 2 and built.get("l2_k") == 5)
            e["levers_declare_level_2_or_default"] = lv.get("act_cons_level") in (None, 2)
            e["u2_probe_sha_is_03c9abe3"] = str(lv.get("act_cons_probe_sha256", "")).startswith(PROBE_SHA_PREFIX)
            e["PASS"] = all(v is True for k, v in e.items() if k not in ("present", "PASS"))
        C[r] = e
    return C


def w_ratio_control(runs_dir):
    """card section 6 (new): the built W of the two runs differs by 30 / 10 = 3 (relative 1e-4); read from each run's selfcheck levers. None while a selfcheck is absent."""
    w = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A182_{r}/selfcheck.json"
        w[r] = float(J(p)["levers"]["w_act_cons"]) if os.path.exists(p) else None
    if any(v is None for v in w.values()): return {"built_W": w, "pass": None, "note": "selfcheck absent for a run"}
    ratio = w["U2D10_s0"] / w["U2D30_s0"]; rel = abs(ratio - W_RATIO) / W_RATIO
    return {"built_W": w, "ratio_U2D10_over_U2D30": ratio, "expected": W_RATIO, "relative_difference": rel, "tolerance": W_RATIO_TOL, "pass": bool(rel <= W_RATIO_TOL)}


def reader_controls(out_dir=None):
    out_dir = out_dir or OUT
    R = {}; r1, c9 = {}, {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy_r1/A182_{r}/R1_RESULT.json"
        r1[r] = (J(p)["pass"] if os.path.exists(p) else None)
        p = f"{out_dir}/anticopy/A182_{r}/imag/RESULT_IMAG_s{SEED('A182_' + r)}.json"
        c9[r] = (all(abs(v) <= 1e-12 for v in J(p)["controls"]["c9_zero_offset_maxabs"].values()) if os.path.exists(p) else None)
    R["r1_copylast_exact_zero_per_arm"] = r1; R["r2_c9_zero_offset_all_zero_per_arm"] = c9
    p3 = f"{out_dir}/anticopy/r3/imag/RESULT_IMAG_s9008.json"
    if os.path.exists(p3) and os.path.exists(ADD155):
        m = B.maxrel(B.strip(J(p3)), B.strip(J(ADD155))); R["r3_RH_s0_reread_vs_ADD155"] = {"max_rel_diff": m, "tolerance": 1e-9, "pass": bool(m <= 1e-9)}
    else:
        R["r3_RH_s0_reread_vs_ADD155"] = {"pass": None, "note": "r3 result or ADD155 reference absent"}
    return R


def load_ceilings(out_dir=None, a180_dir=None, a181_dir=None):
    """c* (lead_gap, level 2): the two new arms, the reused C0R0_s0 (this card's driver) and the reused U2_s0 (ADD180's banked file) and U2M77_s0 / U2D3_s0 (ADD181's banked files); None when absent"""
    out_dir = out_dir or OUT; a180_dir = a180_dir or A180D; a181_dir = a181_dir or A181D
    spec = {"U2D10_s0": f"{out_dir}/ceiling/A182_U2D10_s0/READER_CEILING_L2.json", "U2D30_s0": f"{out_dir}/ceiling/A182_U2D30_s0/READER_CEILING_L2.json",
            "C0R0_s0": f"{out_dir}/ceiling/A157_C0R0_s0/READER_CEILING_L2.json", "U2_s0": f"{a180_dir}/ceiling/A180_U2_s0/READER_CEILING_L2.json",
            "U2M77_s0": f"{a181_dir}/ceiling/A181_U2M77_s0/READER_CEILING_L2.json", "U2D3_s0": f"{a181_dir}/ceiling/A181_U2D3_s0/READER_CEILING_L2.json"}
    return {k: (J(p)["lead_gap"]["reader_ceiling_slope"] if os.path.exists(p) else None) for k, p in spec.items()}


def ceiling_control(ceilings, a179_dir=None):
    """section 6: c* of the reused C0R0_s0 extraction at L2 k5 reproduces ADD179's banked 0.169 (1e-9) and rounds to the card value"""
    a179_dir = a179_dir or A179
    ref = None; p = f"{a179_dir}/RESULT_A179.json"
    if os.path.exists(p): ref = (J(p).get("reader_ceilings_c_star_lead_gap_L2_k5") or {}).get("A157_C0R0_s0")
    c = ceilings.get("C0R0_s0")
    if c is None: return {"c_star": None, "pass": None}
    return {"c_star": c, "reference_artifact_value": ref, "card_value": CEIL_CARD_L2, "equals_artifact_1e-9": (None if ref is None else bool(abs(c - ref) <= 1e-9)), "rounds_to_card_value": bool(round(c, 3) == CEIL_CARD_L2),
            "pass": (None if ref is None else bool(abs(c - ref) <= 1e-9 and round(c, 3) == CEIL_CARD_L2))}


def gather_imag(out_dir=None, reused_dir=None, a180_dir=None, a181_dir=None):
    out_dir = out_dir or OUT; reused_dir = reused_dir or REUSED; a180_dir = a180_dir or A180D; a181_dir = a181_dir or A181D
    imag = {}
    for r in RUNLIST:
        p = f"{out_dir}/anticopy/A182_{r}/imag/RESULT_IMAG_s{SEED('A182_' + r)}.json"
        imag[r] = J(p) if os.path.exists(p) else None
    p = f"{reused_dir}/anticopy/A157_C0R0_s0/imag/RESULT_IMAG_s9019.json"; imag["C0R0_s0"] = J(p) if os.path.exists(p) else None
    p = f"{a180_dir}/anticopy/A180_U2_s0/imag/RESULT_IMAG_s{SEED('A180_U2_s0')}.json"; imag["U2_s0"] = J(p) if os.path.exists(p) else None
    for r in REUSED181:
        p = f"{a181_dir}/anticopy/A181_{r}/imag/RESULT_IMAG_s{SEED('A181_' + r)}.json"; imag[r] = J(p) if os.path.exists(p) else None
    return imag


def u2_source_check(imag, a180_dir=None, a181_dir=None):
    """each reused dose-curve point equals its source card's RESULT file bar 1 slope (1e-9): U2_s0 vs RESULT_A180.json, U2M77_s0 and U2D3_s0 vs RESULT_A181.json"""
    a180_dir = a180_dir or A180D; a181_dir = a181_dir or A181D; out = {}
    for arm, d, fn in (("U2_s0", a180_dir, "RESULT_A180.json"), ("U2M77_s0", a181_dir, "RESULT_A181.json"), ("U2D3_s0", a181_dir, "RESULT_A181.json")):
        p = f"{d}/{fn}"
        if imag.get(arm) is None or not os.path.exists(p): out[arm] = {"pass": None, "note": "%s imag or %s absent" % (arm, fn)}; continue
        s = J(p)["bars"][arm]["bar1"]["slope"]; q = imag[arm]["A4"][K2]["slope"]
        out[arm] = {"pass": bool(abs(s - q) <= 1e-9), "source_slope": s, "imag_slope": q}
    out["pass"] = (False if any(v["pass"] is False for v in out.values()) else (None if any(v["pass"] is None for v in out.values()) else True))
    return out


def own_probe_summary(path=None):
    """own u-probe reading per arm (beside; the consequence about the vector target reads on_target = interval of the u reading contains the target 1)"""
    path = path or f"{OUT}/beside/OWN_PROBE_READ_A182.json"
    if not os.path.exists(path): return None, "NOT READ (see driver.log)"
    d = J(path); arms = d.get("arms", {}); own = {}
    for a in RUNLIST + ["U2_s0", "C0R0_s0"]:
        e = arms.get(f"{a}|U2")
        if e: own[a] = {"slope": e["own_probe_slope"], "ci": e["ci"], "on_target": bool(e["ci"][0] <= 1.0 <= e["ci"][1]), "g_b_slope": (arms.get(f"{a}|g_b") or {}).get("own_probe_slope")}
    return own, d


def family_beside(fam):
    """each arm's family cells beside the floor pair C0R0b - C0R0: every cell separated worse, plus the count of cells whose |D| is within the floor pair's |D|"""
    out = {}
    for arm in RUNLIST:
        nm = arm.split("_")[0] + "-C0R0"; cells = (((fam or {}).get("pairs") or {}).get(nm) or {}).get("cells")
        if cells is None: out[arm] = None; continue
        rows = []
        for k, c in cells.items():
            f = c.get("floor_C0R0b_minus_C0R0")
            rows.append({"cell": k, "D": c["D"], "interval": c["interval"], "separated_worse": c["separated_worse"], "floor_D": (f or {}).get("D"), "floor_interval": (f or {}).get("interval"), "abs_D_within_floor": (f or {}).get("abs_D_below_floor")})
        out[arm] = {"n_cells": len(rows), "separated_worse": [r for r in rows if r["separated_worse"]], "n_abs_D_within_floor_D": sum(1 for r in rows if r["abs_D_within_floor"]),
                    "floor_pair_separated_worse_cells": sorted(k for k, c in ((fam.get("floor") or {}).get("cells") or {}).items() if c["separated_worse"])}
    return out


def arm_controls_ok(arm, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c):
    vals = [build_c[arm]["PASS"], run_c[arm]["PASS"] if run_c[arm]["present"] else None, rd_c["r1_copylast_exact_zero_per_arm"][arm], rd_c["r2_c9_zero_offset_all_zero_per_arm"][arm],
            rd_c["r3_RH_s0_reread_vs_ADD155"]["pass"], ceil_c["pass"], floor_c[2]["pass"], neg3_c["pass"], wr_c["pass"]]
    return False if any(v is False for v in vals) else (None if any(v is None for v in vals) else True)


def trajectory(runs_dir):
    T = {}
    for r in RUNLIST:
        p = f"{runs_dir}/A182_{r}/train_log.jsonl"
        if os.path.exists(p):
            rows = [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]
            T[r] = {"steps": [rows[0]["step"], rows[-1]["step"]], "act_cons_first_last": [rows[0].get("act_cons"), rows[-1].get("act_cons")]}
    return T


def main(argv=None):
    imag = gather_imag(); ceilings = load_ceilings()
    pf = f"{OUT}/fam/read/acfam_a182/READ_ACFAM.json"; fam = J(pf) if os.path.exists(pf) else None
    ph = f"{OUT}/fam/read/hw_a182/RESULT_HEADWAY.json"; hw = J(ph) if os.path.exists(ph) else None
    floors, floor_c = B.load_floors(REUSED); neg3, neg3_c = B.load_neg3(A179, REUSED)
    try:
        build_c, exp = build_controls()
    except Exception as ex:                                              # a build input that cannot be read is a failed control, never a silent pass
        build_c, exp = {a: {"PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:300])} for a in RUNLIST}, {"files": {}, "W": {}}
    run_c = run_controls(RUNS, exp) if exp["files"] else {r: {"present": False} for r in RUNLIST}
    rd_c = reader_controls(); ceil_c = ceiling_control(ceilings); wr_c = w_ratio_control(RUNS)
    ok = {a: arm_controls_ok(a, build_c, run_c, rd_c, ceil_c, floor_c, neg3_c, wr_c) for a in RUNLIST}
    own, own_raw = own_probe_summary()
    mech = mechanism_summary()
    res = decide(imag, ceilings, fam, ok, floors, neg3, own, hw, mech)
    res.update({"card": "PREREG_V8F_PROOF_ADD182", "tier": "A3/A4 T0 (world-model diagnostics on logged frames, never driving performance); families T1-kin/hb0.2", "base": "RH_s0 (one base, seed 0)",
                "controls": {"build": build_c, "run": run_c, "reader": rd_c, "ceiling": ceil_c, "floor_source": floor_c, "neg3_source": neg3_c, "W_ratio_3": wr_c, "reused_dose_points_source": u2_source_check(imag), "ALL_PASS_per_arm": ok},
                "reader_ceilings_c_star_lead_gap_L2_k5": ceilings, "term_train_log_trajectory_beside": trajectory(RUNS), "own_u_probe_beside": own, "own_probe_readings_beside": own_raw,
                "family_cells_vs_floor_pair_beside": family_beside(fam), "headway_file": ph if hw else None, "families_file": pf if fam else None})
    io.open(f"{OUT}/RESULT_A182.json", "w", encoding="utf-8", newline="\n").write(json.dumps(res, indent=1, default=str))
    L = ["# ADD182 ACTCONS-U2-LOWDOSE verdict (generated by assemble_a182.py)", ""]
    for a in RUNLIST:
        b = res["bars"][a]
        L += ["## %s (level 2, W %.5e, cell %s)" % (a, b["W"], b["cell"]), "Name: **%s**" % res["names"][a], "Controls ALL_PASS: %s" % ok[a], ""]
        L += ["* bar %s: %s" % (k, (b.get(k) or {}).get("pass")) for k in ("bar1", "bar2", "bar3", "bar4", "bar5")] + [""]
        L += ["Bar 1 (s, ci, c*, ratio): %s" % json.dumps(b["bar1"], default=str), "Bar 4 (X - C0R0_s0 vs floor): %s" % json.dumps(b["bar4"], default=str), "Flags beside: %s" % json.dumps(b["flags_beside"]),
              "Own u-probe: %s" % json.dumps((own or {}).get(a), default=str), ""]
    L += ["## Dose curve s(W), A4 L2 k5 (T0)"] + ["* %s W %.5e: s %s ci %s c* %s ratio %s (%s)" % (p["arm"], p["W"], p.get("slope"), p.get("ci"), p.get("c_star"), p.get("ratio_s_over_cstar"), p["source"]) for p in res["dose_curve"]]
    L += ["", "## Committed consequences that fire (card section 5)"] + ["* %s: %s" % (c["id"], json.dumps(c, default=str)) for c in res["consequences"]]
    L += ["", "## Mechanism prediction beside (predictors.1 sqrt(v) ratio to C0R0_s0 at step 3,000; decides no name)", "%s" % json.dumps(res["mechanism_prediction_beside"], default=str), "", "Control W ratio 3: %s" % json.dumps(wr_c, default=str), "",
          "Tier stamps: A3/A4 T0; families T1-kin/hb0.2. Estimators: A3/A4 per-cell intervals of ADD155 (clip-cluster bootstrap); c* clip-cluster bootstrap; families paired episode-cluster bootstrap B 2,000, one seed level (read_acfam_a182.py). One base, one seed: a PASS is single-base and PENDING until replicated."]
    io.open(f"{OUT}/VERDICT_A182.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("WROTE", f"{OUT}/RESULT_A182.json", res["names"], [c["id"] for c in res["consequences"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
