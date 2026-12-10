"""test_assemble_a182.py -- tests of the ADD182 read stack: assemble_a182.py (card sections 5 and 6: bars 1-5 for U2D10_s0 and U2D30_s0, every name and suffix, every committed consequence, the dose curve, the W-ratio control 3, the six-point dose curve, the mechanism prediction read, build / trainer / reader / ceiling
controls with regression arms), pseudo seeds 9038 / 9039, driver and family-reader tables, the box-2 queue dry-run, .cmd byte checks, scripts, banned words.
Run whole: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -m pytest -q -p no:cacheprovider --basetemp C:/Users/Admin/a182_pytest_tmp/bt F:/TanitAD-scratch/v8proof/next_arms/test_assemble_a182.py"""
import copy, importlib.util, json, os, re, shutil, subprocess, sys
import pytest

V = "F:/TanitAD-scratch/v8proof"
R2 = V + "/anticopy/read2"
B2F = V + "/anticopy/b2fam"
NA = V + "/next_arms"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
sys.dont_write_bytecode = True


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


A = load(R2 + "/assemble_a182.py", "assemble_a182")
K2, G1, G2, K1 = A.K2, A.K3_L1, A.K3_L2, A.B.K_A4_L1
A10, A30 = "U2D10_s0", "U2D30_s0"
NAME = A.PREFIX


def cell4(slope, lo=None, hi=None):
    return {"slope": slope, "ci": [slope - 0.05 if lo is None else lo, slope + 0.05 if hi is None else hi]}


def cell3(skill, lo=0.5, hi=1.5, r2=0.6):
    return {"skill": skill, "oracle_r2": r2, "ci": [lo, hi], "mse_imag": 1.0, "mse_copy": 2.0}


def imag_of(l1=-0.5, l2=-0.95, gap_ci=(0.5, 1.5), speed_ci=(0.5, 1.5), lo2=None):
    a3 = {}
    for lvl, k in (("L1", 5), ("L1", 10), ("L2", 5), ("L2", 15), ("L3", 5)):
        a3[f"{lvl}|k{k}|lead_gap"] = cell3(0.4, *gap_ci)
        a3[f"{lvl}|k{k}|speed"] = cell3(0.3, *speed_ci)
    a4 = {K1: cell4(l1), K2: cell4(l2, lo=lo2), "L3|k3|lon|lead_gap": cell4(0.0, -0.3, 0.3)}
    return {"A3": a3, "A4": a4, "controls": {"c9_zero_offset_maxabs": {"L1|k10": 0.0, "L2|k5": 0.0, "L3|k3": 0.0}}}


FLOORS = {2: 0.25688}
CSTAR = {A10: 0.168, A30: 0.168, "U2_s0": 0.168, "C0R0_s0": 0.169, "U2M77_s0": 0.168, "U2D3_s0": 0.168}
NEG3 = {"neg3": -1.305, "c0r0": -0.966}
C0 = -0.966


def imags(s10=0.17, s30=0.17, su2=0.508, sm77=0.399, sd3=0.391, **kw):
    """slopes of the two arms and of the reused dose points (U2_s0 of ADD180, U2M77_s0 and U2D3_s0 of ADD181); an arm slope s gets a tight interval around it"""
    return {"C0R0_s0": imag_of(l2=C0), A10: imag_of(l2=s10, **kw), A30: imag_of(l2=s30), "U2_s0": imag_of(l2=su2), "U2M77_s0": imag_of(l2=sm77), "U2D3_s0": imag_of(l2=sd3)}


def fam_of(m77="PASS", d3="PASS"):
    f = lambda s: {"bar3": s, "separated_worse_cells": ["LATERAL:heading"] if s == "FAIL" else []}
    return {"bar3": {"ADD182": {"pairs": {"U2D10-C0R0": f(m77), "U2D30-C0R0": f(d3)}}}}


OWN_ON = {A10: {"on_target": True}, A30: {"on_target": True}}


def mech_of(m10=True, m30=True):
    d = {A10: {"met": m10}, A30: {"met": m30}}; d["all_met"] = bool(m10 and m30); return d


def fam_cost(cells, arm="U2D10-C0R0", other="PASS"):
    """a READ_ACFAM-like dict whose `arm` pair FAILS bar 3 with the given cells {cell: (D, floor_D, separated_worse)}; the floor pair is read per cell"""
    cs = {k: {"D": d, "interval": [d - 0.1, d + 0.1], "separated_worse": w, "floor_C0R0b_minus_C0R0": {"D": f, "interval": [f - 0.1, f + 0.1], "abs_D_below_floor": abs(d) <= abs(f)}} for k, (d, f, w) in cells.items()}
    bad = [k for k, v in cells.items() if v[2]]
    pairs = {"U2D10-C0R0": {"bar3": "PASS", "separated_worse_cells": [], "cells": {}}, "U2D30-C0R0": {"bar3": other, "separated_worse_cells": [], "cells": {}}}
    pairs[arm] = {"bar3": "FAIL", "separated_worse_cells": bad, "cells": cs}
    return {"bar3": {"ADD182": {"pairs": pairs}}, "pairs": pairs, "floor": {"cells": {}}}


def D(imag=None, ceil=None, fam="ok", ok=None, floors=None, neg3="d", own="d", mech=None):
    return A.decide(imags() if imag is None else imag, dict(CSTAR) if ceil is None else ceil, fam_of() if fam == "ok" else fam, {A10: True, A30: True} if ok is None else ok,
                    dict(FLOORS) if floors is None else floors, dict(NEG3) if neg3 == "d" else neg3, dict(OWN_ON) if own == "d" else own, mech=mech)


def ids(r): return [c["id"] for c in r["consequences"]]


# ---------------------------------------------------------------- names and suffixes
def test_pass_name_both_arms():
    r = D()
    assert r["names"] == {A10: NAME + "PASS", A30: NAME + "PASS"}, r["bars"]


def test_each_base_name_in_card_order():
    assert D(ok={A10: False, A30: True})["names"][A10] == NAME + "INVALID" and D(ok={A10: False, A30: True})["names"][A30] == NAME + "PASS"
    assert D(neg3={"neg3": -1.0, "c0r0": -0.966})["names"][A10] == NAME + "INVALID"                       # bar 5 fails -> INVALID
    r = D(fam=fam_of("FAIL", "PASS")); assert r["names"][A10] == NAME + "FAIL-COST" and r["names"][A30] == NAME + "PASS"
    bad = imags(); bad[A10] = imag_of(l2=0.17, gap_ci=(-2.0, -0.5))                                       # WORSE-THAN-COPY on lead_gap / speed cells
    r = D(imag=bad); assert r["names"][A10] == NAME + "FAIL-LEVEL" and r["bars"][A10]["bar2"]["worse_than_copy_cells"]
    r = D(imag=imags(s10=0.40)); assert r["names"][A10] == NAME + "FAIL-RESPONSE-OVER"                       # ratio 2.38 > 1.5
    r = D(imag=imags(s10=0.02)); assert r["names"][A10] == NAME + "FAIL-RESPONSE"                            # s / c* 0.12 < 0.5, lower bound not above 0 not needed: ratio out of band
    # first failing wins: cost and response both fail -> FAIL-COST; invalid and cost -> INVALID
    r = D(imag=imags(s10=0.40), fam=fam_of("FAIL", "PASS")); assert r["names"][A10].startswith(NAME + "FAIL-COST")
    r = D(imag=imags(s10=0.40), fam=fam_of("FAIL", "PASS"), ok={A10: False, A30: True}); assert r["names"][A10] == NAME + "INVALID"


def test_wrong_sign_and_over_suffixes():
    r = D(imag=imags(s10=-0.30)); assert r["names"][A10] == NAME + "FAIL-RESPONSE-WRONG-SIGN" and r["bars"][A10]["flags_beside"]["wrong_sign"] is True
    r = D(imag=imags(s10=-0.30), fam=fam_of("FAIL", "PASS")); assert r["names"][A10] == NAME + "FAIL-COST-WRONG-SIGN"          # suffix on every non-INVALID FAIL name
    r = D(imag=imags(s10=0.40), fam=fam_of("FAIL", "PASS")); assert r["names"][A10] == NAME + "FAIL-COST-OVER" and r["bars"][A10]["flags_beside"]["over_1p5"] is True
    r = D(imag=imags(s10=0.40), ok={A10: False, A30: True}); assert r["names"][A10] == NAME + "INVALID"                       # no suffix on INVALID
    r = D(imag=imags(s10=0.252)); assert r["names"][A10] == NAME + "FAIL-RESPONSE-OVER" or r["names"][A10] == NAME + "PASS"      # ratio 1.5 edge: not over when equal
    assert D(imag=imags(s10=0.252))["bars"][A10]["flags_beside"]["over_1p5"] is (0.252 / 0.168 > 1.5)


def test_bar4_floor_and_bar1_band_edges():
    r = D(imag=imags(s10=0.088)); assert r["bars"][A10]["bar1"]["ratio_in_band"] is True and r["bars"][A10]["bar4"]["pass"] is True      # diff 1.054 > 0.257
    r = D(imag=imags(s10=0.083)); assert r["bars"][A10]["bar1"]["ratio_in_band"] is False and r["names"][A10].startswith(NAME + "FAIL-RESPONSE")
    r = D(floors={2: 2.0}); assert r["bars"][A10]["bar4"]["pass"] is False and r["names"][A10] == NAME + "FAIL-RESPONSE"


def test_pending_never_a_name():
    r = D(fam=None); assert r["names"][A10].startswith("PENDING") and r["consequences"][0]["id"] == "UNDECIDED"
    r = D(ceil={A10: None, A30: 0.168, "U2_s0": 0.168}); assert r["names"][A10].startswith("PENDING") and r["names"][A30] == NAME + "PASS"
    r = D(ok={A10: None, A30: True}); assert r["names"][A10].startswith("PENDING (undecided checks: INVALID")
    r = D(ok={A10: None, A30: True}, fam=fam_of("FAIL", "PASS")); assert "first failing so far: " + NAME + "FAIL-COST" in r["names"][A10]        # an earlier pending check blocks a later name
    assert D(imag={"C0R0_s0": imag_of(l2=C0), A10: None, A30: None})["names"][A10].startswith("PENDING")


# ---------------------------------------------------------------- dose curve and consequences
WS = [0.0, 5.55723e-06, 1.66717e-05, 5.55723e-05, 1.28372e-04, 1.66717e-04]


def test_dose_curve_output_six_points():
    r = D(imag=imags(s10=0.20, s30=0.10, su2=0.508))
    pts = r["dose_curve"]
    assert [p["W"] for p in pts] == WS and [p["arm"] for p in pts] == ["C0R0_s0", A30, A10, "U2D3_s0", "U2M77_s0", "U2_s0"]
    assert [p["slope"] for p in pts] == [C0, 0.10, 0.20, 0.391, 0.399, 0.508] and all(len(p["ci"]) == 2 for p in pts)
    assert pts[1]["in_band_0.084_0.252"] is True and pts[3]["in_band_0.084_0.252"] is False and pts[3]["source"].startswith("ADD181") and pts[5]["source"].startswith("ADD180") and pts[1]["source"] == "ADD182"
    assert abs(pts[2]["ratio_s_over_cstar"] - 0.20 / 0.168) < 1e-12 and pts[0]["source"].startswith("ADD157")


def test_consequence_one_pass():
    r = D(imag=imags(s10=0.17, s30=0.02), fam=fam_of("PASS", "PASS"))       # A30 fails response (ratio 0.12), A10 passes
    assert r["names"][A10] == NAME + "PASS" and r["names"][A30].startswith(NAME + "FAIL-RESPONSE")
    c = r["consequences"][0]; assert c["id"] == "ONE-PASS" and c["carry"] == A10 and c["W"] == 1.66717e-05 and "RH_s1 and RH_s2" in c["text"]
    assert ids(r) == ["ONE-PASS"]                                              # a PASS arm: no bracket consequence
    r = D(imag=imags(s10=0.02, s30=0.17)); assert r["consequences"][0]["id"] == "ONE-PASS" and r["consequences"][0]["carry"] == A30 and r["consequences"][0]["W"] == 5.55723e-06


def test_consequence_both_pass_carries_lower_W():
    c = D()["consequences"][0]; assert c["id"] == "BOTH-PASS" and c["carry"] == A30 and c["W"] == 5.55723e-06 and ids(D()) == ["BOTH-PASS"]


def test_consequence_bracket_interpolation_log_W():
    # no PASS: A30 below the band (0.05), A10 above (0.40, ratio 2.4): the pair (A30, A10) crosses c* = 0.168 and both W > 0; the other doses are above the band
    r = D(imag=imags(s10=0.40, s30=0.05))
    c = [x for x in r["consequences"] if x["id"] == "BRACKET-INTERPOLATE"]; assert c, r["consequences"]
    c = c[0]; ip = c["interpolations"][0]
    assert ip["pair"] == [A30, A10] and abs(ip["c_star_target"] - 0.168) < 1e-12
    import math
    fr = (0.168 - 0.05) / (0.40 - 0.05); want = math.exp(math.log(5.55723e-06) + fr * (math.log(1.66717e-05) - math.log(5.55723e-06)))
    assert abs(ip["W_interpolated"] - want) < 1e-18 and c["next_W"] == ip["W_interpolated"] and c["below_0.084"] == ["C0R0_s0", A30] and "U2_s0" in c["above_0.252"]
    assert ip["W_interpolated"] < 5.55723e-06 + fr * (1.66717e-05 - 5.55723e-06)                       # the log-W interpolation is not the linear-in-W one
    # A10 and A30 below the band, the ADD181 dose above: the pair (A30, A10) does not cross, the pair (A10, U2D3) does
    r = D(imag=imags(s10=0.05, s30=0.02)); c = [x for x in r["consequences"] if x["id"] == "BRACKET-INTERPOLATE"][0]
    assert c["interpolations"][0]["pair"] == [A10, "U2D3_s0"] and 1.66717e-05 < c["next_W"] < 5.55723e-05


def test_bracket_pair_with_W_zero_has_no_log_and_says_so():
    # both new arms above the band: the crossing pair is (C0R0_s0 at W = 0, U2D30_s0)
    r = D(imag=imags(s10=0.40, s30=0.30)); c = [x for x in r["consequences"] if x["id"] == "BRACKET-INTERPOLATE"][0]
    assert c["interpolations"][0]["pair"] == ["C0R0_s0", A30] and c["interpolations"][0]["W_interpolated"] is None and "W = 0" in c["interpolations"][0]["note"] and c["next_W"] is None and "W = 0" in c["text"]
    ip = A.interpolate([{"arm": "a", "W": 1.0, "slope": 0.5, "c_star": 0.1}, {"arm": "b", "W": 2.0, "slope": 0.6, "c_star": 0.1}]); assert ip == []       # a non-crossing bracket is stated, never invented
    ip = A.interpolate([{"arm": "a", "W": 0.0, "slope": -1.0, "c_star": 0.2}, {"arm": "b", "W": 4.0, "slope": 1.0, "c_star": 0.2}]); assert ip[0]["W_interpolated"] is None and ip[0]["fraction_in_log_W"] == 0.6
    ip = A.interpolate([{"arm": "a", "W": 1.0, "slope": 0.0, "c_star": 0.2}, {"arm": "b", "W": 100.0, "slope": 0.4, "c_star": 0.2}]); assert abs(ip[0]["W_interpolated"] - 10.0) < 1e-9       # halfway in log W


def test_dose_curve_point_absent_is_undecided_not_invented():
    im = imags(s10=0.40, s30=0.05); im["U2D3_s0"] = None
    r = D(imag=im); c = [x for x in r["consequences"] if x["id"] == "UNDECIDED-DOSE-CURVE"]; assert c and c[0]["missing"] == ["U2D3_s0"] and "BRACKET-INTERPOLATE" not in ids(r)


def test_consequence_in_band_fails_bar2_vector_target():
    bad = imags(s10=0.17); bad[A10] = imag_of(l2=0.17, speed_ci=(-2.0, -0.5))
    r = D(imag=bad, fam=fam_of("PASS", "PASS"))
    assert r["names"][A10] == NAME + "FAIL-LEVEL" and "IN-BAND-FAILS-BAR2" in ids(r)
    c = [x for x in r["consequences"] if x["id"] == "IN-BAND-FAILS-BAR2"][0]; assert c["arm"] == A10 and "vector" in c["text"]
    # out of band (ratio 2.4) with the same level failure does not fire it
    bad2 = imags(s10=0.40); bad2[A10] = imag_of(l2=0.40, speed_ci=(-2.0, -0.5)); assert "IN-BAND-FAILS-BAR2" not in ids(D(imag=bad2, fam=fam_of("PASS", "PASS")))


def test_mechanism_summary_thresholds_and_absence(tmp_path):
    def plant(r10, r30, group="predictor_L2"):
        f = tmp_path / "adam.json"
        f.write_text(json.dumps({"arms": {"A182_" + A10: {"ratio_vs_C0R0_s0": {group: r10}}, "A182_" + A30: {"ratio_vs_C0R0_s0": {group: r30}}}})); return str(f)
    m = A.mechanism_summary(plant(1.33, 1.04)); assert m[A10]["met"] is True and m[A30]["met"] is True and m["all_met"] is True and m[A10]["prediction"] == 1.33 and m[A30]["prediction"] == 1.04
    assert A.mechanism_summary(plant(1.33 * 1.24, 1.04 * 0.76))["all_met"] is True                       # inside +-25 %
    m = A.mechanism_summary(plant(1.33 * 1.26, 1.04)); assert m[A10]["met"] is False and m[A30]["met"] is True and m["all_met"] is False
    m = A.mechanism_summary(plant(1.33, 1.04 * 0.74)); assert m[A30]["met"] is False and m["all_met"] is False
    assert A.mechanism_summary(plant(3.093, 1.0))["all_met"] is False                                       # ADD181's W/3 ratio is nowhere near U2D10's 1.33
    assert A.mechanism_summary(plant(1.33, 1.04, group="macro_L2"))["all_met"] is None                      # the predictors.1 group is missing: not read
    assert A.mechanism_summary(str(tmp_path / "none.json")) is None


def test_consequence_both_over_mechanism_met_missed_absent():
    over = imags(s10=0.40, s30=0.30)                                                                       # ratios 2.38 and 1.79: both FAIL-RESPONSE-OVER
    r = D(imag=over, mech=mech_of(True, True)); assert r["names"][A10].endswith("-OVER") and r["names"][A30].endswith("-OVER") and "BOTH-OVER-MECH-MET" in ids(r) and "BOTH-OVER-MECH-MISSED" not in ids(r)
    c = [x for x in r["consequences"] if x["id"] == "BOTH-OVER-MECH-MET"][0]; assert "vector" in c["text"] and "ADD180 section 8 Q2" in c["text"]
    r = D(imag=over, mech=mech_of(True, False)); assert "BOTH-OVER-MECH-MISSED" in ids(r) and "BOTH-OVER-MECH-MET" not in ids(r)           # a miss on either arm
    c = [x for x in r["consequences"] if x["id"] == "BOTH-OVER-MECH-MISSED"][0]; assert "re-measured" in c["text"] and "no dose moves" in c["text"] and "C0R0b_s0" in c["text"]
    r = D(imag=over, mech=mech_of(False, False)); assert "BOTH-OVER-MECH-MISSED" in ids(r)
    r = D(imag=over, mech=None)                                                                              # file absent: PENDING-MECHANISM-READ, neither fires
    assert "PENDING-MECHANISM-READ" in ids(r) and "BOTH-OVER-MECH-MET" not in ids(r) and "BOTH-OVER-MECH-MISSED" not in ids(r)
    r = D(imag=over, mech={"all_met": None, A10: {"met": None}, A30: {"met": None}}); assert "PENDING-MECHANISM-READ" in ids(r)
    # only one arm over: none of the three fires
    r = D(imag=imags(s10=0.40, s30=0.17), mech=mech_of()); assert not {"BOTH-OVER-MECH-MET", "BOTH-OVER-MECH-MISSED", "PENDING-MECHANISM-READ"} & set(ids(r))
    r = D(imag=imags(s10=0.40, s30=0.05), mech=None); assert "PENDING-MECHANISM-READ" not in ids(r)
    # -OVER from a FAIL-COST name counts as well
    r = D(imag=over, fam=fam_of("FAIL", "FAIL"), mech=mech_of()); assert r["names"][A10] == NAME + "FAIL-COST-OVER" and "BOTH-OVER-MECH-MET" in ids(r)


def test_adds181_both_fail_response_consequence_is_not_in_this_card():
    r = D(imag=imags(s10=0.03, s30=0.02), mech=mech_of())
    assert r["names"][A10].startswith(NAME + "FAIL-RESPONSE") and r["names"][A30].startswith(NAME + "FAIL-RESPONSE")
    assert not any(i.startswith("BOTH-FAIL-RESPONSE") for i in ids(r)) and ids(r) == ["BRACKET-INTERPOLATE"]


def test_consequence_fail_cost_floor_cases():
    inside = fam_cost({"LATERAL:heading": (0.10, 0.20, True), "LONGITUDINAL:speed": (0.01, 0.02, False)})
    r = D(fam=inside); assert r["names"][A10] == NAME + "FAIL-COST" and "FAIL-COST-WITHIN-FLOOR" in ids(r) and "ONE-PASS" in ids(r)
    c = [x for x in r["consequences"] if x["id"] == "FAIL-COST-WITHIN-FLOOR"][0]
    assert c["arm"] == A10 and c["separated_worse_cells"] == ["LATERAL:heading"] and "second training seed" in c["text"] and "C0R0_s0" in c["text"] and "not promoted" in c["text"]
    outside = fam_cost({"TACTICAL:conf": (0.30, 0.20, True)})
    c = [x for x in D(fam=outside)["consequences"] if x["id"] == "FAIL-COST-OUTSIDE-FLOOR"][0]
    assert c["arm"] == A10 and c["cells_outside_floor"] == ["TACTICAL:conf"] and c["families"] == ["TACTICAL"] and "that family decides the next card" in c["text"]
    mixed = fam_cost({"LATERAL:heading": (0.10, 0.20, True), "TACTICAL:conf": (0.30, 0.20, True)})              # one inside, one outside: any cell outside decides
    r = D(fam=mixed); assert "FAIL-COST-OUTSIDE-FLOOR" in ids(r) and "FAIL-COST-WITHIN-FLOOR" not in ids(r)
    assert [x for x in r["consequences"] if x["id"] == "FAIL-COST-OUTSIDE-FLOOR"][0]["cells_outside_floor"] == ["TACTICAL:conf"]
    edge = fam_cost({"LATERAL:heading": (0.20, 0.20, True)}); assert "FAIL-COST-WITHIN-FLOOR" in ids(D(fam=edge))                           # |D| equal to the floor's |D|: inside
    neg = fam_cost({"LATERAL:heading": (-0.15, 0.20, True)}); assert "FAIL-COST-WITHIN-FLOOR" in ids(D(fam=neg))                          # the comparison is on |D|
    # the second arm fails cost too: each arm reads its own floor case
    both = fam_cost({"LATERAL:heading": (0.10, 0.20, True)}); both["pairs"]["U2D30-C0R0"] = {"bar3": "FAIL", "separated_worse_cells": ["TACTICAL:conf"], "cells": {"TACTICAL:conf": {"D": 0.9, "interval": [0.8, 1.0], "separated_worse": True,
                "floor_C0R0b_minus_C0R0": {"D": 0.1, "interval": [0, 0.2], "abs_D_below_floor": False}}}}
    both["bar3"]["ADD182"]["pairs"] = both["pairs"]; r = D(fam=both)
    assert {(x["id"], x["arm"]) for x in r["consequences"] if x["id"].startswith("FAIL-COST")} == {("FAIL-COST-WITHIN-FLOOR", A10), ("FAIL-COST-OUTSIDE-FLOOR", A30)}
    # a floor value that was not read on a separated-worse cell, or no cell table at all, is stated, not guessed
    bad = fam_cost({"LATERAL:heading": (0.10, 0.20, True)}); bad["pairs"]["U2D10-C0R0"]["cells"]["LATERAL:heading"]["floor_C0R0b_minus_C0R0"]["abs_D_below_floor"] = None
    assert "FAIL-COST-FLOOR-UNREAD" in ids(D(fam=bad))
    assert "FAIL-COST-FLOOR-UNREAD" in ids(D(fam=fam_of("FAIL", "PASS")))


def test_consequence_invalid_and_none_committed():
    r = D(ok={A10: False, A30: True}); assert ids(r) == ["INVALID"] and r["consequences"][0]["arms"] == [A10] and "no dose moves" in r["consequences"][0]["text"]
    r = D(neg3={"neg3": -1.0, "c0r0": -0.966}); assert ids(r) == ["INVALID"] and r["consequences"][0]["arms"] == [A10, A30]
    r = D(imag=imags(s10=0.40, s30=0.05), ok={A10: False, A30: True}, mech=mech_of(), fam=fam_cost({"LATERAL:heading": (0.3, 0.2, True)})); assert ids(r) == ["INVALID"]          # INVALID is exclusive
    # no PASS, no dose above the band (so no bracket), not over, no cost failure: nothing committed matches
    r = D(imag=imags(s10=0.03, s30=0.02, su2=0.2, sm77=0.2, sd3=0.2), mech=mech_of()); assert ids(r) == ["NONE-COMMITTED"]


# ---------------------------------------------------------------- controls
def test_w_ratio_control(tmp_path):
    def plant(w77, w3):
        for r, w in ((A10, w77), (A30, w3)):
            d = tmp_path / f"A182_{r}"; d.mkdir(parents=True, exist_ok=True); (d / "selfcheck.json").write_text(json.dumps({"levers": {"w_act_cons": w}}))
    plant(1.66717e-05, 5.55723e-06); c = A.w_ratio_control(str(tmp_path)); assert c["pass"] is True and abs(c["ratio_U2D10_over_U2D30"] - 3.0) < 1e-4 and A.W_RATIO == 3.0
    plant(5.55723e-06, 1.66717e-05); assert A.w_ratio_control(str(tmp_path))["pass"] is False                 # swapped argv
    plant(1.66717e-05, 5.5e-06); assert A.w_ratio_control(str(tmp_path))["pass"] is False
    plant(1.66717e-05 * (1 + 1.5e-4), 5.55723e-06); assert A.w_ratio_control(str(tmp_path))["pass"] is False  # just over the 1e-4 relative tolerance
    assert A.w_ratio_control(str(tmp_path / "none"))["pass"] is None
    # a failed ratio makes every arm INVALID through arm_controls_ok
    bc = {a: {"PASS": True} for a in A.RUNLIST}; rc = {a: {"present": True, "PASS": True} for a in A.RUNLIST}
    rd = {"r1_copylast_exact_zero_per_arm": {a: True for a in A.RUNLIST}, "r2_c9_zero_offset_all_zero_per_arm": {a: True for a in A.RUNLIST}, "r3_RH_s0_reread_vs_ADD155": {"pass": True}}
    f = lambda **kw: A.arm_controls_ok(A10, bc, rc, rd, kw.get("cc", {"pass": True}), {2: {"pass": True}}, {"pass": True}, kw.get("wr", {"pass": True}))
    assert f() is True and f(wr={"pass": False}) is False and f(wr={"pass": None}) is None and f(cc={"pass": False}) is False


def test_build_controls_real_files_pass_and_regressions(tmp_path):
    import torch
    C, exp = A.build_controls()
    assert C[A10]["PASS"] is True and C[A30]["PASS"] is True, C
    assert exp["W"] == {A10: 1.66717e-05, A30: 5.55723e-06} and all(v.startswith("03c9abe3") for v in exp["files"].values())
    pd = tmp_path / "probe"; pd.mkdir()
    for n in ("PROBE180_U2_RH_s0.pt", "U2PROBE180_s0.json"): shutil.copy(f"{A.PROBE_DIR}/{n}", pd / n)
    pj = json.load(open(A.PROBES_JSON)); pjp = tmp_path / "P.json"; pjp.write_text(json.dumps(pj))
    C, _ = A.build_controls(str(pd), str(pjp)); assert C[A10]["PASS"] and C[A30]["PASS"]
    p = torch.load(pd / "PROBE180_U2_RH_s0.pt", weights_only=False); p["b"] = torch.tensor(1.0); torch.save(p, pd / "PROBE180_U2_RH_s0.pt")
    C, _ = A.build_controls(str(pd), str(pjp)); assert C[A10]["probe_file_sha_equals_PROBES_ADD182"] is False and C[A10]["PASS"] is False
    pj2 = copy.deepcopy(pj); pj2["w"][A10] = "0.0001"; pjp.write_text(json.dumps(pj2)); shutil.copy(f"{A.PROBE_DIR}/PROBE180_U2_RH_s0.pt", pd / "PROBE180_U2_RH_s0.pt")
    C, _ = A.build_controls(str(pd), str(pjp)); assert C[A10]["probes_json_W_equals_card_section_2"] is False and C[A10]["probes_json_W_is_factor_times_parent"] is False and C[A30]["PASS"] is True
    pj3 = copy.deepcopy(pj); pj3["sources"]["PROBES_ADD181.json"] = "0" * 64; pjp.write_text(json.dumps(pj3))
    assert A.build_controls(str(pd), str(pjp))[0][A30]["probes_add181_source_sha_equals_file"] is False


EXP = {"files": {A10: "03c9abe3" + "2" * 56, A30: "03c9abe3" + "2" * 56}, "W": {A10: 1.66717e-05, A30: 5.55723e-06}}


def plant_run(root, run, exp, **o):
    d = root / f"A182_{run}"; d.mkdir(parents=True)
    lv = {"dagger_p": o.get("dagger", 0.0), "init_ckpt": {"sha256": o.get("init_sha", A.B.RH_SHA), "n_mismatch_after_load": o.get("mism", 0), "applied": True},
          "w_act_cons": o.get("w", exp["W"][run]), "act_cons_probe_sha256": o.get("probe_sha", exp["files"][run])}
    if o.get("lvkey"): lv["act_cons_level"] = o["lvkey"]
    ap = {"n_valid": o.get("n_valid", 20.0), "grad_abs_sum_elsewhere": o.get("elsewhere", 0.0), "control_all_invalid_term": o.get("inv_term", 0.0), "control_all_invalid_has_graph": False, "pass": o.get("ap_pass", True),
          "grad_norm_act_embed": 2.0, "grad_norm_predictor_L2": o.get("pred", 5.0), "grad_norm_macro_L2": 3.0}
    if o.get("l1key"): ap["grad_norm_predictor_L1"] = 1.0
    sc = {"declared_vs_built": o.get("dvb", "PASS"), "live": {"pass": True, "terms": {"ade": 1.9, "total": 19.0}, "missing_terms": [], "unexpected_terms": []}, "levers": lv, "act_cons_probe": ap, "act_cons": {"level": o.get("blevel", 2), "l2_k": 5}}
    (d / "selfcheck.json").write_text(json.dumps(sc))
    (d / "PASS.json").write_text(json.dumps({"run": run, "PASS": True, "argv_sha256": "a" * 64, "probe_sha256": o.get("probe_sha", exp["files"][run])}))
    (d / "RUN_RECORD.json").write_text(json.dumps({"run": run, "argv_sha256": "a" * 64, "ckpt_sha256": "c" * 64}))
    (d / "train_log.jsonl").write_text("\n".join(json.dumps({"step": s, "act_cons": 0.5, "act_cons_n": 30.0}) for s in (50, 100)) + "\n")


def test_run_controls_pass_and_regressions(tmp_path):
    ok = tmp_path / "ok"; ok.mkdir()
    for r in A.RUNLIST: plant_run(ok, r, EXP)
    C = A.run_controls(str(ok), EXP); assert all(e["PASS"] for e in C.values()) and len(C) == 2, C
    cases = ((A10, {"w": 5.55723e-06}, "w_act_cons_equals_section_2_W"), (A30, {"w": 1.66717e-05}, "w_act_cons_equals_section_2_W"), (A10, {"probe_sha": "04c9abe3" + "2" * 56}, "probe_sha_declared"),
             (A30, {"mism": 2}, "init_step0_equals_RH"), (A30, {"l1key": True}, "no_level1_reach_key"), (A10, {"blevel": 1}, "built_record_level2_k5"), (A10, {"lvkey": 1}, "levers_declare_level_2_or_default"),
             (A30, {"elsewhere": 1e-9}, "grad_abs_sum_elsewhere_exactly_zero"), (A10, {"inv_term": 0.1}, "all_invalid_control_exactly_zero_no_graph"), (A30, {"n_valid": 0.0}, "selfcheck_n_valid_positive"),
             (A10, {"dvb": "FAIL"}, "selfcheck_declared_vs_built_PASS"), (A30, {"dagger": 0.2}, "dagger_p_zero"))
    for i, (run, over, key) in enumerate(cases):
        bad = tmp_path / f"bad{i}"; bad.mkdir()
        for r in A.RUNLIST: plant_run(bad, r, EXP, **(over if r == run else {}))
        C = A.run_controls(str(bad), EXP); assert C[run]["PASS"] is False and C[run][key] is False, (run, key)
        other = A30 if run == A10 else A10; assert C[other]["PASS"] is True
    part = tmp_path / "part"; part.mkdir(); plant_run(part, A10, EXP); assert A.run_controls(str(part), EXP)[A30]["present"] is False


def test_ceiling_control_and_loaders(tmp_path):
    b = json.load(open("C:/Users/Admin/v8proof_reads_a179/RESULT_A179.json"))["reader_ceilings_c_star_lead_gap_L2_k5"]["A157_C0R0_s0"]
    assert A.ceiling_control({"C0R0_s0": b})["pass"] is True and A.ceiling_control({"C0R0_s0": b + 0.01})["pass"] is False and A.ceiling_control({"C0R0_s0": None})["pass"] is None
    assert A.ceiling_control({"C0R0_s0": b}, a179_dir=str(tmp_path))["pass"] is None
    # the reused U2_s0 files are really there and agree
    im = A.gather_imag(); assert im["C0R0_s0"] is not None and im["U2_s0"] is not None and im["U2M77_s0"] is not None and im["U2D3_s0"] is not None
    sc = A.u2_source_check(im); assert sc["pass"] is True and sc["U2M77_s0"]["pass"] is True and sc["U2D3_s0"]["pass"] is True and sc["U2_s0"]["pass"] is True
    assert abs(im["U2M77_s0"]["A4"][K2]["slope"] - 0.399009455867357) < 1e-9 and abs(im["U2D3_s0"]["A4"][K2]["slope"] - 0.3911068998549349) < 1e-9
    cs = A.load_ceilings(); assert cs["C0R0_s0"] is None or round(cs["C0R0_s0"], 3) == 0.169          # the new driver writes it later
    assert cs["U2_s0"] is not None and abs(cs["U2_s0"] - 0.1683) < 1e-3 and abs(cs["U2M77_s0"] - 0.1700) < 1e-3 and abs(cs["U2D3_s0"] - 0.1685) < 1e-3
    assert A.u2_source_check(dict(im, U2_s0=imag_of(l2=0.0)))["pass"] is False and A.u2_source_check(dict(im, U2D3_s0=imag_of(l2=0.0)))["pass"] is False and A.u2_source_check(dict(im, U2M77_s0=None))["pass"] is None


def test_floors_and_neg3_real_sources():
    f, c = A.B.load_floors(A.REUSED); assert c[2]["pass"] is True and round(f[2], 3) == 0.257
    n, nc = A.B.load_neg3(A.A179, A.REUSED); assert nc["pass"] is True and n["neg3"] < n["c0r0"] - 0.257


def test_reader_controls(tmp_path, monkeypatch):
    out = tmp_path / "rd"
    for r in A.RUNLIST:
        lab = "A182_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True); (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(imag_of()))
    ref = imag_of(); (out / "anticopy" / "r3" / "imag").mkdir(parents=True); (out / "anticopy" / "r3" / "imag" / "RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); monkeypatch.setattr(A, "ADD155", str(refp))
    R = A.reader_controls(str(out)); assert all(R["r1_copylast_exact_zero_per_arm"].values()) and all(R["r2_c9_zero_offset_all_zero_per_arm"].values()) and R["r3_RH_s0_reread_vs_ADD155"]["pass"] is True
    (out / "anticopy_r1" / "A182_U2D30_s0" / "R1_RESULT.json").write_text(json.dumps({"pass": False})); assert A.reader_controls(str(out))["r1_copylast_exact_zero_per_arm"][A30] is False


def test_own_probe_and_family_beside(tmp_path):
    p = tmp_path / "o.json"
    ent = lambda s, lo, hi: {"own_probe_slope": s, "ci": [lo, hi]}
    p.write_text(json.dumps({"arms": {f"{A10}|U2": ent(1.04, 0.9, 1.2), f"{A30}|U2": ent(0.7, 0.55, 0.85), f"{A10}|g_b": ent(0.1, 0, 0.2), "U2_s0|U2": ent(1.038, 0.912, 1.156), "C0R0_s0|U2": ent(-5.7, -6, -5)}}))
    own, raw = A.own_probe_summary(str(p)); assert own[A10]["on_target"] is True and own[A30]["on_target"] is False and own["U2_s0"]["on_target"] is True and own[A10]["g_b_slope"] == 0.1
    assert A.own_probe_summary(str(tmp_path / "none.json"))[0] is None
    cell = lambda d, w, f: {"D": d, "interval": [d - 0.1, d + 0.1], "separated_worse": w, "floor_C0R0b_minus_C0R0": {"D": f, "interval": [f - 0.1, f + 0.1], "abs_D_below_floor": abs(d) <= abs(f)}}
    fam = {"pairs": {"U2D10-C0R0": {"cells": {"LATERAL:a": cell(0.3, True, 0.2), "LONGITUDINAL:b": cell(0.01, False, 0.05)}}, "U2D30-C0R0": {"cells": {}}},
           "floor": {"cells": {"LATERAL:a": {"separated_worse": True}, "LATERAL:c": {"separated_worse": False}}}}
    fb = A.family_beside(fam); assert fb[A10]["n_cells"] == 2 and len(fb[A10]["separated_worse"]) == 1 and fb[A10]["n_abs_D_within_floor_D"] == 1 and fb[A10]["floor_pair_separated_worse_cells"] == ["LATERAL:a"] and fb[A30]["n_cells"] == 0
    assert A.family_beside(None) == {A10: None, A30: None}


def test_main_end_to_end_on_planted_dirs(tmp_path, monkeypatch):
    import torch
    out = tmp_path / "rd"; runs = tmp_path / "runs"; runs.mkdir(); reused = tmp_path / "r157"; a179 = tmp_path / "a179"; a180 = tmp_path / "a180"; a181 = tmp_path / "a181"
    pd = tmp_path / "probe"; pd.mkdir()
    for n in ("PROBE180_U2_RH_s0.pt", "U2PROBE180_s0.json"): shutil.copy(f"{A.PROBE_DIR}/{n}", pd / n)
    pj = json.load(open(A.PROBES_JSON)); pjp = tmp_path / "P.json"; pjp.write_text(json.dumps(pj))
    exp = {"files": dict(pj["probes"]), "W": {a: float(pj["w"][a]) for a in A.RUNLIST}}
    for r in A.RUNLIST: plant_run(runs, r, exp)
    im = imags()
    for r in A.RUNLIST:
        lab = "A182_" + r; P = A.SEED(lab)
        (out / "anticopy_r1" / lab).mkdir(parents=True); (out / "anticopy_r1" / lab / "R1_RESULT.json").write_text(json.dumps({"pass": True}))
        (out / "anticopy" / lab / "imag").mkdir(parents=True); (out / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{P}.json").write_text(json.dumps(im[r]))
        cd = out / "ceiling" / lab; cd.mkdir(parents=True); (cd / "READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.168}}))
    d = reused / "anticopy" / "A157_C0R0_s0" / "imag"; d.mkdir(parents=True); (d / "RESULT_IMAG_s9019.json").write_text(json.dumps(im["C0R0_s0"]))
    d = reused / "anticopy" / "A157_C0R0b_s0" / "imag"; d.mkdir(parents=True); (d / "RESULT_IMAG_s9027.json").write_text(json.dumps(imag_of(l1=-0.5 - 0.4222, l2=C0 - FLOORS[2])))
    (reused / "RESULT_A157.json").write_text(json.dumps({"floor": {A.B.FLOOR_KEY[1]: 0.4222, A.B.FLOOR_KEY[2]: FLOORS[2]}}))
    monkeypatch.setattr(A.B, "FLOOR_CARD", {1: 0.422, 2: round(FLOORS[2], 3)})
    (a179 / "anticopy/A179_NEG3_s0/imag").mkdir(parents=True); (a179 / "anticopy/A179_NEG3_s0/imag/RESULT_IMAG_s9030.json").write_text(json.dumps(imag_of(l2=NEG3["neg3"])))
    (a179 / "RESULT_A179.json").write_text(json.dumps({"bar5": {"NEG3_s0_slope": NEG3["neg3"], "C0R0_s0_slope": NEG3["c0r0"]}, "reader_ceilings_c_star_lead_gap_L2_k5": {"A157_C0R0_s0": 0.1687}}))
    s180 = A.SEED("A180_U2_s0"); (a180 / "anticopy/A180_U2_s0/imag").mkdir(parents=True); (a180 / "anticopy/A180_U2_s0/imag" / f"RESULT_IMAG_s{s180}.json").write_text(json.dumps(im["U2_s0"]))
    (a180 / "ceiling/A180_U2_s0").mkdir(parents=True); (a180 / "ceiling/A180_U2_s0/READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.168}}))
    (a180 / "RESULT_A180.json").write_text(json.dumps({"bars": {"U2_s0": {"bar1": {"slope": im["U2_s0"]["A4"][K2]["slope"]}}}}))
    for rn in A.REUSED181:                                                                       # ADD181's banked reads (dose-curve points)
        lab = "A181_" + rn; (a181 / "anticopy" / lab / "imag").mkdir(parents=True); (a181 / "anticopy" / lab / "imag" / f"RESULT_IMAG_s{A.SEED(lab)}.json").write_text(json.dumps(im[rn]))
        (a181 / "ceiling" / lab).mkdir(parents=True); (a181 / "ceiling" / lab / "READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.168}}))
    (a181 / "RESULT_A181.json").write_text(json.dumps({"bars": {rn: {"bar1": {"slope": im[rn]["A4"][K2]["slope"]}} for rn in A.REUSED181}}))
    cd = out / "ceiling/A157_C0R0_s0"; cd.mkdir(parents=True); (cd / "READER_CEILING_L2.json").write_text(json.dumps({"lead_gap": {"reader_ceiling_slope": 0.1687}}))
    ref = imag_of(); (out / "anticopy/r3/imag").mkdir(parents=True); (out / "anticopy/r3/imag/RESULT_IMAG_s9008.json").write_text(json.dumps(ref))
    refp = tmp_path / "ref.json"; refp.write_text(json.dumps(ref)); (out / "fam/read/acfam_a182").mkdir(parents=True); (out / "fam/read/acfam_a182/READ_ACFAM.json").write_text(json.dumps(fam_of()))
    for k, v in (("ADD155", str(refp)), ("OUT", str(out)), ("RUNS", str(runs)), ("REUSED", str(reused)), ("A179", str(a179)), ("A180D", str(a180)), ("A181D", str(a181)), ("PROBE_DIR", str(pd)), ("PROBES_JSON", str(pjp)), ("ADAM_SAT_JSON", str(out / "beside/ADAM_SAT_A182.json"))): monkeypatch.setattr(A, k, v)
    assert A.main() == 0
    res = json.load(open(out / "RESULT_A182.json"))
    assert res["names"] == {A10: NAME + "PASS", A30: NAME + "PASS"}, res["controls"]["ALL_PASS_per_arm"]
    assert [c["id"] for c in res["consequences"]] == ["BOTH-PASS"] and res["controls"]["W_ratio_3"]["pass"] is True and len(res["dose_curve"]) == 6 and res["controls"]["reused_dose_points_source"]["pass"] is True
    assert res["mechanism_prediction_beside"].startswith("NOT READ")
    v = (out / "VERDICT_A182.md").read_text(encoding="utf-8"); assert "Dose curve" in v and "BOTH-PASS" in v and "Mechanism prediction" in v and "Control W ratio 3" in v
    # the mechanism read present: recorded beside, decides nothing
    (out / "beside").mkdir(); (out / "beside/ADAM_SAT_A182.json").write_text(json.dumps({"arms": {"A182_" + A10: {"ratio_vs_C0R0_s0": {"predictor_L2": 1.3}}, "A182_" + A30: {"ratio_vs_C0R0_s0": {"predictor_L2": 1.0}}}}))
    assert A.main() == 0; m = json.load(open(out / "RESULT_A182.json"))["mechanism_prediction_beside"]; assert m["all_met"] is True and json.load(open(out / "RESULT_A182.json"))["names"] == {A10: NAME + "PASS", A30: NAME + "PASS"}
    # swap the two built W values in the trainer selfchecks: both arms INVALID, no dose moves
    for r, w in ((A10, 5.55723e-06), (A30, 1.66717e-05)):
        sc = json.load(open(runs / f"A182_{r}/selfcheck.json")); sc["levers"]["w_act_cons"] = w; (runs / f"A182_{r}/selfcheck.json").write_text(json.dumps(sc))
    assert A.main() == 0
    r2 = json.load(open(out / "RESULT_A182.json")); assert r2["names"] == {A10: NAME + "INVALID", A30: NAME + "INVALID"} and [c["id"] for c in r2["consequences"]] == ["INVALID"]


# ---------------------------------------------------------------- stack tables
def test_pseudo_seeds_9038_9039():
    assert [A.SEED("A182_" + r) for r in A.RUNLIST] == [9038, 9039] and A.SEED("A181_U2M77_s0") == A.SEED("A180_U2_s0") + 1 and A.SEED("A181_U2D3_s0") == A.SEED("A182_U2D10_s0") - 1 and A.SEED("A179_C1P_s2") == 9033 and A.SEED("r3") == 9008
    drv = load(R2 + "/ac_reads_driver_a182.py", "drv182")
    assert drv.PSEUDO == A.PSEUDO and drv.ORDER == ["A182_U2D10_s0", "A182_U2D30_s0"] and drv.SEED("A182_U2D30_s0") == 9039 and drv.LEVEL == {A10: 2, A30: 2}
    pat = re.compile(r"\b(9038|9039)\b"); new = {"test_assemble_a182.py"}
    old = re.compile(r"\b(90" + "36|90" + "37)\b")                       # ADD181's pseudo seeds are not written as literals in any ADD182 file (the card's seed grep)
    own = [R2 + "/assemble_a182.py", R2 + "/ac_reads_driver_a182.py", R2 + "/read_acfam_a182.py", R2 + "/a182_cfg_export.py", V + "/anticopy/b2/read/wua_a182.py", B2F + "/box2_a182_queue.py", B2F + "/mk_a182_sha.py",
           B2F + "/drive_a182.sh", B2F + "/a182_q.cmd", B2F + "/run_drive_a182.cmd", NA + "/run_a182_reads.sh", NA + "/run_reads_a182.cmd", NA + "/watch_a182_reads.sh", NA + "/run_assemble_a182.sh", NA + "/test_assemble_a182.py", NA + "/adam_sat182.py",
           NA + "/a182_chain.py", NA + "/make_a182.py", NA + "/test_a182_chain.py", NA + "/pull_a182.sh", NA + "/verify_a182_local.sh"]
    for f in own:
        if os.path.exists(f): assert not old.search(open(f, encoding="utf-8", errors="replace").read()), f
    hits = []
    for d in (V + "/anticopy/read", R2, V + "/anticopy/b2/read", B2F, NA, V + "/wua", V + "/headway"):
        if not os.path.isdir(d): continue
        for f in os.listdir(d):
            if f.endswith((".py", ".sh", ".cmd")) and f not in new and "181" not in f.lower() and "182" not in f.lower() and os.path.isfile(f"{d}/{f}"):
                if pat.search(open(f"{d}/{f}", encoding="utf-8", errors="replace").read()): hits.append(f"{d}/{f}")
    assert hits == [], hits


def test_wrapper_registers_the_two_labels():
    r = subprocess.run([PY, "-I", "-B", "-c", "import sys; sys.argv=['x']; sys.path.insert(0, %r); import wua_a182 as W; print([W.N.P.ORDER.index('A182_' + r) + 9000 for r in W.RUNS])" % (V + "/anticopy/b2/read")],
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert r.stdout.strip().endswith("[9038, 9039]"), (r.stdout, r.stderr[-400:])


def test_driver_tables_gates_and_levels():
    Dr = load(R2 + "/ac_reads_driver_a182.py", "drv182b")
    assert Dr.OUT == "C:/Users/Admin/v8proof_reads_a182" and Dr.FLOOR_MB == "5500" and Dr.RH0_SHA == A.B.RH_SHA and Dr.REUSED == {"A157_C0R0_s0": 9019} and Dr.RUNLIST == ["U2D10_s0", "U2D30_s0"] and Dr.A181_RUNLIST == A.REUSED181
    src = open(R2 + "/ac_reads_driver_a182.py", encoding="utf-8").read()
    assert "free_c_gb() < 5" in src and "CGATE, FLOOR_MB" in src and "r1(label, ck, s)" in src and "a182_cfg_export" in src and "LEVEL[run]" in src and "ceiling(label, npz, 2)" in src and "for lv in (1, 2)" not in src
    assert "_tokgrid.npy" in src and src.count("os.remove(") == 1 and "U2D10_s0|U2" in src and "U2D30_s0|U2" in src and "U2_s0|U2" in src
    assert os.path.exists(Dr.CEIL) and os.path.exists(Dr.OWNP) and "actcons180/read/reader_ceiling_a180.py" in src
    assert os.path.exists(f"C:/Users/Admin/v8proof_reads_a180/anticopy/A180_U2_s0/ext/WUA_RH_s{Dr.SEED('A180_U2_s0')}.npz")


def test_family_reader_tables_and_empty_pull(tmp_path):
    F = load(R2 + "/read_acfam_a182.py", "rfam182")
    assert F.LEVER_PAIRS == {"U2D10-C0R0": ("U2D10", "C0R0"), "U2D30-C0R0": ("U2D30", "C0R0")} and F.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")}
    assert F.SEEDS_ALL == {"C0R0": (0,), "U2D10": (0,), "U2D30": (0,), "C0R0b": (0,)} and F.MODULE_SHA == "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73" and F.B_BOOT == 2000
    out = tmp_path / "o"; pull = tmp_path / "p"; pull.mkdir()
    r = subprocess.run([PY, "-I", "-B", R2 + "/read_acfam_a182.py", "--pull", str(pull), "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-500:]
    j = json.load(open(out / "READ_ACFAM.json"))
    assert set(j["bar3"]["ADD182"]["PASS_or_FAIL"]) == {"U2D10-C0R0", "U2D30-C0R0"} and all(v == "INCOMPLETE" for v in j["bar3"]["ADD182"]["PASS_or_FAIL"].values())
    n = A.decide(imags(), CSTAR, j, {A10: True, A30: True}, FLOORS, NEG3, OWN_ON)["names"]; assert n[A10].startswith("PENDING") and n[A30].startswith("PENDING")


def test_queue_dry_run_lists_two_runs(tmp_path):
    kit = tmp_path / "kit"; kit.mkdir(); shutil.copy(B2F + "/box2_a182_queue.py", kit / "box2_a182_queue.py")
    (kit / "A182_SHA.json").write_text(json.dumps({"ACX_U2D10_s0": "a" * 64, "ACX_U2D30_s0": "b" * 64}))          # synthetic table: the real checkpoints do not exist yet
    env = dict(os.environ, ACFAM_KIT=V + "/rhacc10k/kit", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([PY, "-I", "-B", str(kit / "box2_a182_queue.py"), "--dry", "--root", str(tmp_path / "root")], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    arms = re.findall(r"^RUN \d+ (\S+) ckpt (\S+)", r.stdout, flags=re.M)
    assert {a: c for a, c in arms} == {"AC_U2D10_s0": "ACX_U2D10_s0", "AC_U2D30_s0": "ACX_U2D30_s0"} and "2 runs listed" in r.stdout, r.stdout[-600:]


def test_sha_table_write_step_and_refusals(tmp_path):
    """the ADD181 lesson: the table is WRITTEN by mk_a182_sha.py --write (not by hand), then verifies; a differing table is refused; a changed checkpoint reads MISMATCH"""
    import hashlib
    kit = tmp_path / "kit"; kit.mkdir(); shutil.copy(B2F + "/mk_a182_sha.py", kit / "mk_a182_sha.py")
    runs = tmp_path / "runs"; shas = {}
    for r in (M_NAMES := ("U2D10_s0", "U2D30_s0")):
        d = runs / f"A182_{r}"; (d / "train").mkdir(parents=True); data = (r * 50).encode(); (d / "train/ckpt_last.pt").write_bytes(data)
        shas[r] = hashlib.sha256(data).hexdigest(); (d / "RUN_RECORD.json").write_text(json.dumps({"ckpt_sha256": shas[r]}))
    env = dict(os.environ, A182_RUNS=str(runs))
    run = lambda *a: subprocess.run([PY, "-I", "-B", str(kit / "mk_a182_sha.py"), *a], capture_output=True, text=True, timeout=120, env=env)
    r = run(); assert r.returncode == 2 and r.stdout.strip() == "NO-TABLE"                                    # no table yet: what stalled ADD181
    r = run("--write"); assert r.returncode == 0 and r.stdout.startswith("WROTE"), r.stdout
    tab = json.load(open(kit / "A182_SHA.json")); assert tab == {"ACX_" + k: v for k, v in shas.items()}
    r = run(); assert r.returncode == 0 and r.stdout.strip() == "OK 2"
    r = run("--write"); assert r.returncode == 0                                                               # idempotent when the files agree
    (runs / "A182_U2D30_s0/train/ckpt_last.pt").write_bytes(b"changed")
    r = run(); assert r.returncode == 2 and r.stdout.strip() == "MISMATCH U2D30_s0"
    r = run("--write"); assert r.returncode == 2 and "differs" in r.stdout or "RUN_RECORD" in r.stdout          # a differing table or record is refused, never overwritten
    assert json.load(open(kit / "A182_SHA.json")) == tab
    os.remove(runs / "A182_U2D10_s0/train/ckpt_last.pt"); assert run("--write").returncode == 2


def test_drive_and_launcher_write_the_table_before_the_queue():
    d = open(B2F + "/drive_a182.sh", encoding="utf-8").read(); n = open(NA + "/run_a182_reads.sh", encoding="utf-8").read()
    assert "mk_a182_sha.py --write" in d and "A182_SHA.json absent after --write" in d and d.index("A182_SHA.json absent") < d.index("box2_a182_queue.py --dry'")
    assert "--write" in n and "A182_SHA.json absent after --write" in n and "exit 4" in n and n.index("--write") < n.index("run_reads_a182.cmd")


def test_sha_table_script_refuses_without_checkpoints(tmp_path):
    kit = tmp_path / "kit"; kit.mkdir(); shutil.copy(B2F + "/mk_a182_sha.py", kit / "mk_a182_sha.py")          # a copy: the real table next to the real script may exist by the time this runs
    p = subprocess.run([PY, "-I", "-B", str(kit / "mk_a182_sha.py")], capture_output=True, text=True, timeout=120, env=dict(os.environ, A182_RUNS=str(tmp_path / "none")))
    assert p.returncode == 2 and p.stdout.strip() == "NO-TABLE", p.stdout
    p = subprocess.run([PY, "-I", "-B", str(kit / "mk_a182_sha.py"), "--write"], capture_output=True, text=True, timeout=120, env=dict(os.environ, A182_RUNS=str(tmp_path / "none")))
    assert p.returncode == 2 and p.stdout.strip() == "ABSENT U2D10_s0" and not (kit / "A182_SHA.json").exists(), p.stdout
    src = open(B2F + "/mk_a182_sha.py", encoding="utf-8").read(); assert 'NAMES = ("U2D10_s0", "U2D30_s0")' in src and "A182_{" not in src.replace("%s/A182_%s", "")


def test_cmd_files_pass_byte_check():
    chk = load(B2F + "/check_cmd.py", "chk")
    q = open(B2F + "/a182_q.cmd", "rb").read(); lit = r"D:\tanitad\rhacc10k\kit\box2_a182_queue.py"
    assert chk.check(q, [lit]) is None
    assert chk.check(open(B2F + "/run_drive_a182.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\b2fam\drive_a182.out"]) is None
    assert chk.check(open(NA + "/run_reads_a182.cmd", "rb").read(), [r"F:\TanitAD-scratch\v8proof\anticopy\read2\ac_reads_driver_a182.py", r"v8proof_reads_a182\driver_a182.out"]) is None
    assert chk.check(q.replace(b"\\tanitad", b"\tanitad"), [lit]) is not None and chk.check(q.replace(b"\r\n", b"\n"), [lit]) is not None


GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
NEWFILES = [R2 + "/assemble_a182.py", R2 + "/ac_reads_driver_a182.py", R2 + "/read_acfam_a182.py", R2 + "/a182_cfg_export.py", V + "/anticopy/b2/read/wua_a182.py",
            B2F + "/box2_a182_queue.py", B2F + "/mk_a182_sha.py", B2F + "/drive_a182.sh", B2F + "/a182_q.cmd", B2F + "/run_drive_a182.cmd",
            NA + "/run_a182_reads.sh", NA + "/run_reads_a182.cmd", NA + "/watch_a182_reads.sh", NA + "/run_assemble_a182.sh", NA + "/test_assemble_a182.py", NA + "/adam_sat182.py", NA + "/pull_a182.sh", NA + "/verify_a182_local.sh"]


def test_shell_scripts_parse_and_python_compiles():
    for f in NEWFILES:
        if f.endswith(".sh"):
            r = subprocess.run([GIT_BASH, "-n", f], capture_output=True, text=True, timeout=60); assert r.returncode == 0, (f, r.stderr)
        if f.endswith(".py"): compile(open(f, encoding="utf-8").read(), f, "exec")


def test_launch_scripts_gate_and_markers():
    t = open(NA + "/run_a182_reads.sh", encoding="utf-8").read()
    assert "PULLED.txt" in t and "BANKED.txt" in t and "REFUSED" in t and "a182_reads.pids" in t and "0x08000200" in t and "run_reads_a182.cmd" in t and "run_drive_a182.cmd" in t and "exit 6" in t and "mk_a182_sha.py" in t and "v8proof_reads_a181" in t
    w = open(NA + "/watch_a182_reads.sh", encoding="utf-8").read()
    assert "A182READS_STOP" in w and "A182READS_DEAD" in w and "A182READS_ALLDONE" in w and "A182_READS_DONE.txt" in w and "ZZA182-DONE" in w and "a180" not in w.lower()
    a = open(NA + "/run_assemble_a182.sh", encoding="utf-8").read()
    assert "read_acfam_a182.py" in a and "assemble_a182.py" in a and "AC_C0R0b_s0" in a and "AC_C0R0_s0" in a and "AC_U2D10:AC_C0R0,AC_U2D30:AC_C0R0" in a and "verify_pull.py" in a and "a180" not in a.lower() and "adam_sat182.py" in a and "ADAM_SAT_A182.json" in a
    d = open(B2F + "/drive_a182.sh", encoding="utf-8").read()
    assert 'RUNS="U2D10_s0 U2D30_s0"' in d and "BOX2_BUSY.txt" in d and "2 runs listed" in d and "ZZA182-DONE" in d and "chain_rhacc.sh a182_q" in d and "a180" not in d.lower() and "L1F" not in d


def test_banned_words_and_addresses_absent_in_every_new_file():
    banned = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "corr" + "ection", "with" + "drawn", "no lon" + "ger", "closed " + "loop"]
    ip = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for f in NEWFILES:
        if not os.path.exists(f): continue
        t = open(f, encoding="utf-8", errors="replace").read().lower()
        for w in banned: assert w not in t, (f, w)
        assert not ip.search(t), f
        assert not re.search(r"hf_[a-z0-9]{20,}", t), f
