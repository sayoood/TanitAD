"""r10_s3_outcome: one synthetic case per outcome row of PREREG_R10S3.md DRAFT sec. 6.1 / 6.2, a RED arm per clause (mutate the clause: the case must change), a refusal test per missing input,
and the OFF-identity of the existing S2 / S3 kit. Pure records, no score files. Run the WHOLE file."""
import copy
import json
import os

import pytest

import r10_rules as RR
import r10_s3 as S3
import r10_s3_outcome as O

KIT_CODE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")
T = ("s0", "s1")


# ---------------------------------------------------------------------------------------------------------------------- synthetic records
def ci(d, w=0.5):
    return {"status": "OK", "lo": d - w, "hi": d + w}


def pcell(d, w=0.5, drive_status="OK"):
    c = {"delta_x100": d, "log": {"lo": d - w, "hi": d + w}, "drive": {"status": drive_status, "lo": d - w, "hi": d + w}}
    ok = drive_status == "OK"
    c["separated_above_0_log_and_drive"] = bool(ok and d - w > 0)
    c["separated_below_0_log_and_drive"] = bool(ok and d + w < 0)
    return c


def make_pair(t, h=(90.0, 90.1), f=(87.9, 88.0), a1xc=(2.0, 2.0), hf_w=0.2, drive_status="OK"):
    n = int(t[1:])
    hm = {i: pcell(h[k] - 85.0, 0.5) for k, i in enumerate(T)}
    return {"id": "R10S3_HF_PAIR", "training_seed": n, "read_step": 21837, "reads_x100": {"H": {"s0": h[0], "s1": h[1]}, "F": {"s0": f[0], "s1": f[1]}, "A1XC": {"s0": 85.0, "s1": 85.0}},
            "delta_HF": {f"i{k}": pcell(h[k] - f[k], hf_w, drive_status) for k in (0, 1)}, "H_minus_A1XC": hm, "failed_controls": [], "status": "OK", "guard_metrics_HF": {},
            "inference_seed_gap_x100_per_arm": {"H": abs(h[0] - h[1]), "F": abs(f[0] - f[1])}}


def fam_cells(worse=()):
    """every DECIDING cell at delta 0, not separated; names in ``worse`` are separated on their WORSE side."""
    out = {"tactical": {}, "strategic": {}}
    for name, (fam, side) in O.DECIDING.items():
        if name in worse:
            c = {"status": "OK", "delta": -0.1, "lo": -0.2, "hi": -0.05} if side == "lower" else {"status": "OK", "delta": 0.1, "lo": 0.05, "hi": 0.2}
        else:
            c = {"status": "OK", "delta": 0.0, "lo": -0.01, "hi": 0.01}
        out[fam][name] = c
    out["strategic"]["s_goal_route_progress_token_ratio"] = {"status": "OK", "delta": 0.0, "lo": -0.1, "hi": 0.1}
    return out


def make_conv(slope_h=1.0, slope_f=1.0):
    def arm(sl):
        return {"18717": {"s0": 80.0, "s1": 80.1}, "21837": {"s0": 80.0 + sl, "s1": 80.1 + sl}}
    return {t: {"H": arm(slope_h), "F": arm(slope_f)} for t in T}


def loss_tail(converged=True):
    flat = [1.0 + (0.01 if k % 2 else -0.01) for k in range(16)]
    falling = [2.0 - 0.07 * k + (0.005 if k % 2 else -0.005) for k in range(16)]
    return {t: {"H": flat if converged else falling, "F": flat} for t in T}


def make_inputs(**kw):
    pairs = kw.pop("pairs", None) or {t: make_pair(t) for t in T}
    inp = {"pairs": pairs, "controls": {n: {"pass": True} for n in O.REQUIRED_CONTROLS},
           "families": {t: {i: fam_cells() for i in T} for t in T},
           "mechanism_check": {"K_SHUF": {"s0": "LIVE", "s1": "LIVE"}, "O_TGP4_headroom": {"s0": 3.0, "s1": 3.0}},
           "cap_slices": {"merge": {"n": 120, "pdms": {i: {"status": "OK", **pcell(0.5, 0.2)} for i in T}}, "rare": {"n": 12, "pdms": {i: {"status": "OK", **pcell(-5.0, 0.2)} for i in T}}},
           "strategic_loss": loss_tail(True), "convergence": make_conv()}
    inp.update(kw)
    return inp


def run(**kw):
    return O.compute_outcome(make_inputs(**kw))


def floor_pairs():
    return {"s0": make_pair("s0", h=(88.5, 88.6), f=(88.0, 88.1)), "s1": make_pair("s1", h=(89.5, 89.6), f=(89.0, 89.1))}


def strip_flags(pairs):
    """drop the stored separated flags so a mutated recomputation is not caught by the stored-flag cross-check"""
    for p in pairs.values():
        for c in list(p["delta_HF"].values()) + list(p["H_minus_A1XC"].values()):
            c.pop("separated_above_0_log_and_drive", None)
            c.pop("separated_below_0_log_and_drive", None)
    return pairs


def seed_split_pairs():
    """training pair s1 is not separated (CI straddles 0 at one inference seed); s0 clearly is."""
    s1 = make_pair("s1")
    s1["delta_HF"]["i0"] = pcell(2.1, 2.5)                  # delta 2.1 but a CI of [-0.4, 4.6]: not separated; the pair's mean gain is still well above the floors
    return {"s0": make_pair("s0"), "s1": s1}


# ---------------------------------------------------------------------------------------------------------------------- 6.1 outcome rows
def test_PASS_names_the_uplink_off_follow_up_and_is_draft_marked(monkeypatch):
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", None)         # the DRAFT-card state this test pins (the real card was sealed 2026-12-15: r10_s3.py:35)
    r = run()
    assert r["outcome"] == "PASS" and r["H1"]["holds"] and r["H2"]["holds"] and r["H3"]["holds"] and r["H4"]["holds"] and r["convergence_guard"]["tripped"] is False
    assert "uplink-OFF R10-H" in r["named_next_arm"] and "--uplink-grad off" in r["named_next_arm"]
    assert r["mark"] == "DRAFT-CARD" and r["card_sealed"] is False and r["presentable"] is False and "not_presentable_reason" in r
    assert r["R10_DD"]["outcome"] == "PASS"
    assert len(r["disclosures"]) == 4 and any("UNDER-STATES" in d for d in r["disclosures"])


def test_PASS_with_the_real_sealed_card_is_not_draft_marked_and_is_presentable():
    assert S3.CARD_SEALED_SHA256 is not None and len(S3.CARD_SEALED_SHA256) == 64          # the real constant: the card is sealed
    r = run()
    assert r["outcome"] == "PASS" and r["mark"] is None and r["card_sealed"] is True and r["presentable"] is True and "not_presentable_reason" not in r   # r10_s3_outcome.py:383-385,431


def test_PASS_OFF_UNCONVERGED_when_F_is_still_climbing_faster_than_H_by_more_than_the_sample_F_inf():
    r = run(convergence=make_conv(slope_h=0.5, slope_f=1.0))              # F rises 0.5 faster; sample F_inf = 0.1
    assert r["outcome"] == "PASS-OFF-UNCONVERGED" and r["convergence_guard"]["tripped"] is True
    assert "24,956 + 6,239" in r["named_next_arm"]
    assert abs(r["convergence_guard"]["threshold_sample_F_inf_x100"] - 0.1) < 1e-9
    assert abs(r["convergence_guard"]["slopes_x100"]["s0"]["F_slope_exceeds_H_by"] - 0.5) < 1e-9


def test_convergence_guard_edge_exactly_the_threshold_does_not_trip_and_either_pair_trips():
    c = make_conv(0.5, 0.5 + 0.1)
    assert run(convergence=c)["outcome"] == "PASS"                         # exceeds by 0.1 == threshold 0.1: "more than" is strict (float tolerance aside)
    c = make_conv()
    c["s1"]["F"]["21837"] = {"s0": 82.0, "s1": 82.1}                       # only the s1 pair's F rises
    assert run(convergence=c)["outcome"] == "PASS-OFF-UNCONVERGED"


def test_NULL_when_H2_fails_the_gain_is_below_twice_the_larger_floor():
    pairs = floor_pairs()                                                                                      # F_train 1.0 -> floor 2.0 > mean delta 0.5
    r = run(pairs=pairs)
    assert r["H1"]["holds"] is True and r["H2"]["holds"] is False and r["outcome"] == "NULL"
    assert r["H2"]["F_train"] > 0.9 and r["H2"]["required_x100"] >= 2 * r["H2"]["F_train"] - 1e-9
    assert "navhard" in r["named_next_arm"] and "K-SHUF" in r["named_next_arm"]


def test_NULL_on_a_seed_split_one_pair_separated_above_and_the_other_not():
    r = run(pairs=seed_split_pairs())
    assert r["H1"]["holds"] is False and r["outcome"] == "NULL" and r["H1"]["cells"]["s1/s0"]["separated_above"] is False
    assert "navhard" in r["named_next_arm"]


def test_NULL_seed_split_below_is_still_NULL_unless_all_four_cells_are_below():
    pairs = {"s0": make_pair("s0"), "s1": make_pair("s1", h=(87.0, 87.0), f=(88.0, 88.0), hf_w=0.5)}      # s1 cells at -1.0, [-1.5,-0.5]: separated below; s0 above
    r = run(pairs=pairs)
    assert r["outcome"] == "NULL" and not r["H1"]["holds"]


def test_NULL_with_STRATEGIC_UNCONVERGED_names_the_strategic_prefit_and_keeps_the_plan_arm_beside():
    r = run(pairs=seed_split_pairs(), strategic_loss=loss_tail(False))
    assert r["outcome"] == "NULL" and r["STRATEGIC_UNCONVERGED"]["flag"] is True
    assert "pre-fit" in r["named_next_arm"] and "HYPOTHESIS" in r["named_next_arm"] and "navhard" in r["named_next_arm_also"][0]
    assert r["STRATEGIC_UNCONVERGED"]["per_run"]["H_s0"]["still_falling"] is True and r["STRATEGIC_UNCONVERGED"]["per_run"]["F_s0"]["still_falling"] is False


def test_STRATEGIC_UNCONVERGED_does_not_change_the_next_arm_of_a_PASS_or_a_family_guard_row():
    r = run(strategic_loss=loss_tail(False))
    assert r["outcome"] == "PASS" and r["STRATEGIC_UNCONVERGED"]["flag"] is True and "uplink-OFF" in r["named_next_arm"]


def test_NULL_FAMILY_GUARD_when_H1_H2_hold_and_a_deciding_cell_is_separated_worse_at_all_four_cells():
    fam = {t: {i: fam_cells(worse=("TAC_traj_lat_correct",)) for i in T} for t in T}
    r = run(families=fam)
    assert r["outcome"] == "NULL (FAMILY-GUARD)" and r["H3"]["tripped_cells"] == ["TAC_traj_lat_correct"]
    assert "uplink-OFF R10-H" in r["named_next_arm"] and r["convergence_guard"]["evaluated"] is False
    assert len(r["pi_list_every_separated_worse_row"]["families"]) == 4


def test_family_guard_needs_BOTH_inference_seeds_of_BOTH_pairs_a_single_cell_goes_to_the_PI_but_does_not_trip():
    fam = {t: {i: fam_cells() for i in T} for t in T}
    fam["s1"]["s0"] = fam_cells(worse=("s_dec_adherent", "tgp_err_m"))
    r = run(families=fam)
    assert r["outcome"] == "PASS" and r["H3"]["holds"] is True
    assert {x["row"] for x in r["pi_list_every_separated_worse_row"]["families"]} == {"s_dec_adherent s1 s0", "tgp_err_m s1 s0"}


def test_family_worse_side_is_per_cell_lower_for_correctness_higher_for_errors():
    for name, (fam, side) in O.DECIDING.items():
        f = {t: {i: fam_cells(worse=(name,)) for i in T} for t in T}
        assert run(families=f)["outcome"] == "NULL (FAMILY-GUARD)", name
        better = fam_cells()
        better[fam][name] = {"status": "OK", "delta": 0.1, "lo": 0.05, "hi": 0.2} if side == "lower" else {"status": "OK", "delta": -0.1, "lo": -0.2, "hi": -0.05}
        assert run(families={t: {i: better for i in T} for t in T})["outcome"] == "PASS", name       # separated on the BETTER side never trips


def test_INCOMPLETE_FAMILIES_when_a_deciding_cell_is_unavailable_never_a_pass():
    fam = {t: {i: fam_cells() for i in T} for t in T}
    fam["s0"]["s0"]["tactical"]["tgp_err_m"] = {"status": "UNAVAILABLE", "reason": "no tgp_xy in the seam", "n": 12146}
    r = run(families=fam)
    assert r["outcome"] == "INCOMPLETE_FAMILIES" and r["H3"]["missing_cells"][0]["cell"] == "tgp_err_m" and r["presentable"] is False
    assert "work item" in r["named_next_arm"] or "compute the missing" in r["named_next_arm"]


def test_ADVERSE_needs_every_cell_separated_below_and_names_selection_only_prior():
    pairs = {t: make_pair(t, h=(86.0, 86.1), f=(88.0, 88.1)) for t in T}
    r = run(pairs=pairs)
    assert r["outcome"] == "ADVERSE" and "selection-only prior" in r["named_next_arm"]
    assert r["pi_list_every_separated_worse_row"]["pdms_H_minus_F_separated_below"] == ["s0/s0", "s0/s1", "s1/s0", "s1/s1"]
    assert r["R10_DD"]["outcome"] == "FAIL"


def test_FAIL_BUILD_on_a_failed_control_withholds_the_verdict_and_the_DD_read():
    c = {n: {"pass": True} for n in O.REQUIRED_CONTROLS}
    c["C-UPLINK"] = {"pass": False}
    r = run(controls=c)
    assert r["outcome"] == "FAIL-BUILD" and r["H4"]["failed"] == ["C-UPLINK"] and "verdict_withheld_reason" in r and r["presentable"] is False
    assert "new gate token" in r["named_next_arm"] and r["R10_DD"]["outcome"].startswith("NOT-DECIDED")


def test_FAIL_BUILD_on_a_pair_record_with_a_failed_control():
    pairs = {t: make_pair(t) for t in T}
    pairs["s1"]["failed_controls"] = ["C_EQHF"]
    pairs["s1"]["status"] = "STOPPED_CONTROL_FAILED"
    assert run(pairs=pairs)["outcome"] == "FAIL-BUILD"


def test_STOPPED_BY_RULE_needs_both_inference_seeds_decorative_and_both_headrooms_below_1():
    mc = {"K_SHUF": {"s0": "DECORATIVE", "s1": "DECORATIVE"}, "O_TGP4_headroom": {"s0": 0.4, "s1": 0.9}}
    r = O.compute_outcome({"mechanism_check": mc})                 # the pairs are not even needed: the seed-1 pair was never launched
    assert r["outcome"] == "STOPPED-BY-RULE" and "goal-allocated candidate group" in r["named_next_arm"] and "OPEN" in r["named_next_arm"]
    r = O.compute_outcome({"mechanism_check": mc, "stop_next": {"fan_has_goal_consistent_candidates": False}})
    assert r["named_next_arm"].startswith("the goal-allocated candidate group")
    r = O.compute_outcome({"mechanism_check": mc, "stop_next": {"fan_has_goal_consistent_candidates": True}})
    assert r["named_next_arm"].startswith("attached hierarchy features")
    for bad in ({"K_SHUF": {"s0": "DECORATIVE", "s1": "LIVE"}, "O_TGP4_headroom": {"s0": 0.4, "s1": 0.9}},
                {"K_SHUF": {"s0": "DECORATIVE", "s1": "DECORATIVE"}, "O_TGP4_headroom": {"s0": 0.4, "s1": 1.0}}):
        r = run(mechanism_check=bad)
        assert r["outcome"] == "PASS" and r["stop_rule"]["fires"] is False
    assert run(mechanism_check={"K_SHUF": {"s0": "DECORATIVE", "s1": "LIVE"}, "O_TGP4_headroom": {"s0": 0.4, "s1": 0.9}})["stop_rule"]["split_across_inference_seeds_reported_to_PI"] is True


# ---------------------------------------------------------------------------------------------------------------------- floors
def test_floors_F_train_and_F_inf_as_the_card_defines_them():
    pairs = {"s0": make_pair("s0", h=(90.0, 90.4), f=(88.0, 88.1)), "s1": make_pair("s1", h=(90.6, 90.8), f=(88.1, 88.3))}
    fl = run(pairs=pairs)["floors"]
    # PDMS_H(s0) 90.2, PDMS_H(s1) 90.7 -> 0.5; PDMS_F(s0) 88.05, PDMS_F(s1) 88.2 -> 0.15
    assert abs(fl["F_train"] - 0.5) < 1e-9 and abs(fl["F_train_terms"]["F"] - 0.15) < 1e-9
    # inference gaps: H s0 0.4, F s0 0.1, H s1 0.2, F s1 0.2 -> max over the four reads 0.4
    assert abs(fl["F_inf"] - 0.4) < 1e-9 and "UNDER-STATES" in fl["F_train_disclosure"]
    assert fl["F_inf_a1xc_navtest_beside"] == 0.0709


def test_H2_uses_the_mean_of_the_four_deltas_against_twice_the_larger_floor():
    pairs = {"s0": make_pair("s0", h=(90.0, 90.4), f=(88.0, 88.1)), "s1": make_pair("s1", h=(90.6, 90.8), f=(88.1, 88.3))}
    h2 = run(pairs=pairs)["H2"]
    assert abs(h2["mean_delta_x100"] - ((2.0 + 2.3 + 2.5 + 2.5) / 4.0)) < 1e-9 and abs(h2["required_x100"] - 1.0) < 1e-9 and h2["holds"] is True


# ---------------------------------------------------------------------------------------------------------------------- 6.2 R10-DD
def test_DD_PASS_FAIL_rows_and_their_named_next_arms():
    assert run()["R10_DD"]["outcome"] == "PASS"
    low = {t: make_pair(t, h=(86.0, 86.1), f=(84.0, 84.1)) for t in T}            # separated above F, below 88.1 (D-a fails); A1XC read at 85 so D-b holds
    r = run(pairs=low)["R10_DD"]
    assert r["D_a"]["holds"] is False and r["D_b"]["holds"] is True and r["outcome"] == "FAIL" and "sub-score" in r["named_next_arm"]
    assert "L6 RL" in run(pairs=low, dd_attribution={"ep_ttc_misses": True})["R10_DD"]["named_next_arm"]
    assert "L5 cameras" in run(pairs=low, dd_attribution={"e_fov_bound_large": True})["R10_DD"]["named_next_arm"]
    assert "L7 backbone" in run(pairs=low, dd_attribution={"g4_trunk": True})["R10_DD"]["named_next_arm"]


def test_DD_D_b_is_a_matched_s0_comparison_and_needs_both_inference_seeds_and_EQ_A1XC():
    pairs = {t: make_pair(t) for t in T}
    pairs["s0"]["H_minus_A1XC"]["s1"] = pcell(0.0, 0.5)                         # not separated at inference seed 1
    r = run(pairs=pairs)["R10_DD"]
    assert r["D_b"]["holds"] is False and r["outcome"] == "FAIL"
    pairs = {t: make_pair(t) for t in T}
    pairs["s1"]["H_minus_A1XC"]["s0"] = pcell(0.0, 0.5)                         # the CROSS-seed comparison is beside, never deciding
    assert run(pairs=pairs)["R10_DD"]["outcome"] == "PASS"
    c = {n: {"pass": True} for n in O.REQUIRED_CONTROLS}
    c["C-EQ"] = {"pass": False}
    r = run(controls=c)                                                          # EQ-A1XC failing is a control failure AND voids D-b
    assert r["R10_DD"]["D_b"]["C_EQ"] is False and r["R10_DD"]["outcome"] != "PASS"


def test_DD_CAP_GUARD_trips_only_on_n_ge_50_separated_worse_at_both_inference_seeds():
    sl = {"merge": {"n": 120, "pdms": {i: {"status": "OK", **pcell(-3.0, 0.5)} for i in T}}}
    r = run(cap_slices=sl)["R10_DD"]
    assert r["CAP_GUARD"]["holds"] is False and r["outcome"] == "FAIL" and r["CAP_GUARD"]["tripped_slices"] == ["merge"] and "CAP trip sends every failing slice to the PI" in r["named_next_arm"]
    one = {"merge": {"n": 120, "pdms": {"s0": {"status": "OK", **pcell(-3.0, 0.5)}, "s1": {"status": "OK", **pcell(0.0, 0.5)}}}}
    r = run(cap_slices=one)
    assert r["R10_DD"]["CAP_GUARD"]["holds"] is True and r["R10_DD"]["CAP_GUARD"]["pi_list"][0]["deciding"] is False
    under = {"tiny": {"n": 49, "pdms": {i: {"status": "OK", **pcell(-9.0, 0.5)} for i in T}}}
    r = run(cap_slices=under)["R10_DD"]
    assert r["CAP_GUARD"]["holds"] is True and r["CAP_GUARD"]["underpowered_slices"] == ["tiny"]


def test_beside_only_reports_dose_shares_and_E5_never_decide():
    d = {"band": [0.05, 0.15], "shares": {"H_s0": 0.30, "F_s0": 0.28, "H_s1": 0.10, "F_s1": 0.30}}
    r = run(dose=d, e5={"mixing": 0.131})
    assert r["outcome"] == "PASS" and r["beside_only"]["dose"]["outside_band_in_BOTH_arms_report_to_PI"] == ["s0"]
    assert r["beside_only"]["E5_tac_situation_mixing"]["role"].startswith("reported to the PI")
    assert run()["beside_only"]["dose"]["status"].startswith("NOT SUPPLIED")


# ---------------------------------------------------------------------------------------------------------------------- the seal flag
def test_presentable_only_when_the_card_is_sealed_and_nothing_else_is_wrong(monkeypatch):
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", "0" * 64)
    r = run()
    assert r["card_sealed"] is True and r["presentable"] is True and r["mark"] is None and "not_presentable_reason" not in r
    p = {t: make_pair(t) for t in T}
    p["s0"]["WARNING"] = "DRY RUN on STAND-IN data"
    assert run(pairs=p)["presentable"] is False
    assert run(dry_standin=True)["presentable"] is False


# ---------------------------------------------------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("key", ["pairs", "controls", "families", "mechanism_check", "cap_slices", "strategic_loss"])
def test_REFUSES_when_a_required_input_is_missing(key):
    inp = make_inputs()
    del inp[key]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        O.compute_outcome(inp)


def test_REFUSES_when_the_convergence_snapshots_are_missing_but_only_if_H1_H4_hold():
    inp = make_inputs()
    del inp["convergence"]
    with pytest.raises(O.OutcomeRefusal, match="convergence"):
        O.compute_outcome(inp)
    inp = make_inputs(pairs=seed_split_pairs())
    del inp["convergence"]
    assert O.compute_outcome(inp)["outcome"] == "NULL"                           # the guard is evaluated only when H1-H4 hold (sec. 3.2 point 5)
    inp = make_inputs()
    del inp["convergence"]["s1"]["F"]["18717"]
    with pytest.raises(O.OutcomeRefusal, match="18717"):
        O.compute_outcome(inp)


@pytest.mark.parametrize("t,i", [("s0", "i0"), ("s0", "i1"), ("s1", "i0"), ("s1", "i1")])
def test_REFUSES_when_one_of_the_four_training_inference_cells_is_absent(t, i):
    inp = make_inputs()
    del inp["pairs"][t]["delta_HF"][i]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        O.compute_outcome(inp)
    inp = make_inputs()
    del inp["pairs"][t]["reads_x100"]["F"]["s" + i[1]]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        O.compute_outcome(inp)


def test_REFUSES_a_missing_pair_a_wrong_pair_record_and_an_inconsistent_one():
    inp = make_inputs()
    del inp["pairs"]["s1"]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        O.compute_outcome(inp)
    inp = make_inputs()
    inp["pairs"]["s1"] = copy.deepcopy(inp["pairs"]["s0"])
    with pytest.raises(O.OutcomeRefusal, match="training seed"):
        O.compute_outcome(inp)
    inp = make_inputs()
    inp["pairs"]["s0"]["read_step"] = 24956
    with pytest.raises(O.OutcomeRefusal, match="21,837"):
        O.compute_outcome(inp)
    inp = make_inputs()
    inp["pairs"]["s0"]["reads_x100"]["H"]["s0"] = 91.5                           # delta no longer equals H - F of its own reads
    with pytest.raises(O.OutcomeRefusal, match="inconsistent"):
        O.compute_outcome(inp)


def test_REFUSES_a_separated_claim_that_rests_on_one_estimator_only():
    pairs = {t: make_pair(t) for t in T}
    pairs["s0"] = make_pair("s0", drive_status="CANNOT-RULE")                    # log CI separates, the nuplan_drive CI cannot rule
    with pytest.raises(O.OutcomeRefusal, match="ONE estimator"):
        run(pairs=pairs)
    pairs = {t: make_pair(t) for t in T}
    pairs["s1"]["delta_HF"]["i0"]["separated_above_0_log_and_drive"] = False     # a stored flag that disagrees with its own CI
    with pytest.raises(O.OutcomeRefusal, match="disagrees"):
        run(pairs=pairs)
    sl = {"merge": {"n": 120, "pdms": {i: {"status": "OK", **pcell(-3.0, 0.5, drive_status="CANNOT-RULE")} for i in T}}}
    with pytest.raises(O.OutcomeRefusal, match="ONE estimator"):
        run(cap_slices=sl)
    # a log CI that does NOT separate, with a drive that cannot rule, is simply not separated (no refusal)
    pairs = {t: make_pair(t, h=(88.2, 88.2), f=(88.0, 88.0), hf_w=0.5, drive_status="CANNOT-RULE") for t in T}
    assert run(pairs=pairs)["outcome"] == "NULL"


def test_REFUSES_missing_control_malformed_control_missing_family_cell_and_short_loss_tail():
    c = {n: {"pass": True} for n in O.REQUIRED_CONTROLS}
    del c["C-LEAK"]
    with pytest.raises(O.OutcomeRefusal, match="C-LEAK"):
        run(controls=c)
    c = {n: {"pass": True} for n in O.REQUIRED_CONTROLS}
    c["C-ZG"] = {"pass": "yes"}
    with pytest.raises(O.OutcomeRefusal, match="C-ZG"):
        run(controls=c)
    fam = {t: {i: fam_cells() for i in T} for t in T}
    del fam["s1"]["s1"]["strategic"]["s_goal_endpoint_error_m"]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        run(families=fam)
    fam = {t: {i: fam_cells() for i in T} for t in T}
    del fam["s0"]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        run(families=fam)
    ls = loss_tail(True)
    ls["s0"]["H"] = ls["s0"]["H"][:4]
    with pytest.raises(O.OutcomeRefusal, match="tail"):
        run(strategic_loss=ls)
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        run(cap_slices={})


def test_REFUSES_a_malformed_mechanism_check_and_a_non_finite_number():
    with pytest.raises(O.OutcomeRefusal, match="DECORATIVE nor LIVE"):
        run(mechanism_check={"K_SHUF": {"s0": "maybe", "s1": "LIVE"}, "O_TGP4_headroom": {"s0": 1.0, "s1": 1.0}})
    pairs = {t: make_pair(t) for t in T}
    pairs["s0"]["reads_x100"]["H"]["s0"] = float("nan")
    with pytest.raises(O.OutcomeRefusal, match="finite"):
        run(pairs=pairs)


def test_cli_writes_the_outcome_file_and_refuses_by_exit_2(tmp_path, capsys):
    ip, out = str(tmp_path / "in.json"), str(tmp_path / "out")
    json.dump(make_inputs(), open(ip, "w"))
    assert O.main(["--inputs", ip, "--out-dir", out]) == 0
    assert json.load(open(os.path.join(out, "R10S3_OUTCOME.json")))["outcome"] == "PASS"
    bad = make_inputs()
    del bad["controls"]
    json.dump(bad, open(ip, "w"))
    assert O.main(["--inputs", ip, "--out-dir", str(tmp_path / "out2")]) == 2 and not os.path.exists(str(tmp_path / "out2" / "R10S3_OUTCOME.json"))
    pairs = {t: str(tmp_path / f"p{t}.json") for t in T}
    for t in T:
        json.dump(make_pair(t), open(pairs[t], "w"))
    json.dump(make_inputs(pairs=pairs), open(ip, "w"))                            # a str value is a JSON path
    assert O.main(["--inputs", ip, "--out-dir", out]) == 0


# ---------------------------------------------------------------------------------------------------------------------- RED arms: mutate the clause, the case must change
def _changed(monkeypatch, expect_outcome, mutate, **kw):
    assert run(**kw)["outcome"] == expect_outcome                                # the unmutated case reads its row
    mutate(monkeypatch)
    return run(**kw)["outcome"]


def test_RED_H1_a_sep_above_that_is_always_true_turns_the_seed_split_into_a_PASS(monkeypatch):
    got = _changed(monkeypatch, "NULL", lambda m: m.setattr(RR, "sep_above", lambda r: True), pairs=strip_flags(seed_split_pairs()))
    assert got != "NULL"


def test_RED_H2_a_zero_multiplier_turns_the_noise_level_gain_into_a_PASS(monkeypatch):
    pairs = floor_pairs()
    assert _changed(monkeypatch, "NULL", lambda m: m.setattr(O, "H2_MULT", 0.0), pairs=pairs) == "PASS"


def test_RED_F_inf_a_floor_that_ignores_inference_seeds_flips_a_case_the_floor_decides(monkeypatch):
    pairs = {"s0": make_pair("s0", h=(90.0, 90.4), f=(88.0, 88.0)), "s1": make_pair("s1", h=(90.0, 90.4), f=(88.0, 88.0))}   # mean delta 2.2; F_inf 0.4; floor 0.8 -> PASS
    pairs2 = {"s0": make_pair("s0", h=(90.0, 91.4), f=(88.0, 88.0)), "s1": make_pair("s1", h=(90.0, 91.4), f=(88.0, 88.0))}   # F_inf 1.4 -> floor 2.8 > mean 2.7 -> NULL
    assert run(pairs=pairs)["outcome"] == "PASS" and run(pairs=pairs2)["outcome"] == "NULL"
    orig = O.floors

    def no_inf(pp):
        f = orig(pp)
        f["F_inf"] = 0.0
        return f
    monkeypatch.setattr(O, "floors", no_inf)
    assert run(pairs=pairs2)["outcome"] == "PASS"


def test_RED_F_train_a_floor_that_ignores_training_seeds_flips_a_case_the_floor_decides(monkeypatch):
    pairs = floor_pairs()
    orig = O.floors

    def no_train(pp):
        f = orig(pp)
        f["F_train"] = 0.0
        return f
    assert _changed(monkeypatch, "NULL", lambda m: m.setattr(O, "floors", no_train), pairs=pairs) == "PASS"


def test_RED_H3_an_empty_family_table_turns_the_family_guard_row_into_a_PASS(monkeypatch):
    fam = {t: {i: fam_cells(worse=("s_goal_endpoint_error_m",)) for i in T} for t in T}
    assert _changed(monkeypatch, "NULL (FAMILY-GUARD)", lambda m: m.setattr(O, "DECIDING", {k: v for k, v in O.DECIDING.items() if k != "s_goal_endpoint_error_m"}), families=fam) == "PASS"


def test_RED_H3_a_flipped_worse_side_misses_the_trip(monkeypatch):
    fam = {t: {i: fam_cells(worse=("TAC_traj_lat_correct",)) for i in T} for t in T}
    flipped = dict(O.DECIDING)
    flipped["TAC_traj_lat_correct"] = ("tactical", "higher")
    assert _changed(monkeypatch, "NULL (FAMILY-GUARD)", lambda m: m.setattr(O, "DECIDING", flipped), families=fam) == "PASS"


def test_RED_H4_dropping_the_required_controls_turns_FAIL_BUILD_into_a_PASS(monkeypatch):
    c = {n: {"pass": True} for n in O.REQUIRED_CONTROLS}
    c["C-DVB"] = {"pass": False}
    got = _changed(monkeypatch, "FAIL-BUILD", lambda m: m.setattr(O, "REQUIRED_CONTROLS", tuple(n for n in O.REQUIRED_CONTROLS if n != "C-DVB")), controls=c)
    assert got == "PASS"


def test_RED_convergence_guard_a_guard_that_never_trips_turns_PASS_OFF_UNCONVERGED_into_PASS(monkeypatch):
    orig = O.convergence_guard

    def never(conv):
        r = orig(conv)
        r["tripped"] = False
        return r
    assert _changed(monkeypatch, "PASS-OFF-UNCONVERGED", lambda m: m.setattr(O, "convergence_guard", never), convergence=make_conv(0.5, 1.0)) == "PASS"


def test_RED_convergence_guard_a_threshold_of_zero_trips_a_clean_PASS(monkeypatch):
    orig = O.convergence_guard
    c = make_conv(1.0, 1.05)                                                     # F exceeds by 0.05 < the sample F_inf 0.1

    def zero_threshold(conv):
        r = orig(conv)
        r["tripped"] = any(v["F_slope_exceeds_H_by"] > 0 for v in r["slopes_x100"].values())
        return r
    assert _changed(monkeypatch, "PASS", lambda m: m.setattr(O, "convergence_guard", zero_threshold), convergence=c) == "PASS-OFF-UNCONVERGED"


def test_RED_adverse_a_mirror_that_never_fires_leaves_the_ADVERSE_case_a_NULL(monkeypatch):
    pairs = strip_flags({t: make_pair(t, h=(86.0, 86.1), f=(88.0, 88.1)) for t in T})
    assert run(pairs=copy.deepcopy(pairs))["outcome"] == "ADVERSE"
    monkeypatch.setattr(RR, "sep_below", lambda r: False)
    assert run(pairs=pairs)["outcome"] == "NULL"


def test_RED_CAP_GUARD_a_guard_that_never_trips_turns_the_DD_FAIL_into_a_PASS(monkeypatch):
    sl = {"merge": {"n": 120, "pdms": {i: {"status": "OK", **pcell(-3.0, 0.5)} for i in T}}}
    assert run(cap_slices=sl)["R10_DD"]["outcome"] == "FAIL"
    monkeypatch.setattr(RR, "MIN_N_SLICE", 10_000)
    assert run(cap_slices=sl)["R10_DD"]["outcome"] == "PASS"


def test_RED_DD_a_target_of_zero_turns_the_D_a_FAIL_into_a_PASS(monkeypatch):
    low = {t: make_pair(t, h=(86.0, 86.1), f=(84.0, 84.1)) for t in T}
    assert run(pairs=low)["R10_DD"]["outcome"] == "FAIL"
    monkeypatch.setattr(O, "DD_TARGET", 0.0)
    assert run(pairs=low)["R10_DD"]["outcome"] == "PASS"


def test_RED_stop_rule_a_headroom_limit_of_zero_never_stops(monkeypatch):
    mc = {"K_SHUF": {"s0": "DECORATIVE", "s1": "DECORATIVE"}, "O_TGP4_headroom": {"s0": 0.4, "s1": 0.9}}
    assert O.compute_outcome({"mechanism_check": mc})["outcome"] == "STOPPED-BY-RULE"
    monkeypatch.setattr(O, "STOP_HEADROOM", 0.0)
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        O.compute_outcome({"mechanism_check": mc})                               # no longer stops, so the full inputs are demanded


def test_RED_strategic_unconverged_a_noise_floor_of_infinity_hides_the_flag(monkeypatch):
    assert run(strategic_loss=loss_tail(False))["STRATEGIC_UNCONVERGED"]["flag"] is True
    monkeypatch.setattr(O, "MIN_LOSS_TAIL", 8)
    ls = loss_tail(False)
    ls = {t: {a: [v + (50.0 if k % 2 else -50.0) for k, v in enumerate(ls[t][a])] for a in ("H", "F")} for t in T}       # huge step noise: the same fall is inside the noise
    assert run(strategic_loss=ls)["STRATEGIC_UNCONVERGED"]["flag"] is False


def test_RED_seal_a_card_that_is_sealed_in_the_mutant_is_presentable_but_the_real_one_is_not(monkeypatch):
    # the card was sealed 2026-12-15, so the pair of states is now: DRAFT (constant None) is not presentable; SEALED (real constant, or any sha) is
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", None)
    assert run()["presentable"] is False
    monkeypatch.undo()
    assert S3.CARD_SEALED_SHA256 is not None and run()["presentable"] is True              # the real, sealed constant
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", "f" * 64)
    assert run()["presentable"] is True


# ---------------------------------------------------------------------------------------------------------------------- OFF identity
def test_OFF_nothing_existing_imports_the_outcome_module_and_the_S3_surface_is_unchanged():
    for fn in ("r10_s3.py", "r10_read.py", "dry_run.py", "r10_reach.py", "r10_rules.py", "eq_a1xc.py", "build_r10_scripts.py"):
        src = open(os.path.join(KIT_CODE, fn), encoding="utf-8").read()
        assert "r10_s3_outcome" not in src, fn
    assert set(S3.ARMS) == {"r10s3h", "r10s3f"} and (S3.CARD_SEALED_SHA256 is None or len(S3.CARD_SEALED_SHA256) == 64) and S3.SCHEMA == "r10_s3-1" and S3.EQHF_TOL_M == 1e-4
    assert RR.MIN_N_SLICE == 50 and RR.GUARD_METRICS == ("NC", "DAC", "TTC", "EP") and RR.SEEDS == ("s0", "s1")
    try:
        import r10_read as R
    except Exception as e:     # noqa: BLE001  (the pinned A1 instruments need R10_EXPORT; the identity above stands without them)
        pytest.skip(f"r10_read needs R10_EXPORT: {e}")
    assert set(R.ARMS) == {"r10bev", "r10scr", "r10wps"} and not set(S3.ARMS) & set(R.ARMS) and R.FINAL_STEP == 24956


def test_OFF_computing_an_outcome_mutates_none_of_its_inputs_and_is_deterministic():
    inp = make_inputs()
    snap = json.dumps(inp, sort_keys=True)
    a = O.compute_outcome(inp)
    assert json.dumps(inp, sort_keys=True) == snap
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(O.compute_outcome(copy.deepcopy(inp)), sort_keys=True, default=str)


def test_card_constants_are_the_cards():
    assert O.DD_TARGET == 88.1 and O.H2_MULT == 2.0 and O.STOP_HEADROOM == 1.0 and O.READ_STEP == 21837 and (O.SNAP_A, O.SNAP_B) == ("18717", "21837")
    assert set(O.DECIDING) == {"TAC_traj_lat_correct", "TAC_traj_lon_correct", "tgp_err_m", "s_dec_adherent", "s_goal_endpoint_error_m", "s_goal_heading_err_rad"}
    assert set(O.NEXT) >= {"PASS", "PASS-OFF-UNCONVERGED", "NULL", "NULL (FAMILY-GUARD)", "ADVERSE", "FAIL-BUILD", "STOPPED-BY-RULE"}
