"""End-to-end tests of r10_read.read on STAND-IN data (synthetic tokens, logs, scores, labels, run folder). Not NAVSIM data, not a result.
Every sealed bar / outcome row has a RED arm: ONE input of the stand-in is mutated and the verdict must flip."""
import copy
import json
import os
import shutil

import pandas as pd
import pytest

import r10_read as R
import r10_rules as RR
import standin as S

SPEED = {"sub_scores": False}


@pytest.fixture(scope="module")
def mod_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("r10")


_n = [0]


def run(mod_tmp, *, arm_step=S.READ, ctrl_step=S.READ, f_inf_step=S.READ, sel_step=S.READ, sel_status="OK", spec_over=None, fix=None, **kw):
    """build stand-in -> F_inf record -> read. ``fix(paths)`` may mutate the built files before the read. The sealed selection file (stand-in) says chosen_step
    ``sel_step`` / status ``sel_status``; the F_inf record is built on the selection's step then stamped ``f_inf_step`` (a RED arm can make them differ)."""
    _n[0] += 1
    root = os.path.join(str(mod_tmp), f"c{_n[0]}")
    paths = S.build(root, **kw)
    S.make_f_inf(R, paths, step=f_inf_step)
    paths["selection"] = S.make_selection(root, sel_step, sel_status)
    if fix:
        fix(paths)
    spec = {"arm": kw.get("arm", "r10bev"), "a1xc_selection": paths["selection"], "inputs": paths["inputs"], "arm_csv": paths["arm"], "ctrl_csv": paths["ctrl"], "arm_step": arm_step, "ctrl_step": ctrl_step,
            "f_inf_file": paths["f_inf"], "run_dir": paths["run_dir"], "glive_json": paths["glive_json"], "glive_metrics": paths["glive_metrics"], "cap_labels_dir": paths["cap_dir"], "families_dir": paths["families_dir"],
            "k0pod_json": paths["k0pod"], "expect_n": S.N, **SPEED}
    spec.update(spec_over or {})
    return R.read(spec), paths


@pytest.fixture(scope="module")
def base(mod_tmp):
    return run(mod_tmp)


# ---- the green arm -----------------------------------------------------------------------------------------------------------------------
def test_green_stand_in_reads_PASS_with_every_control_passing(base):
    v, _ = base
    assert v["outcome"] == "PASS", json.dumps({k: v[k] for k in ("lever_pass", "metric_guard", "dose", "fail_build")}, default=str)[:900]
    assert v["status"] == "OK" and v["failed_controls"] == [] and v["presentable"] is True
    assert v["lever_pass"]["pass"] and v["metric_guard"]["holds"] and v["cap_guard"]["holds"]
    assert v["dose"]["status"] == "OK" and not v["dose"]["invalid_dose"] and not v["fail_build"]["fail_build"]
    assert v["pi_list_every_separated_worse_row"] == []
    assert "H-ESTIM-SEED-1" in v["claim_status"] and "another draw of LOGS" in v["estimator"] and "T1-family" in v["tier"]


def test_every_cap_slice_with_n_ge_50_is_read_and_underpowered_ones_are_named(base):
    v, _ = base
    cs = v["cap_slices"]
    assert cs["all_tokens"]["n"] == S.N and 50 <= cs["cap9"]["n"] <= 60 and cs["cap2_left"]["n"] == 40 and "cap2_left" in v["cap_guard"]["underpowered"]
    assert cs["cap9"]["pdms"]["s0"]["status"] == "OK" and "cap9" in v["cap_guard"]["ok"]
    assert "CAP-7" in v["cap_guard"]["capabilities_unavailable_on_navtest"]


def test_controls_known_values(base):
    c = base[0]["controls"]
    assert c["K6_self_pair_zero"]["pass"] and c["K6_shuffled_pairing_widens"]["pass"] and c["F_inf_record_matches_the_control_reads"]["pass"]
    assert c["F_inf_basis_is_A1XC_read_step"]["pass"] and c["F_inf_basis_step_equals_the_read_step"]["pass"] and c["read_step_is_A1XC_read_step"]["pass"]
    assert "F_inf_basis_is_the_final_checkpoint" not in c and c["K0_POD_identity_record"]["pass"] is True
    v = base[0]
    assert v["checkpoint"] == {"arm_step": 21837, "ctrl_step": 21837, "matched": True} and v["a1xc_selection"]["chosen_step"] == 21837
    assert len(v["a1xc_selection"]["sha256"]) == 64 and v["run_record"]["final_step"] == S.FINAL


def test_four_families_all_present_with_strategic_reason_and_n(base):
    f = base[0]["families"]
    assert f["complete"] and set(f["families"]) == {"LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"}
    assert f["families"]["STRATEGIC"]["status"] == "UNAVAILABLE" and f["families"]["STRATEGIC"]["n"] == S.N and f["families"]["STRATEGIC"]["reason"]
    assert f["families"]["LONGITUDINAL"]["distance_keeping"]["status"] == "UNAVAILABLE"


def test_join_is_by_token_not_by_position(mod_tmp, base):
    def rev(paths):
        for s in ("s0", "s1"):
            df = pd.read_csv(paths["arm"][s]).iloc[::-1]
            df.to_csv(paths["arm"][s], index=False)
    v, _ = run(mod_tmp, fix=rev)
    assert v["reads_x100"] == base[0]["reads_x100"] and v["outcome"] == base[0]["outcome"]


# ---- LEVER-PASS RED arms ---------------------------------------------------------------------------------------------------------------
def test_RED_seed_1_arm_equals_control_means_not_separated_at_both_seeds_NULL(mod_tmp):
    v, _ = run(mod_tmp, shift=(0.04, 0.0))
    assert v["outcome"] == "NULL" and not v["lever_pass"]["all_seeds_separated"] and v["metric_guard"]["holds"] and v["cap_guard"]["holds"]
    assert "WP-B" in v["named_next_arm"]


def test_RED_separated_but_mean_delta_below_1_0_is_NULL(mod_tmp):
    v, _ = run(mod_tmp, shift=(0.01, 0.01))
    lp = v["lever_pass"]
    assert lp["all_seeds_separated"] and lp["mean_delta_x100"] < 1.0 and not lp["mean_delta_ge_threshold"] and v["outcome"] == "NULL"


def test_RED_mean_delta_below_two_F_inf_with_a_large_floor_is_NULL(mod_tmp):
    def big_floor(paths):                        # an F_inf record whose floor is 1.0 (and a matching known value) -> 2F = 2.0 > the stand-in's ~1.8 delta
        rec = json.load(open(paths["f_inf"]))
        rec["F_inf"] = 1.0
        json.dump(rec, open(paths["f_inf"], "w"))
    v, _ = run(mod_tmp, shift=(0.045, 0.045), fix=big_floor)
    assert v["lever_pass"]["threshold_max_1_or_2F"] == 2.0 and v["lever_pass"]["mean_delta_x100"] < 2.0 and v["outcome"] == "NULL"
    assert "F_inf_record_matches_the_control_reads" in v["failed_controls"]       # and the record that disagrees with the control reads is itself a stop


# ---- guard RED arms ----------------------------------------------------------------------------------------------------------------------
def test_RED_DAC_separated_worse_is_ADVERSE_and_goes_to_the_PI_list(mod_tmp):
    v, _ = run(mod_tmp, dac_drop=(0.1, 0.1))
    assert v["outcome"] == "ADVERSE" and not v["metric_guard"]["holds"] and v["metric_guard"]["worse_at_seeds"]["DAC"]
    assert any(r["row"].startswith("all tokens DAC") and r["deciding"] for r in v["pi_list_every_separated_worse_row"])
    assert "lower BEV dose" in v["named_next_arm"]


def test_RED_DAC_worse_at_ONE_seed_only_still_fails_the_metric_guard(mod_tmp):
    v, _ = run(mod_tmp, dac_drop=(0.0, 0.1))
    assert v["outcome"] == "ADVERSE" and v["metric_guard"]["worse_at_seeds"]["DAC"] == ["s1"]


def test_RED_a_CAP_slice_with_n_ge_50_separated_worse_at_both_seeds_is_ADVERSE(mod_tmp):
    v, _ = run(mod_tmp, slice_hurt="cap9")
    assert v["metric_guard"]["holds"], v["metric_guard"]
    assert not v["cap_guard"]["holds"] and v["cap_guard"]["failing_slices"] == ["cap9"] and v["outcome"] == "ADVERSE"
    assert any(r["row"] == "cap9 PDMS s0" and r["deciding"] for r in v["pi_list_every_separated_worse_row"])


def test_one_seed_slice_regression_does_not_fail_the_CAP_guard_but_is_listed(mod_tmp):
    v, _ = run(mod_tmp, slice_hurt="cap9", hurt_seeds=("s1",))
    assert v["cap_guard"]["holds"] and v["outcome"] == "PASS"
    assert any(r["row"] == "cap9 PDMS s1" and not r["deciding"] for r in v["pi_list_every_separated_worse_row"])


def test_slice_with_n_40_is_UNDERPOWERED_decides_nothing_but_goes_to_the_PI(mod_tmp):
    v, _ = run(mod_tmp, slice_hurt="cap2_left")
    assert v["outcome"] == "PASS" and "cap2_left" in v["cap_guard"]["underpowered"]
    assert any(r["row"].startswith("cap2_left PDMS") and r["n"] == 40 for r in v["pi_list_every_separated_worse_row"])


# ---- FAIL-BUILD / INVALID-DOSE RED arms ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{"glive_short": True}, {"zero_head": True}, {"drop_term_at": 4}, {"nonfinite_term": True}])
def test_RED_each_fail_build_reason_gives_FAIL_BUILD_even_when_LEVER_PASS_holds(mod_tmp, kw):
    v, _ = run(mod_tmp, **kw)
    assert v["lever_pass"]["pass"] and v["outcome"] == "FAIL-BUILD" and v["fail_build"]["reasons"]
    assert "not a refutation" in v["named_next_arm"]


@pytest.mark.parametrize("sh", [0.03, 0.17])
def test_RED_dose_mean_outside_the_band_is_INVALID_DOSE(mod_tmp, sh):
    v, _ = run(mod_tmp, shares=[0.9, 0.9] + [sh] * 23)
    assert v["outcome"] == "INVALID-DOSE" and v["dose"]["invalid_dose"] and v["lever_pass"]["pass"]


def test_dose_at_the_band_edge_is_valid_and_the_first_two_firings_do_not_count(mod_tmp):
    v, _ = run(mod_tmp, shares=[0.9, 0.9] + [0.05] * 23)
    assert v["outcome"] == "PASS" and v["dose"]["mean_share"] == pytest.approx(0.05)


def test_precedence_FAIL_BUILD_over_INVALID_DOSE_over_ADVERSE(mod_tmp):
    v, _ = run(mod_tmp, dac_drop=(0.1, 0.1), shares=[0.5] * 25)
    assert v["outcome"] == "INVALID-DOSE" and v["outcome_inputs"]["guard_fails"]
    v, _ = run(mod_tmp, dac_drop=(0.1, 0.1), shares=[0.5] * 25, glive_short=True)
    assert v["outcome"] == "FAIL-BUILD"


# ---- registered predictions --------------------------------------------------------------------------------------------------------------
def test_prediction_1_DAC_rise_is_read_beside_and_flips_with_the_data(mod_tmp, base):
    assert base[0]["prediction_1_dac"]["holds"] is False
    v, _ = run(mod_tmp, dac_fix=(2, 2))
    assert v["prediction_1_dac"]["holds"] is True and v["outcome"] == "PASS"


def test_prediction_2_knockout_is_NOT_TESTED_without_a_go_file_and_flips_with_one(mod_tmp, base):
    assert base[0]["prediction_2_knockout"]["status"] == "NOT TESTED"
    root = os.path.join(str(mod_tmp), "ko")
    os.makedirs(root, exist_ok=True)
    go, kr = os.path.join(root, "KO_GO.txt"), os.path.join(root, "ko.json")
    open(go, "w").write("stand-in go text")
    v, _ = run(mod_tmp, spec_over={"ko_go_file": go})
    assert v["prediction_2_knockout"]["status"] == "GO FILE PRESENT, KNOCKOUT READ NOT SUPPLIED"
    json.dump({"s0": {"lo": 0.4}, "s1": {"lo": 0.2}}, open(kr, "w"))
    v, _ = run(mod_tmp, spec_over={"ko_go_file": go, "ko_result": kr})
    assert v["prediction_2_knockout"]["status"] == "READ" and v["prediction_2_knockout"]["holds"] is True
    json.dump({"s0": {"lo": 0.4}, "s1": {"lo": -0.2}}, open(kr, "w"))
    v, _ = run(mod_tmp, spec_over={"ko_go_file": go, "ko_result": kr})
    assert v["prediction_2_knockout"]["holds"] is False


# ---- controls and refusals ---------------------------------------------------------------------------------------------------------------
def test_RED_f_inf_record_disagreeing_with_the_control_reads_stops_the_verdict(mod_tmp):
    def bad(paths):
        rec = json.load(open(paths["f_inf"]))
        rec["p_s0"] += 1.0
        json.dump(rec, open(paths["f_inf"], "w"))
    v, _ = run(mod_tmp, fix=bad)
    assert v["status"] == "STOPPED_CONTROL_FAILED" and "F_inf_record_matches_the_control_reads" in v["failed_controls"] and v["presentable"] is False


def test_GREEN_read_at_the_A1XC_read_step_21837_with_F_inf_on_that_step(mod_tmp):
    v, p = run(mod_tmp)
    assert v["status"] == "OK" and v["failed_controls"] == [] and json.load(open(p["f_inf"]))["ctrl_step"] == 21837
    assert json.load(open(p["f_inf"]))["a1xc_selection"]["chosen_step"] == 21837


def test_RED_selection_chose_21837_but_the_read_and_F_inf_are_at_24956_fails_the_A1XC_step_control(mod_tmp):
    v, _ = run(mod_tmp, arm_step=24956, ctrl_step=24956, f_inf_step=24956)
    assert "F_inf_basis_is_A1XC_read_step" in v["failed_controls"] and "read_step_is_A1XC_read_step" in v["failed_controls"]
    assert "F_inf_basis_step_equals_the_read_step" not in v["failed_controls"]
    assert v["status"] == "STOPPED_CONTROL_FAILED" and v["presentable"] is False


def test_RED_F_inf_recorded_at_a_step_other_than_the_read_step_fails_the_equality_control(mod_tmp):
    v, _ = run(mod_tmp, f_inf_step=24956)
    assert "F_inf_basis_step_equals_the_read_step" in v["failed_controls"] and "F_inf_basis_is_A1XC_read_step" in v["failed_controls"]


def test_RED_selection_status_not_OK_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal, match="status"):
        run(mod_tmp, sel_status="TIED")


def test_RED_selection_without_an_int_chosen_step_is_refused(mod_tmp, tmp_path):
    for body in ({"status": "OK"}, {"status": "OK", "chosen_step": "21837"}, {"status": "OK", "chosen_step": True}):
        p = tmp_path / "bad.json"
        json.dump(body, open(p, "w"))
        with pytest.raises(R.R10Refusal, match="chosen_step"):
            R.load_selection(str(p))
    with pytest.raises(R.R10Refusal, match="required"):
        R.load_selection("")


def test_f_inf_refuses_a_ctrl_step_that_is_not_the_selections_chosen_step(mod_tmp):
    root = os.path.join(str(mod_tmp), "fi_bad")
    p = S.build(root)
    sel = S.make_selection(root)
    with pytest.raises(R.R10Refusal, match="chosen_step"):
        R.make_f_inf(p["inputs"], p["ctrl"]["s0"], p["ctrl"]["s1"], 24956, selection_path=sel)
    with pytest.raises(R.R10Refusal, match="status"):
        R.make_f_inf(p["inputs"], p["ctrl"]["s0"], p["ctrl"]["s1"], 21837, selection_path=S.make_selection(root, status="TIED"))


def test_RED_K0_POD_out_of_band_stops_the_verdict(mod_tmp):
    v, _ = run(mod_tmp, k0_in_band=False)
    assert "K0_POD_identity_record" in v["failed_controls"] and v["status"] == "STOPPED_CONTROL_FAILED"


def test_arm_and_control_steps_must_match(mod_tmp):
    with pytest.raises(R.R10Refusal, match="matched"):
        run(mod_tmp, arm_step=21837, ctrl_step=18717)


def test_run_not_finished_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal, match="not finished"):
        run(mod_tmp, final_step=20000)
    with pytest.raises(R.R10Refusal, match="not finished"):
        run(mod_tmp, done=False)


def test_arms_without_encoded_sealed_rules_refuse(mod_tmp):
    assert set(R.ARMS) == {"r10bev", "r10scr", "r10wps"} and all(R.ARMS.values())      # R10-WPS is encoded now: it no longer refuses; any other name still does
    with pytest.raises(R.R10Refusal, match="not encoded"):
        run(mod_tmp, spec_over={"arm": "r10xyz"})


def test_RED_a_different_estimator_than_A1s_is_refused(mod_tmp, tmp_path):
    src = os.environ["A1READ_CODE"]
    dst = tmp_path / "a1code"
    shutil.copytree(src, dst)
    p = dst / "x2_read.py"
    p.write_bytes(p.read_bytes() + b"\n# mutated\n")
    with pytest.raises(R.R10Refusal, match="md5"):
        run(mod_tmp, spec_over={"a1read_code": str(dst)})


def test_missing_cap_labels_refuse_rather_than_skip_the_guard(mod_tmp, tmp_path):
    with pytest.raises(R.R10Refusal, match="CAP GUARD"):
        run(mod_tmp, spec_over={"cap_labels_dir": str(tmp_path)})


def test_token_set_mismatch_is_refused(mod_tmp):
    def drop(paths):
        df = pd.read_csv(paths["arm"]["s0"]).iloc[:-1]
        df.to_csv(paths["arm"]["s0"], index=False)
    with pytest.raises(Exception, match="token set|missing"):
        run(mod_tmp, fix=drop)


def test_scorer_count_guard_not_PASS_is_refused(mod_tmp):
    def bad(paths):
        p = paths["arm"]["s1"][:-4] + ".counts.json"
        json.dump({"status": "FAIL", "log_failed": 3}, open(p, "w"))
    with pytest.raises(Exception, match="count guard"):
        run(mod_tmp, fix=bad)


# ---- four-family completeness ------------------------------------------------------------------------------------------------------------
def test_RED_missing_families_makes_the_read_INCOMPLETE_not_presentable_with_every_family_named(mod_tmp):
    v, _ = run(mod_tmp, families=False)
    f = v["families"]
    assert v["outcome"] == "PASS" and v["presentable"] is False and "INCOMPLETE" in v["incomplete_reason"] and not f["complete"]
    assert all(f["families"][k]["status"] == "NOT COMPUTED" or f["families"][k].get("status") for k in ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"))


def test_RED_a_families_file_whose_own_controls_failed_is_incomplete(mod_tmp):
    v, _ = run(mod_tmp, fam_status="INCOMPLETE (a control failed)")
    assert v["presentable"] is False and not v["families"]["complete"]


def test_dry_standin_flag_is_never_presentable(mod_tmp):
    v, _ = run(mod_tmp, spec_over={"dry_standin": True})
    assert v["presentable"] is False and "NOT A RESULT" in v["WARNING"]


# ---- the CLI ----------------------------------------------------------------------------------------------------------------------------
def _read_argv(p, fi, sel, out, step="21837", cstep="21837", extra=()):
    return ["read", "--arm", "r10bev", "--inputs", p["inputs"], "--arm-s0", p["arm"]["s0"], "--arm-s1", p["arm"]["s1"], "--ctrl-s0", p["ctrl"]["s0"],
            "--ctrl-s1", p["ctrl"]["s1"], "--arm-step", step, "--ctrl-step", cstep, "--f-inf-file", fi, "--run-dir", p["run_dir"], "--glive-json", p["glive_json"], "--glive-metrics", p["glive_metrics"],
            "--cap-labels-dir", p["cap_dir"], "--families-dir", p["families_dir"], "--k0pod-json", p["k0pod"], "--out-dir", out, "--expect-n", str(S.N),
            "--no-sub-scores", "--dry-standin", *(["--a1xc-selection", sel] if sel else []), *extra]


def test_cli_f_inf_and_read_write_the_files_and_the_verdict_carries_the_selection(mod_tmp):
    root = os.path.join(str(mod_tmp), "cli")
    p = S.build(root)
    sel = S.make_selection(root)
    fi = os.path.join(root, "FI.json")
    assert R.main(["f_inf", "--inputs", p["inputs"], "--ctrl-s0", p["ctrl"]["s0"], "--ctrl-s1", p["ctrl"]["s1"], "--ctrl-step", "21837", "--a1xc-selection", sel, "--out", fi]) == 0
    out = os.path.join(root, "OUT")
    assert R.main(_read_argv(p, fi, sel, out)) == 0
    v = json.load(open(os.path.join(out, "R10_R10BEV_VERDICT.json")))
    assert v["outcome"] == "PASS" and v["a1xc_selection"]["chosen_step"] == 21837 and v["a1xc_selection"]["sha256"] == R._sha256(sel)
    assert R.main(_read_argv(p, fi, sel, out, cstep="18717")) == 2


def test_RED_cli_selection_chose_21837_but_ctrl_step_24956_exits_3(mod_tmp):
    root = os.path.join(str(mod_tmp), "cli3")
    p = S.build(root)
    sel = S.make_selection(root)
    fi = os.path.join(root, "FI.json")
    S.make_f_inf(R, p, step=24956)           # record stamped 24956 although the selection chose 21837
    fi = p["f_inf"]
    out = os.path.join(root, "OUT")
    assert R.main(_read_argv(p, fi, sel, out, step="24956", cstep="24956")) == 3
    v = json.load(open(os.path.join(out, "R10_R10BEV_VERDICT.json")))
    assert "F_inf_basis_is_A1XC_read_step" in v["failed_controls"]


def test_RED_cli_selection_status_not_OK_exits_2(mod_tmp):
    root = os.path.join(str(mod_tmp), "cli2")
    p = S.build(root)
    S.make_f_inf(R, p)
    bad = S.make_selection(root, status="TIED", name="SEL_BAD.json")
    assert R.main(_read_argv(p, p["f_inf"], bad, os.path.join(root, "OUT"))) == 2
    assert R.main(["f_inf", "--inputs", p["inputs"], "--ctrl-s0", p["ctrl"]["s0"], "--ctrl-s1", p["ctrl"]["s1"], "--ctrl-step", "21837", "--a1xc-selection", bad,
                   "--out", os.path.join(root, "x.json")]) == 2


def test_RED_cli_missing_a1xc_selection_argument_is_an_argparse_error(mod_tmp):
    root = os.path.join(str(mod_tmp), "cli4")
    p = S.build(root)
    S.make_f_inf(R, p)
    with pytest.raises(SystemExit) as e:
        R.main(_read_argv(p, p["f_inf"], "", os.path.join(root, "OUT")))
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        R.main(["f_inf", "--inputs", p["inputs"], "--ctrl-s0", p["ctrl"]["s0"], "--ctrl-s1", p["ctrl"]["s1"], "--ctrl-step", "21837", "--out", os.path.join(root, "x.json")])
    assert e.value.code == 2


# ---- R10-SCR (sealed card PREREG_R10SCR.md sha256 feb3359a; NO dose controller) ----------------------------------------------------------
SCR = {"arm": "r10scr"}


def test_scr_green_stand_in_reads_PASS_and_carries_its_own_card_and_claim(mod_tmp):
    v, _ = run(mod_tmp, **SCR)
    assert v["outcome"] == "PASS" and v["status"] == "OK" and v["failed_controls"] == [] and v["run"] == "nt-r10scr-s0"
    assert v["sealed_sha256"] == "feb3359a304dad8414bbd92eb493afae25322efd411395b4a4b160c97d18d9be" and "H-R10-SCR-1" in v["claim_status"] and "R10-BEV" not in v["claim_status"]
    assert v["dose"]["status"] == "NOT APPLICABLE" and v["prediction_1_dac"]["status"] == "NONE REGISTERED" and v["prediction_2_knockout"]["status"] == "NONE REGISTERED"
    assert "H-R10-SCR-1" in v["named_next_arm"] and v["run_record"]["telemetry_beside_never_a_bar"]["r10_pick_pdms_last"] == 0.8


def test_scr_card_file_sha256_matches_when_the_export_has_it():
    card = os.path.join(os.environ.get("R10_EXPORT", ""), "FlyWheels", "TanitAD_EvalFlyWheel", "incoming", "2026-12-04-r10scr-build", "PREREG_R10SCR.md")
    if not os.path.exists(card):
        pytest.skip("sealed card not in the export")
    assert R._sha256(card) == R.ARMS["r10scr"]["sealed_sha256"]


def test_scr_never_emits_INVALID_DOSE_even_with_BEV_style_out_of_band_dose_rows(mod_tmp):
    for kw in ({"shares": [0.9] * 25}, {"shares": [0.9] * 25, "dac_drop": (0.1, 0.1)}, {"shares": [0.9] * 25, "glive_short": True}, {"shares": [0.9] * 25, "shift": (0.04, 0.0)}):
        v, _ = run(mod_tmp, **SCR, **kw)
        assert v["outcome"] != "INVALID-DOSE" and v["outcome_inputs"]["invalid_dose"] is False and v["dose"]["status"] == "NOT APPLICABLE"
    v, _ = run(mod_tmp, **SCR, dose_rows=False, shares=[])        # no dcb rows at all: still reads (BEV would refuse as undecidable)
    assert v["outcome"] == "PASS"


@pytest.mark.parametrize("kw,frag", [({"glive_short": True}, "r10_n_labelled < batch"), ({"glive_no_parts": True}, "r10_n_labelled < batch"),
                                     ({"zero_head": True}, "zero-gradient head")])
def test_RED_scr_each_fail_build_reason_gives_FAIL_BUILD_even_when_LEVER_PASS_holds(mod_tmp, kw, frag):
    v, _ = run(mod_tmp, **SCR, **kw)
    assert v["lever_pass"]["pass"] and v["outcome"] == "FAIL-BUILD" and any(frag in r for r in v["fail_build"]["reasons"]), v["fail_build"]
    assert "not a refutation" in v["named_next_arm"]


def test_scr_a_BEV_only_defect_is_not_an_scr_fail_build_reason(mod_tmp):
    v, _ = run(mod_tmp, **SCR, drop_term_at=None)
    assert not v["fail_build"]["fail_build"]


def test_RED_scr_NULL_when_not_separated_at_both_seeds_names_the_LoRA_scoring_trunk(mod_tmp):
    v, _ = run(mod_tmp, **SCR, shift=(0.04, 0.0))
    assert v["outcome"] == "NULL" and "LoRA scoring trunk" in v["named_next_arm"] and "WP-B" not in v["named_next_arm"]


def test_RED_scr_NULL_when_separated_but_mean_delta_below_1_0(mod_tmp):
    v, _ = run(mod_tmp, **SCR, shift=(0.01, 0.01))
    assert v["lever_pass"]["all_seeds_separated"] and not v["lever_pass"]["mean_delta_ge_threshold"] and v["outcome"] == "NULL"


def test_RED_scr_ADVERSE_on_a_guard_metric_names_hydra_w_and_goes_to_the_PI_list(mod_tmp):
    v, _ = run(mod_tmp, **SCR, dac_drop=(0.1, 0.1))
    assert v["outcome"] == "ADVERSE" and "Hydra-W" in v["named_next_arm"] and any(r["row"].startswith("all tokens DAC") for r in v["pi_list_every_separated_worse_row"])


def test_RED_scr_ADVERSE_on_a_CAP_slice_with_n_ge_50_at_both_seeds(mod_tmp):
    v, _ = run(mod_tmp, **SCR, slice_hurt="cap9")
    assert v["metric_guard"]["holds"] and v["cap_guard"]["failing_slices"] == ["cap9"] and v["outcome"] == "ADVERSE"
    assert "CAP-8" in " ".join(v["cap_guard"]["expected_to_move_named_in_advance"])


def test_scr_precedence_FAIL_BUILD_over_ADVERSE(mod_tmp):
    v, _ = run(mod_tmp, **SCR, dac_drop=(0.1, 0.1), glive_short=True)
    assert v["outcome"] == "FAIL-BUILD" and v["outcome_inputs"]["guard_fails"]


def test_scr_has_no_outcome_row_other_than_the_cards_four():
    import r10_rules as RR
    assert set(RR.NAMED_NEXT_ARM_R10SCR) == {"PASS", "NULL", "ADVERSE", "FAIL-BUILD"} and R.ARMS["r10scr"]["dose"] is None


# ---- MM ruling D6: FAIL-BUILD clause 1 is read on the run's OWN G-LIVE reading, not on every training row --------------------------------------
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "r10bev_gate")


def _real_fixture_fix(mod_tmp):
    """the REAL R10-BEV minting gate evidence (G-LIVE.json + its 3 smoke rows, labelled 16 == windows 16), copied under tmp, wired into the stand-in run."""
    def fix(paths):
        dst = os.path.join(str(mod_tmp), f"real{_n[0]}")
        shutil.copytree(FIX, dst)
        g = "gate_1eaeb36aa73c_nt-r10bev-s0"
        paths["glive_json"] = os.path.join(dst, g, "evidence", "G-LIVE.json")
        paths["glive_metrics"] = os.path.join(dst, g, "smoke", "20261207T010556", "metrics.jsonl")
    return fix


def _spec_glive(paths):
    return {"glive_json": paths["glive_json"], "glive_metrics": paths["glive_metrics"]}


def test_D6_GREEN_with_the_REAL_R10BEV_gate_evidence(mod_tmp):
    fixf = _real_fixture_fix(mod_tmp)
    holder = {}

    def fix(paths):
        fixf(paths)
        holder.update(paths)
    v, paths = run(mod_tmp, fix=fix)       # run() builds the spec from `paths` AFTER fix, so the REAL files were read
    assert os.sep + "real" in v["run_record"]["glive_files_sha256"]["glive_json"]["file"] or "/real" in v["run_record"]["glive_files_sha256"]["glive_json"]["file"]
    gl = v["run_record"]["glive_files_sha256"]
    assert v["outcome"] == "PASS" and not v["fail_build"]["fail_build"] and gl["n_smoke_rows_with_labelled_key"] == 3 and gl["gate_dir"] == "gate_1eaeb36aa73c_nt-r10bev-s0"
    assert gl["glive_json"]["sha256"] == R._sha256(holder["glive_json"]) and gl["glive_smoke_metrics"]["sha256"] == R._sha256(holder["glive_metrics"])
    assert len(gl["glive_json"]["sha256"]) == 64 and len(gl["glive_smoke_metrics"]["sha256"]) == 64


def test_D6_RED_a_short_G_LIVE_smoke_row_is_FAIL_BUILD(mod_tmp):
    v, _ = run(mod_tmp, glive_short=True)
    assert v["outcome"] == "FAIL-BUILD" and any("labelled < batch" in r for r in v["fail_build"]["reasons"]) and v["fail_build"]["clause1_source"].startswith("G-LIVE")


def test_D6_RED_the_real_smoke_with_one_row_cut_below_the_batch_is_FAIL_BUILD(mod_tmp):
    def fix(paths):
        _real_fixture_fix(mod_tmp)(paths)
        rows = [json.loads(ln) for ln in open(paths["glive_metrics"], encoding="utf-8") if ln.strip()]
        for r in rows:
            if "r10_bev_n_labelled" in r:
                r["r10_bev_n_labelled"] = 15.0
                break
        open(paths["glive_metrics"], "w", encoding="utf-8").write("\n".join(json.dumps(r) for r in rows) + "\n")
    v, _ = run(mod_tmp, fix=fix)
    assert v["outcome"] == "FAIL-BUILD"


@pytest.mark.parametrize("arm_kw", [{}, {"arm": "r10scr"}])
def test_D6_a_training_only_shortfall_with_a_clean_G_LIVE_is_NOT_FAIL_BUILD_but_is_reported(mod_tmp, arm_kw):
    v, _ = run(mod_tmp, n_lab_short=True, **arm_kw)
    assert not v["fail_build"]["fail_build"] and v["outcome"] == "PASS"
    rep = v["run_record"]["training_rows_labelled_reported_never_decides"]
    assert rep["rows_with_shortfall"] == 1 and rep["total_labelled"] < rep["total_batch"] and 0.9 < rep["labelled_fraction"] < 1.0 and rep["rows_used"] == 25
    if arm_kw:
        assert rep["totals_r10_n_failed"] == 1.0 and rep["totals_r10_n_no_parts"] == 0.0


def test_D6_the_clean_run_reports_a_labelled_fraction_of_exactly_one(mod_tmp):
    v, _ = run(mod_tmp)
    rep = v["run_record"]["training_rows_labelled_reported_never_decides"]
    assert rep["labelled_fraction"] == 1.0 and rep["rows_with_shortfall"] == 0 and rep["total_batch"] == 16.0 * 25


def test_D6_RED_scr_stand_in_G_LIVE_rows_with_no_parts_are_FAIL_BUILD(mod_tmp):
    v, _ = run(mod_tmp, arm="r10scr", glive_no_parts=True)
    assert v["outcome"] == "FAIL-BUILD" and any("r10_n_labelled < batch" in r for r in v["fail_build"]["reasons"])


def test_D6_RED_G_LIVE_not_PASS_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal, match="not a recorded G-LIVE PASS"):
        run(mod_tmp, glive_status="FAIL")


def test_D6_RED_a_G_LIVE_that_cites_another_smoke_dir_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal, match="not <"):
        run(mod_tmp, glive_cite_ts="20261201T000000")


def test_D6_RED_a_G_LIVE_of_another_arms_gate_is_refused(mod_tmp):
    def fix(paths):
        j = json.load(open(paths["glive_json"]))
        j["binding"]["commit"] = "ffffffffffff" + "0" * 28
        json.dump(j, open(paths["glive_json"], "w"))
    with pytest.raises(R.R10Refusal, match="not this arm's minting gate"):
        run(mod_tmp, fix=fix)


def test_D6_RED_a_smoke_file_with_no_labelled_row_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal, match="no smoke row carries"):
        run(mod_tmp, glive_drop_labelled=True)


def test_D6_RED_missing_glive_paths_are_refused_and_the_cli_requires_the_flags(mod_tmp):
    with pytest.raises(R.R10Refusal, match="required"):
        run(mod_tmp, spec_over={"glive_json": "", "glive_metrics": ""})
    with pytest.raises(SystemExit):
        R.main(["read", "--arm", "r10bev", "--inputs", "x"])


def test_D6_zerograd_clause_and_term_finiteness_still_decide_over_the_training_rows(mod_tmp):
    v, _ = run(mod_tmp, nonfinite_term=True)
    assert v["outcome"] == "FAIL-BUILD" and any("absent or non-finite" in r for r in v["fail_build"]["reasons"])


# ---- R10-WPS (sealed card PREREG_R10WPS.md sha256 e990feaf + AMENDMENT1 + AMENDMENT2 sha256 c303f9a9; P4 controller ON, `dose_r10_wps_*` rows) -----------------------------
WPS = {"arm": "r10wps"}
INC = os.path.join(os.environ.get("R10_EXPORT", ""), "FlyWheels", "TanitAD_EvalFlyWheel", "incoming", "2026-12-06-r10wps-prereg")


def test_wps_green_stand_in_reads_PASS_and_carries_its_own_card_claim_and_dose(mod_tmp):
    v, _ = run(mod_tmp, **WPS)
    assert v["outcome"] == "PASS" and v["status"] == "OK" and v["failed_controls"] == [] and v["run"] == "nt-r10wps-s0"
    assert v["sealed_sha256"] == "e990feaf557b13442d6bb64c5c102e3048dd48047fc0110e6baab43f2687821c" and "H-R10-WPS-1" in v["claim_status"]
    assert "R10-BEV" not in v["claim_status"] and "R10-SCR" not in v["claim_status"]
    assert v["sealed_amendments_sha256"]["PREREG_R10WPS_AMENDMENT2.md"].startswith("c303f9a9")
    assert v["dose"]["status"] == "OK" and not v["dose"]["invalid_dose"] and v["dose"]["n_after_first_2"] == 23 and v["dose"]["mean_share"] == pytest.approx(0.10)
    assert v["dose"]["clamp_edges"]["bounds"] == [0.01, 109.0] and v["dose"]["clamp_flag"]["key"] == "dose_r10_wps_clamped"
    assert v["prediction_1_dac"]["holds"] is False and v["prediction_1_dac"]["statement"].startswith("DAC rises: R10-WPS")
    assert v["prediction_2_knockout"]["status"] == "NOT APPLICABLE" and v["prediction_2_val_drv_auroc"]["status"] == "NOT TESTED" and v["mechanism_read_S4"]["status"] == "NOT TESTED"
    assert "H-R10-WPS-1" in v["named_next_arm"] and v["run_record"]["telemetry_beside_never_a_bar"]["r10_wps_drv_auroc_last"] == 0.8
    assert "CAP-4" in " ".join(v["cap_guard"]["expected_to_move_named_in_advance"])


def test_wps_card_and_amendment_files_match_their_sealed_hashes_when_the_export_has_them():
    import hashlib
    card = os.path.join(INC, "PREREG_R10WPS.md")
    if not os.path.exists(card):
        pytest.skip("sealed card not in the export")
    a = R.ARMS["r10wps"]
    assert R._sha256(card) == a["sealed_sha256"]
    b = open(card, "rb").read()
    assert hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == a["sealed_git_blob"]            # the git blob launch_gate._R10W_PREREG_BLOB pins
    for name, want in a["sealed_amendments_sha256"].items():
        p = os.path.join(INC, name)
        assert R._sha256(p) == want
        assert open(p[:-3] + ".sha256", encoding="utf-8").read().split()[0] == want                # the amendment's own seal file names the same hash


def test_wps_encoded_fields_are_the_cards_and_r10bev_is_unchanged():
    a, bev = R.ARMS["r10wps"], R.ARMS["r10bev"]
    d = a["dose"]
    assert (d["target"], d["band"], d["every"], d["bounds"]) == (0.10, [0.05, 0.15], 500, [0.01, 109.0]) and tuple(d["band"]) == RR.DOSE_BAND
    assert (d["row_key"], d["w_key"], d["clamp_key"]) == ("dose_r10_wps_share", "dose_r10_wps_w", "dose_r10_wps_clamped") and RR.DOSE_SKIP_FIRINGS == 2
    assert (a["labelled_key"], a["batch_key"], a["nonzero_key"], a["term_key"], a["labelled_ne"]) == ("r10_wps_n_labelled", "r10_wps_n_windows", "r10_wps_n_wp", "r10_wps", True)
    assert a["claim"] == "H-R10-WPS-1" and a["named_next"] == "R10WPS" and a["prediction_2"] is None and a["run"] == "nt-r10wps-s0"
    assert bev["dose"] == {"target": 0.10, "band": [0.05, 0.15], "bounds": [16.5, 23.1], "every": 500, "row_key": "dcb_share_read", "w_key": "dcb_w_eff"}   # Amendment 2; no clamp_key: the old default
    assert "labelled_ne" not in bev and "nonzero_key" not in bev and "term_on_glive" not in bev


def test_r10bev_clamp_is_the_launched_one():
    """The reader's clamp must equal the launch gate's pin AND the launched argv. Until 2026-12-14 it held Amendment 1's [49.4, 69.2], so every firing of the Amendment 2 run read as outside the clamp."""
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5))
    lg, av = os.path.join(root, "stack", "scripts", "launch_gate.py"), os.path.join(root, "stack", "ops", "runs.d", "nt-r10bev-s0.argv.json")
    if not (os.path.isfile(lg) and os.path.isfile(av)):
        pytest.skip("needs the repo tree (stack/scripts/launch_gate.py, stack/ops/runs.d)")
    import re
    pin = re.findall(r'^_R10B_DOSE_CAL(?:: [^=\n]+)? = \{[^}\n]*"bounds": "([0-9.]+),([0-9.]+)"', open(lg, encoding="utf-8").read(), re.M)
    a = json.load(open(av, encoding="utf-8"))
    a = a["argv"] if isinstance(a, dict) else a
    want = [float(x) for x in a[a.index("--r10-bev-w-bounds") + 1].split(",")]
    assert len(pin) == 1 and [float(x) for x in pin[0]] == want == R.ARMS["r10bev"]["dose"]["bounds"]


def test_the_real_amendment2_firings_are_inside_the_clamp_and_the_clamp_set_the_dose():
    """The running R10-BEV's first 13 firings (MEASURED 2026-12-14, Thor metrics.jsonl, steps 12,500-18,500; PARTIAL, no outcome is read here)."""
    w = [16.5, 16.653961684771247, 16.5, 16.5, 16.5, 23.1, 23.1, 23.1, 23.1, 16.5, 16.5, 23.1, 16.5]
    rows = [{"step": 12500 + 500 * i, "dcb_share_read": 0.1, "dcb_w_eff": x} for i, x in enumerate(w)]
    e = RR.dose_check(rows, bounds=tuple(R.ARMS["r10bev"]["dose"]["bounds"]))["clamp_edges"]
    assert e["outside_bounds"] == [] and (e["n_at_lo"], e["n_at_hi"]) == (7, 5) and e["clamp_not_controller_set_the_dose"] is True
    old = RR.dose_check(rows, bounds=(49.4, 69.2))["clamp_edges"]                       # RED: the stale clamp
    assert len(old["outside_bounds"]) == 13 and old["clamp_not_controller_set_the_dose"] is False


@pytest.mark.parametrize("sh", [0.03, 0.17])
def test_RED_wps_dose_mean_outside_the_band_is_INVALID_DOSE_and_names_no_invented_next_arm(mod_tmp, sh):
    v, _ = run(mod_tmp, **WPS, shares=[0.9, 0.9] + [sh] * 23)
    assert v["outcome"] == "INVALID-DOSE" and v["dose"]["invalid_dose"] and v["lever_pass"]["pass"]
    assert "MM ruling D7" in v["named_next_arm"] and "re-calibrate" in v["named_next_arm"]
    nx = v["invalid_dose_next_arm"]           # default stand-in weights sit inside the bounds and the shares stay on one side: D7 LAG
    assert nx["branch"] == "CONTROLLER-SET/LAG" and nx["argv_change"] == {"--r10-dose-every": "250"} and nx["crossings"] == 0


@pytest.mark.parametrize("sh,branch", [(0.03, "CEILING-BOUND"), (0.17, "UNDETERMINED")])
def test_D7_wps_pinned_at_the_ceiling_names_w_hi_280_when_low_and_UNDETERMINED_when_high(mod_tmp, sh, branch):
    v, _ = run(mod_tmp, **WPS, shares=[0.9, 0.9] + [sh] * 23, w_hi_edge=True)
    assert v["outcome"] == "INVALID-DOSE" and v["dose"]["clamp_edges"]["n_at_hi"] == 23
    assert v["invalid_dose_next_arm"]["branch"] == branch
    if branch == "CEILING-BOUND":
        assert v["invalid_dose_next_arm"]["argv_change"] == {"--r10-dose-w-hi": "280.2"}


def test_D7_wps_in_band_carries_no_invalid_dose_next_arm_and_other_arms_carry_no_field(mod_tmp):
    v, _ = run(mod_tmp, **WPS)
    assert v["outcome"] == "PASS" and v["invalid_dose_next_arm"] is None
    v2, _ = run(mod_tmp, shares=[0.9, 0.9] + [0.03] * 23)
    assert v2["outcome"] == "INVALID-DOSE" and "invalid_dose_next_arm" not in v2       # R10-BEV keeps its own sealed next arm, no D7 field


def test_wps_dose_at_the_band_edge_is_valid_and_the_first_two_firings_do_not_count(mod_tmp):
    v, _ = run(mod_tmp, **WPS, shares=[0.9, 0.9] + [0.05] * 23)
    assert v["outcome"] == "PASS" and v["dose"]["mean_share"] == pytest.approx(0.05) and v["dose"]["n_after_first_2"] == 23


def test_wps_clamp_at_the_ceiling_is_counted_with_the_wps_bounds(mod_tmp):
    v, _ = run(mod_tmp, **WPS, w_hi_edge=True)
    ce = v["dose"]["clamp_edges"]
    assert ce["bounds"] == [0.01, 109.0] and ce["n_at_hi"] == 23 and ce["clamp_not_controller_set_the_dose"] is True and ce["outside_bounds"] == []


def test_RED_wps_arm_with_only_the_BEV_dcb_dose_rows_refuses_and_so_does_bev_with_only_the_wps_rows(mod_tmp):
    with pytest.raises(R.R10Refusal, match="dose check undecidable"):
        run(mod_tmp, **WPS, dose_style="bev")
    with pytest.raises(R.R10Refusal, match="dose check undecidable"):
        run(mod_tmp, dose_style="wps")


def test_wps_clamp_flag_is_read_from_the_arms_own_key(mod_tmp):
    def fix(paths):
        rows = [json.loads(ln) for ln in open(os.path.join(paths["run_dir"], "metrics.jsonl"), encoding="utf-8") if ln.strip()]
        n = 0
        for r in rows:
            if "dose_r10_wps_share" in r and n < 3:
                r["dose_r10_wps_clamped"], n = 1.0, n + 1
        open(os.path.join(paths["run_dir"], "metrics.jsonl"), "w", encoding="utf-8").write("\n".join(json.dumps(r) for r in rows) + "\n")
    v, _ = run(mod_tmp, **WPS, fix=fix)
    cf = v["dose"]["clamp_flag"]
    assert cf == {**cf, "key": "dose_r10_wps_clamped", "n_firings_with_key": 25, "n_firings_flagged_clamped": 3}
    vb, _ = run(mod_tmp)
    assert "clamp_flag" not in vb["dose"]      # R10-BEV: reads its old `dcb_clamped` key and reports nothing new


@pytest.mark.parametrize("kw,frag", [({"glive_short": True}, "r10_wps_n_labelled != batch"), ({"glive_over": True}, "r10_wps_n_labelled != batch"),
                                     ({"glive_zero_wp": True}, "r10_wps_n_wp == 0 over the G-LIVE smoke"), ({"glive_drop_term": True}, "r10_wps absent or non-finite on 1 G-LIVE rows"),
                                     ({"zero_head": True}, "zero-gradient head"), ({"drop_term_at": 4}, "r10_wps absent or non-finite on 1 training rows"),
                                     ({"nonfinite_term": True}, "r10_wps absent or non-finite on 1 training rows")])
def test_RED_wps_each_fail_build_reason_gives_FAIL_BUILD_even_when_LEVER_PASS_holds(mod_tmp, kw, frag):
    v, _ = run(mod_tmp, **WPS, **kw)
    assert v["lever_pass"]["pass"] and v["outcome"] == "FAIL-BUILD" and any(frag in r for r in v["fail_build"]["reasons"]), v["fail_build"]
    assert "not a refutation" in v["named_next_arm"]


@pytest.mark.parametrize("name,want", [("_perception.r10_wps.0.inp.weight", True), ("core.decoder.layers.1.bev_wp.value_proj.weight", True), ("_perception.bev_pool.proj.0.weight", True),
                                       ("_perception.r10_bev_sem.0.weight", False), ("core.decoder.r10_scr.mlp.0.weight", False), ("core.strategic.gru.weight_ih", False)])
def test_wps_zero_gradient_names_are_the_heads_the_value_proj_and_the_bev_branch(name, want):
    import re
    assert bool(re.search(R.ARMS["r10wps"]["head_re"], name)) is want


def test_wps_a_training_only_shortfall_with_a_clean_G_LIVE_is_NOT_FAIL_BUILD_but_is_reported(mod_tmp):
    v, _ = run(mod_tmp, **WPS, n_lab_short=True)
    assert not v["fail_build"]["fail_build"] and v["outcome"] == "PASS"
    rep = v["run_record"]["training_rows_labelled_reported_never_decides"]
    assert rep["rows_with_shortfall"] == 1 and rep["total_labelled"] < rep["total_batch"] and rep["rows_used"] == 25


def test_wps_a_BEV_or_SCR_only_defect_is_not_a_wps_fail_build_reason(mod_tmp):
    v, _ = run(mod_tmp, **WPS)
    assert not v["fail_build"]["fail_build"] and v["fail_build"]["n_clause1_rows"] == 2


def test_RED_wps_NULL_names_the_four_corner_ego_box_label_not_the_other_arms_next_arms(mod_tmp):
    v, _ = run(mod_tmp, **WPS, shift=(0.04, 0.0))
    assert v["outcome"] == "NULL" and "four-corner ego-box" in v["named_next_arm"] and "LoRA" not in v["named_next_arm"] and "WP-B" not in v["named_next_arm"]


def test_RED_wps_ADVERSE_names_w_cal_over_3_on_a_guard_metric_and_on_a_CAP_slice(mod_tmp):
    v, _ = run(mod_tmp, **WPS, dac_drop=(0.1, 0.1))
    assert v["outcome"] == "ADVERSE" and "w_cal / 3" in v["named_next_arm"] and any(r["row"].startswith("all tokens DAC") for r in v["pi_list_every_separated_worse_row"])
    v, _ = run(mod_tmp, **WPS, slice_hurt="cap9")
    assert v["metric_guard"]["holds"] and v["cap_guard"]["failing_slices"] == ["cap9"] and v["outcome"] == "ADVERSE"


def test_wps_precedence_FAIL_BUILD_over_INVALID_DOSE_over_ADVERSE(mod_tmp):
    v, _ = run(mod_tmp, **WPS, dac_drop=(0.1, 0.1), shares=[0.5] * 25)
    assert v["outcome"] == "INVALID-DOSE" and v["outcome_inputs"]["guard_fails"]
    v, _ = run(mod_tmp, **WPS, dac_drop=(0.1, 0.1), shares=[0.5] * 25, glive_short=True)
    assert v["outcome"] == "FAIL-BUILD"


def test_wps_prediction_1_DAC_rise_flips_with_the_data_and_prediction_2_stays_NOT_TESTED(mod_tmp):
    v, _ = run(mod_tmp, **WPS, dac_fix=(2, 2))
    assert v["prediction_1_dac"]["holds"] is True and v["outcome"] == "PASS" and v["prediction_2_val_drv_auroc"]["status"] == "NOT TESTED"


def test_wps_has_the_cards_five_outcome_rows():
    assert set(RR.NAMED_NEXT_ARM_R10WPS) == set(RR.OUTCOMES) and R.ARMS["r10wps"]["dose"] is not None
