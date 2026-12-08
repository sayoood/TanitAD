"""Pure-function tests of the sealed bars and the outcome table. Each test names the sealed line it pins and has a RED arm (one input mutated, the answer flips)."""
import pytest

import r10_rules as RR


def rec(lo, hi, dlo=None, dhi=None, drive="OK", delta=0.0):
    d = {"status": drive} if drive != "OK" else {"status": "OK", "lo": lo if dlo is None else dlo, "hi": hi if dhi is None else dhi}
    return {"status": "OK", "delta_x100": delta, "log": {"lo": lo, "hi": hi}, "drive": d}


# ---- LEVER-PASS (sec. 2) ---------------------------------------------------------------------------------------------------------------
def test_lever_pass_all_clauses_green():
    pairs = {"s0": rec(0.5, 2.0, delta=1.2), "s1": rec(0.4, 2.1, delta=1.3)}
    r = RR.lever_pass({"s0": 1.2, "s1": 1.3}, pairs, f_inf_value=0.2)
    assert r["pass"] and r["mean_delta_x100"] == pytest.approx(1.25) and r["threshold_max_1_or_2F"] == 1.0


def test_RED_one_seed_not_separated_at_log_level():
    pairs = {"s0": rec(0.5, 2.0), "s1": rec(-0.1, 2.1)}
    assert not RR.lever_pass({"s0": 1.2, "s1": 1.3}, pairs, 0.2)["pass"]


def test_RED_drive_level_not_separated_breaks_the_conjunction():
    pairs = {"s0": rec(0.5, 2.0, dlo=-0.2, dhi=2.2), "s1": rec(0.4, 2.1)}
    assert not RR.lever_pass({"s0": 1.2, "s1": 1.3}, pairs, 0.2)["pass"]


def test_RED_drive_level_that_cannot_rule_counts_as_not_separated():
    pairs = {"s0": rec(0.5, 2.0, drive="CANNOT-RULE"), "s1": rec(0.4, 2.1)}
    assert not RR.lever_pass({"s0": 1.2, "s1": 1.3}, pairs, 0.2)["pass"]


def test_RED_mean_delta_below_the_absolute_floor_1_0():
    pairs = {"s0": rec(0.1, 1.0), "s1": rec(0.1, 1.0)}
    r = RR.lever_pass({"s0": 0.9, "s1": 0.95}, pairs, f_inf_value=0.1)
    assert not r["pass"] and r["all_seeds_separated"] and not r["mean_delta_ge_threshold"]


def test_RED_mean_delta_below_two_F_inf():
    pairs = {"s0": rec(0.5, 2.5), "s1": rec(0.5, 2.5)}
    assert RR.lever_pass({"s0": 1.5, "s1": 1.5}, pairs, f_inf_value=0.5)["pass"]          # 2F = 1.0 -> threshold 1.0
    r = RR.lever_pass({"s0": 1.5, "s1": 1.5}, pairs, f_inf_value=0.8)                      # 2F = 1.6 > 1.5
    assert not r["pass"] and r["threshold_max_1_or_2F"] == pytest.approx(1.6)


def test_the_mean_not_the_better_seed_enters_the_floor():                                   # PREREG_R10SCR sec. 8 S1: "does not use the better seed"
    pairs = {"s0": rec(0.5, 2.5), "s1": rec(0.5, 2.5)}
    assert not RR.lever_pass({"s0": 1.9, "s1": 0.0}, pairs, 0.1)["pass"]                    # better seed 1.9 >= 1.0 but the MEAN 0.95 < 1.0
    assert RR.lever_pass({"s0": 1.9, "s1": 0.1}, pairs, 0.1)["pass"]                        # mean exactly 1.0 >= 1.0 (inclusive)


def test_F_inf_is_abs_difference_of_the_two_seed_means():                                   # sec. 8 S1
    assert RR.f_inf(83.3449, 83.2153) == pytest.approx(0.1296)
    assert RR.f_inf(83.2153, 83.3449) == pytest.approx(0.1296)


# ---- metric guard (sec. 2 clause 3) ------------------------------------------------------------------------------------------------------
def _by(worse=None, log_only=None):
    ok = rec(-0.5, 0.5)
    d = {m: {"s0": ok, "s1": ok} for m in RR.GUARD_METRICS}
    for m, s in (worse or []):
        d[m][s] = rec(-2.0, -0.5)
    for m, s in (log_only or []):
        d[m][s] = rec(-2.0, -0.5, dlo=-1.0, dhi=0.3)
    return d


def test_metric_guard_holds_when_nothing_is_worse():
    assert RR.metric_guard(_by())["holds"]


@pytest.mark.parametrize("m", RR.GUARD_METRICS)
def test_RED_each_of_NC_DAC_TTC_EP_separated_worse_at_one_seed_breaks_the_guard(m):
    r = RR.metric_guard(_by(worse=[(m, "s1")]))
    assert not r["holds"] and r["worse_at_seeds"][m] == ["s1"]


def test_log_level_only_worse_is_reported_beside_not_deciding():
    r = RR.metric_guard(_by(log_only=[("DAC", "s0")]))
    assert r["holds"] and r["worse_at_log_level_only_beside"]["DAC"] == ["s0"]


# ---- CAP GUARD (sec. 2) -------------------------------------------------------------------------------------------------------------------
def _slices(n=60, worse_seeds=()):
    ok, bad = rec(-0.5, 0.5), rec(-3.0, -1.0)
    return {"capX": {"n": n, "n_logs": 20, "pdms": {s: (bad if s in worse_seeds else ok) for s in RR.SEEDS}}}


def test_cap_guard_holds_when_not_worse():
    assert RR.cap_guard(_slices())["holds"]


def test_RED_slice_separated_worse_at_both_seeds_fails():
    r = RR.cap_guard(_slices(worse_seeds=("s0", "s1")))
    assert not r["holds"] and r["failing_slices"] == ["capX"]


def test_one_seed_worse_is_not_enough_for_the_CAP_guard():                                  # "CI-hi < 0 at both inference seeds"
    assert RR.cap_guard(_slices(worse_seeds=("s1",)))["holds"]


def test_RED_n_49_is_underpowered_and_decides_nothing_n_50_decides():                       # "n >= 50"
    assert RR.cap_guard(_slices(n=49, worse_seeds=("s0", "s1")))["holds"]
    assert RR.cap_guard(_slices(n=49, worse_seeds=("s0", "s1")))["underpowered"] == ["capX"]
    assert not RR.cap_guard(_slices(n=50, worse_seeds=("s0", "s1")))["holds"]


def test_a_cannot_rule_slice_is_listed_not_silently_passed():
    s = _slices()
    s["capX"]["pdms"]["s0"] = {"status": "CANNOT-RULE", "reason": "5 logs"}
    r = RR.cap_guard(s)
    assert r["cannot_rule"] == ["capX"] and r["holds"]


# ---- DOSE-MEAN (sec. 8 S2.4) -------------------------------------------------------------------------------------------------------------
def firing(shares, w=59.3):
    return [{"step": 12500 + 500 * k, "dcb_share_read": s, "dcb_w_eff": w} for k, s in enumerate(shares)]


def test_dose_in_band_is_valid():
    r = RR.dose_check(firing([0.10] * 25), bounds=(49.4, 69.2))
    assert r["status"] == "OK" and not r["invalid_dose"] and r["fraction_in_band"] == 1.0 and r["n_after_first_2"] == 23


@pytest.mark.parametrize("sh,inv", [(0.0499, True), (0.05, False), (0.15, False), (0.1501, True), (0.0, True), (0.6, True)])
def test_RED_band_edges_are_inclusive_and_outside_is_INVALID_DOSE(sh, inv):
    assert RR.dose_check(firing([0.9, 0.9] + [sh] * 10))["invalid_dose"] is inv


def test_RED_the_first_two_firings_are_excluded_not_the_first_one_or_three():
    assert not RR.dose_check(firing([0.9, 0.9] + [0.1] * 10))["invalid_dose"]               # skip 1 would count a 0.9 -> mean 0.17 -> invalid
    assert RR.dose_check(firing([0.9, 0.9, 0.5, 0.1, 0.1]))["invalid_dose"] is True         # the THIRD firing counts (skip 3 would hide the 0.5)


def test_dose_is_the_MEAN_not_the_median():
    r = RR.dose_check(firing([0.1, 0.1] + [0.10] * 6 + [0.9] * 2))                           # median 0.10 is in band, mean 0.30 is not
    assert r["invalid_dose"] is True and r["mean_share"] == pytest.approx(0.30)


def test_nonfinite_share_rows_are_skipped_from_the_mean_not_read_as_zero():
    r = RR.dose_check(firing([0.9, 0.9, float("nan"), 0.1, 0.1]))
    assert r["n_after_first_2"] == 3 and r["n_finite_after_first_2"] == 2 and r["mean_share"] == pytest.approx(0.1) and not r["invalid_dose"]


def test_dose_undecidable_without_rows():
    assert RR.dose_check(firing([0.1, 0.1]))["status"] == "UNDECIDABLE"


def test_clamp_edge_majority_is_reported_as_the_clamp_not_the_controller():
    rows = firing([0.1] * 8, w=69.2)
    r = RR.dose_check(rows, bounds=(49.4, 69.2))
    assert r["clamp_edges"]["clamp_not_controller_set_the_dose"] and r["clamp_edges"]["n_at_hi"] == 8
    rows = firing([0.1] * 8, w=59.3)
    assert not RR.dose_check(rows, bounds=(49.4, 69.2))["clamp_edges"]["clamp_not_controller_set_the_dose"]


# ---- FAIL-BUILD (sec. 3) -----------------------------------------------------------------------------------------------------------------
def trows(n=5, **over):
    rows = [{"step": 12500 + 500 * k, "r10_bev_sem": 1.0, "r10_bev_n_windows": 16.0, "r10_bev_n_labelled": 16.0} for k in range(n)]
    rows[2].update(over)
    return rows


def test_fail_build_clean():
    assert not RR.fail_build(trows(), [])["fail_build"]


def test_RED_labelled_below_batch_on_one_row():
    assert RR.fail_build(trows(r10_bev_n_labelled=15.0), [])["fail_build"]


def test_RED_term_absent_and_nonfinite():
    r = trows()
    del r[2]["r10_bev_sem"]
    assert RR.fail_build(r, [])["fail_build"]
    assert RR.fail_build(trows(r10_bev_sem=float("nan")), [])["fail_build"]
    assert RR.fail_build(trows(r10_bev_sem=float("inf")), [])["fail_build"]


@pytest.mark.parametrize("name", ["_perception.r10_bev_sem.0.weight", "core.encoder.bev_pool.proj.0.weight"])
def test_RED_a_head_or_BEV_branch_tensor_at_zero_gradient(name):
    assert RR.fail_build(trows(), [name])["fail_build"]


def test_an_unrelated_zerograd_name_is_not_a_FAIL_BUILD_reason():
    assert not RR.fail_build(trows(), ["core.strategic.gru.weight_ih"])["fail_build"]


# ---- the outcome table (sec. 3 + S2.4) --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fb,inv,gf,lp,want", [
    (False, False, False, True, "PASS"), (False, False, False, False, "NULL"), (False, False, True, True, "ADVERSE"), (False, False, True, False, "ADVERSE"),
    (False, True, False, True, "INVALID-DOSE"), (True, False, False, True, "FAIL-BUILD"), (True, True, True, False, "FAIL-BUILD")])
def test_outcome_table_every_row(fb, inv, gf, lp, want):
    assert RR.outcome(fail_build_=fb, invalid_dose_=inv, guard_fails=gf, lever_pass_=lp) == want


def test_every_outcome_names_its_next_arm():
    assert set(RR.NAMED_NEXT_ARM) == set(RR.OUTCOMES)
    assert "WP-B" in RR.NAMED_NEXT_ARM["NULL"] and "lower BEV dose" in RR.NAMED_NEXT_ARM["ADVERSE"]


# ---- the in-progress R10-BEV run's own firing rows (MEASURED 2026-12-07, read-only probe of Thor nt-r10bev-s0/metrics.jsonl, steps 12,500-17,000; PARTIAL) ----
REAL_PARTIAL = [(12500, 69.2, 0.034980554158067396), (13000, 49.4, 0.6441984317753272), (13500, 49.4, 0.27655086189293), (14000, 49.4, 0.18087192507351602),
                (14500, 49.4, 0.4809480720469153), (15000, 49.4, 0.4034591896425048), (15500, 49.4, 0.2154966118435763), (16000, 49.4, 0.2878763689325879),
                (16500, 49.4, 0.10977998664566235), (17000, 49.4, 0.6826059224793221)]


def test_real_partial_rows_run_through_the_rule_and_name_the_clamp():
    rows = [{"step": s, "dcb_w_eff": w, "dcb_share_read": sh} for s, w, sh in REAL_PARTIAL]
    r = RR.dose_check(rows, bounds=(49.4, 69.2))
    assert r["status"] == "OK" and r["n_after_first_2"] == 8 and r["mean_share"] == pytest.approx(0.3297, abs=5e-4)
    assert r["invalid_dose"] is True                                   # on the rows so far the mean is outside [0.05, 0.15]: NOT a verdict (the run is unfinished)
    assert r["clamp_edges"]["n_at_lo"] == 9 and r["clamp_edges"]["clamp_not_controller_set_the_dose"] is True
    assert r["fraction_in_band"] == pytest.approx(1 / 8)


# ---- R10-SCR FAIL-BUILD (PREREG_R10SCR.md:35): no batch key is logged, the batch is labelled + failed + no_parts --------------------------
SCR_KW = dict(labelled_key="r10_n_labelled", term_key=None, head_re=__import__("re").compile("r10_scr"), batch_parts=("r10_n_failed", "r10_n_no_parts"))


def scr_rows(n=5, **over):
    rows = [{"step": 12500 + 500 * k, "r10_n_labelled": 16.0, "r10_n_failed": 0.0, "r10_n_no_parts": 0.0} for k in range(n)]
    rows[2].update(over)
    return rows


def test_scr_fail_build_clean_and_term_key_not_required():
    assert not RR.fail_build(scr_rows(), [], **SCR_KW)["fail_build"]


@pytest.mark.parametrize("over", [{"r10_n_labelled": 15.0, "r10_n_failed": 1.0}, {"r10_n_labelled": 14.0, "r10_n_no_parts": 2.0}])
def test_RED_scr_labelled_below_batch(over):
    assert RR.fail_build(scr_rows(**over), [], **SCR_KW)["fail_build"]


def test_RED_scr_missing_or_nonfinite_counter_is_a_reason():
    r = scr_rows()
    del r[2]["r10_n_labelled"]
    assert RR.fail_build(r, [], **SCR_KW)["fail_build"]
    assert RR.fail_build(scr_rows(r10_n_failed=float("nan")), [], **SCR_KW)["fail_build"]


@pytest.mark.parametrize("name,want", [("core.decoder.r10_scr.mlp.0.weight", True), ("_perception.r10_bev_sem.0.weight", False), ("core.strategic.gru.weight_ih", False)])
def test_scr_zero_gradient_head_group(name, want):
    assert RR.fail_build(scr_rows(), [name], **SCR_KW)["fail_build"] is want


# ---- R10-WPS FAIL-BUILD (PREREG_R10WPS.md sec. 3): labelled != batch, n_wp = 0 over the smoke, term absent / non-finite, heads / value_proj / BEV branch at 0.0 gradient ----
WPS_KW = dict(batch_key="r10_wps_n_windows", labelled_key="r10_wps_n_labelled", term_key="r10_wps", head_re=__import__("re").compile(r"(_perception\.r10_wps\.|bev_wp\.value_proj|_perception\.bev_pool\.)"),
              labelled_ne=True, nonzero_key="r10_wps_n_wp", term_on_rows=True)


def wps_rows(n=3, **over):
    rows = [{"step": 50 * k, "r10_wps": 0.7, "r10_wps_n_windows": 16.0, "r10_wps_n_labelled": 16.0, "r10_wps_n_wp": 96.0} for k in range(n)]
    rows[1].update(over)
    return rows


def test_wps_fail_build_clean():
    assert not RR.fail_build(wps_rows(), [], train_rows=wps_rows(), **WPS_KW)["fail_build"]


@pytest.mark.parametrize("over,frag", [({"r10_wps_n_labelled": 15.0}, "!="), ({"r10_wps_n_labelled": 17.0}, "!="), ({"r10_wps_n_wp": float("nan")}, "absent or non-finite"),
                                       ({"r10_wps": float("nan")}, "absent or non-finite")])
def test_RED_wps_each_row_reason(over, frag):
    r = RR.fail_build(wps_rows(**over), [], train_rows=wps_rows(), **WPS_KW)
    assert r["fail_build"] and any(frag in x for x in r["reasons"])


def test_RED_wps_n_wp_zero_over_the_smoke_but_not_a_single_zero_row():
    one = wps_rows(r10_wps_n_wp=0.0)
    assert not RR.fail_build(one, [], train_rows=wps_rows(), **WPS_KW)["fail_build"]                    # one empty row is fine: the card says "= 0 over the smoke"
    allz = [{**r, "r10_wps_n_wp": 0.0} for r in wps_rows()]
    assert any("== 0 over the G-LIVE smoke" in x for x in RR.fail_build(allz, [], train_rows=wps_rows(), **WPS_KW)["reasons"])


def test_RED_wps_the_ne_mode_is_strictly_wider_than_the_default_below_mode():
    over = wps_rows(r10_wps_n_labelled=17.0)
    assert RR.fail_build(over, [], train_rows=wps_rows(), **WPS_KW)["fail_build"]
    below_only = {k: v for k, v in WPS_KW.items() if k != "labelled_ne"}
    assert not RR.fail_build(over, [], train_rows=wps_rows(), **below_only)["fail_build"]            # BEV / SCR keep "<"


@pytest.mark.parametrize("name,want", [("_perception.r10_wps.1.out.weight", True), ("core.decoder.layers.0.bev_wp.value_proj.weight", True), ("_perception.bev_pool.proj.0.weight", True),
                                       ("core.encoder.stem.weight", False)])
def test_wps_zero_gradient_names(name, want):
    assert RR.fail_build(wps_rows(), [name], train_rows=wps_rows(), **WPS_KW)["fail_build"] is want


def test_wps_new_switches_default_off_so_bev_and_scr_reasons_are_unchanged():
    rows = [{"step": 1, "r10_bev_n_windows": 16.0, "r10_bev_n_labelled": 16.0, "r10_bev_sem": 1.0}]
    assert not RR.fail_build(rows, [])["fail_build"]
    assert RR.fail_build([{**rows[0], "r10_bev_n_labelled": 15.0}], [])["reasons"] == ["r10_bev_n_labelled < batch on 1 rows (first step 1)"]
    assert RR.fail_build([{**rows[0], "r10_bev_n_labelled": 17.0}], [])["fail_build"] is False       # the BEV card's "below the batch" is unchanged


def test_wps_next_arm_rows_are_the_cards():
    n = RR.NAMED_NEXT_ARM_R10WPS
    assert set(n) == set(RR.OUTCOMES) and "four-corner ego-box" in n["NULL"] and "w_cal / 3" in n["ADVERSE"] and "MM ruling D7" in n["INVALID-DOSE"] and "seals NO next arm" in n["INVALID-DOSE"] and "H-R10-WPS-1" in n["PASS"]


# ---- MM ruling D7 (pre-data): the R10-WPS INVALID-DOSE next arm, a pure function of the run's own dose record -------------------------------------------------
def _d7(shares, ws, lo=0.01, hi=109.0):
    rows = [{"step": 13000 + 500 * i, "dcb_share_read": s, "dcb_w_eff": w} for i, (s, w) in enumerate(zip(shares, ws))]
    return RR.invalid_dose_next_arm_r10wps(RR.dose_check(rows, bounds=(lo, hi)))


def test_D7_ceiling_bound_low_share_raises_w_hi_to_3x_w_cal():
    nx = _d7([0.02] * 12, [109.0] * 12)
    assert nx["branch"] == "CEILING-BOUND" and nx["argv_change"] == {"--r10-dose-w-hi": "280.2"} and nx["n_at_hi"] == 12


def test_D7_floor_bound_high_share_names_no_dose_arm():
    nx = _d7([0.40] * 12, [0.01] * 12)
    assert nx["branch"] == "FLOOR-BOUND" and nx["argv_change"] is None and "term-scale defect" in nx["next_arm"]


def test_D7_controller_set_oscillation_lowers_damping():
    nx = _d7([0.01, 0.31] * 6, [60.0, 80.0] * 6)
    assert nx["branch"] == "CONTROLLER-SET/OSCILLATION" and nx["argv_change"] == {"--r10-dose-damping": "0.25"} and nx["crossings"] == nx["pairs"] == 9


def test_D7_controller_set_lag_fires_more_often():
    nx = _d7([0.03] * 12, [60.0 + i for i in range(12)])
    assert nx["branch"] == "CONTROLLER-SET/LAG" and nx["argv_change"] == {"--r10-dose-every": "250"} and nx["crossings"] == 0


def test_D7_RED_a_majority_edge_on_the_wrong_side_is_UNDETERMINED_never_a_guess():
    assert _d7([0.02] * 12, [0.01] * 12)["branch"] == "UNDETERMINED"
    assert _d7([0.40] * 12, [109.0] * 12)["branch"] == "UNDETERMINED"


def test_D7_in_band_or_undecidable_gives_None():
    assert _d7([0.10] * 12, [93.4] * 12) is None
    assert RR.invalid_dose_next_arm_r10wps({"status": "UNDECIDABLE", "invalid_dose": None}) is None
    assert RR.invalid_dose_next_arm_r10wps(None) is None


def test_D7_exactly_half_the_firings_at_the_ceiling_is_not_a_majority():
    nx = _d7([0.02] * 12, [109.0] * 6 + [100.0] * 6)
    assert nx["branch"] == "CONTROLLER-SET/LAG"
