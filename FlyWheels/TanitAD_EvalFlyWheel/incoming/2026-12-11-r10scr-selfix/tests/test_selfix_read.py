"""End-to-end tests of r10_selfix_read.read_selfix on STAND-IN data (synthetic tokens, logs, scores, labels, run folder; the arm-read kit's generator). Not NAVSIM data, not a result.
Score sets over the same 600 stand-in tokens: A1X-C (control), `attr` (the banked comparator) and the two arms `sv` / `sp` = attr with a controllable EP shift (and a DAC change).
ONE input is mutated per RED arm; the read-level rows are driven through the whole reader (every outcome row of the card)."""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

import r10_selfix_read as SX
import r10_selfix_rules as RULES
import r10_read as R
import standin as S

TREE_ID = "3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e_selfix_00000000"
_n = [0]


@pytest.fixture(scope="module")
def mod_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("selfix")


def _mk_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


def _arm_scores(attr_paths, root, tag, shift, dac_hurt=0):
    """arm X = the attr comparator's scores with EP shifted per seed (and DAC zeroed on every `dac_hurt`-th token); PDMS recomputed with the stand-in's NAVSIM formula."""
    out = {}
    for si, s in enumerate(("s0", "s1")):
        df = pd.read_csv(attr_paths[s])
        df[S.COLS["EP"]] = np.clip(df[S.COLS["EP"]].to_numpy() + shift[si], 0, 1)
        if dac_hurt:
            d = df[S.COLS["DAC"]].to_numpy().copy()
            d[np.arange(len(d)) % dac_hurt == 3] = 0.0
            df[S.COLS["DAC"]] = d
        d = {k: df[S.COLS[k]].to_numpy() for k in ("NC", "DAC", "TTC", "EP", "C")}
        df[S.COLS["PDMS"]] = S.pdms(d)
        lab = f"r8nt_{tag}_{S.SEED_LABEL[s]}"
        os.makedirs(os.path.join(root, tag, lab), exist_ok=True)
        p = os.path.join(root, tag, lab, lab + ".csv")
        df.to_csv(p, index=False)
        json.dump({"status": "PASS", "log_failed": 0, "C3_missing": 0, "C3_unexpected": 0, "rows_jsonl_tokens": S.N}, open(p[:-4] + ".counts.json", "w"))
        out[s] = p
    return out


def _fam_files(src_dir, dst_dir, arm):
    """the stand-in families file of arm-minus-A1XC renamed for arm-minus-attr (the reader only looks at the names and the `status`)."""
    os.makedirs(dst_dir, exist_ok=True)
    for lab in S.SEED_LABEL.values():
        shutil.copy(os.path.join(src_dir, f"families_R10SCR_minus_A1XC_{lab}.json"), os.path.join(dst_dir, f"families_{arm.upper()}_minus_ATTR_{lab}.json"))
    return dst_dir


def _diag(root, arm, n_changed=(120, 120)):
    rr = lambda n: {"n_tokens_x_ne_attr_gt_1e-3": n, "frac_tokens_x_ne_attr_gt_1e-3": n / S.N, "max_abs_pose_diff": 2.0, "n": S.N}   # noqa: E731
    p0 = _mk_json(os.path.join(root, f"diag_{arm}.json"), {"paired": {"x_minus_attr": {"path_len_delta_mean_m": 1.2}}, "reach_roll": rr(n_changed[0])})
    _mk_json(os.path.join(root, f"diag_{arm}_s1.json"), {"paired": {"x_minus_attr": {"path_len_delta_mean_m": 1.2}}, "reach_roll": rr(n_changed[1])})
    return p0


def _eq(root, arm, tree=TREE_ID, verdict="PASS", mx=0.0):
    return _mk_json(os.path.join(root, f"EQ_{arm}.json"), {"verdict": verdict, "tree_commit": tree, "n_tokens": 20, "max_abs_m": {"R8_LEGAL": 0.0, "R8_LEGAL_s1": mx}})


def _reach(root, arm, ok=True, verdict="PASS", mode=None, floor_ok=True):
    mode = mode or RULES.ARM_MODE[arm]
    names = [f"env_is_{mode}", "model_eval", "scorer_is_selfix_tree", f"stamp_says_{mode}", f"ranks_by_{mode}"] + (["floor_matches_quote"] if mode == "ep_geom" else [])
    a = _mk_json(os.path.join(root, f"r10_reach_{arm}.json"), {"verdict": "PASS", "checks": []})
    b = _mk_json(os.path.join(root, f"r10_reach_selfix_{arm}.json"), {"verdict": verdict, "mode": mode,
                                                                    "checks": [{"name": n, "ok": (ok if n.startswith("ranks_by") else (floor_ok if n == "floor_matches_quote" else True))} for n in names]})
    return a, b


def _spec(mod_tmp, *, shift_v=(0.30, 0.30), shift_p=(0.30, 0.30), dac_hurt_v=0, mutate=None, **kw):
    _n[0] += 1
    root = os.path.join(str(mod_tmp), f"c{_n[0]}")
    paths = S.build(root, arm="r10scr", shift=(0.0, 0.0))                   # `arm` scores of the stand-in = the attr comparator (== A1X-C with shift 0) ; ctrl = A1X-C
    S.make_f_inf(R, paths)
    paths["selection"] = S.make_selection(root)
    # the attr comparator = A1X-C's scores with a small EP offset (so that attr != ctrl and the three reads are distinct)
    attr = _arm_scores(paths["ctrl"], root, "attr", (0.01, 0.01))
    attr_reads = {s: round(100.0 * float(pd.read_csv(attr[s])[S.COLS["PDMS"]].mean()), 4) for s in ("s0", "s1")}
    av = _mk_json(os.path.join(root, "ATTR_VERDICT.json"), {"reads_x100": {"attr": attr_reads}})
    x_csv = {"sv": _arm_scores(attr, root, "sv", shift_v, dac_hurt_v), "sp": _arm_scores(attr, root, "sp", shift_p)}
    spec = {"inputs": paths["inputs"], "attr_csv": attr, "x_csv": x_csv, "ctrl_csv": paths["ctrl"], "arm_step": S.READ, "ctrl_step": S.READ, "f_inf_file": paths["f_inf"],
            "a1xc_selection": paths["selection"], "run_dir": paths["run_dir"], "glive_json": paths["glive_json"], "glive_metrics": paths["glive_metrics"], "cap_labels_dir": paths["cap_dir"],
            "k0pod_json": paths["k0pod"], "attr_verdict": av, "tree_id": TREE_ID, "expect_n": S.N, "sub_scores": False,
            "eq_json": {}, "reach_json": {}, "reach_selfix_json": {}, "diag_json": {}, "stats_json": {}, "fam_a1xc_dir": {}, "fam_attr_dir": {}}
    for arm in RULES.ARMS:
        spec["eq_json"][arm] = _eq(root, arm)
        spec["reach_json"][arm], spec["reach_selfix_json"][arm] = _reach(root, arm)
        spec["diag_json"][arm] = _diag(root, arm)
        spec["stats_json"][arm] = _mk_json(os.path.join(root, f"stats_{arm}.json"), {"rows": 2 * S.N, "cands": 2 * S.N * 52, "veto_cands": 4000, "veto_rows_any": 3000, "fallback_rows": 40, "floor_rows": 25})
        spec["fam_a1xc_dir"][arm] = paths["families_dir"]
        spec["fam_attr_dir"][arm] = _fam_files(paths["families_dir"], os.path.join(root, f"fam_attr_{arm}"), arm)
    spec["paths"] = paths
    spec.update(kw)
    if mutate:
        mutate(spec)
    return spec


def _read(spec):
    spec = {k: v for k, v in spec.items() if k != "paths"}
    return SX.read_selfix(spec)


# ------------------------------------------------------------------------------------------------------ read-level rows
@pytest.fixture(scope="module")
def green(mod_tmp):
    return _read(_spec(mod_tmp))


def test_GREEN_SELFIX_PASS_both_arms_pass_the_larger_mean_wins(mod_tmp):
    v = _read(_spec(mod_tmp, shift_v=(0.30, 0.30), shift_p=(0.20, 0.20)))
    assert v["status"] == "OK" and v["failed_controls"] == [] and v["presentable"] is True
    s = v["selfix"]
    assert s["outcome"] == "SELFIX-PASS" and s["arm_outcomes"] == {"sv": "PASS", "sp": "PASS"} and s["winner"] == "sv" and s["other_arm_reported_beside"] == ["sp"]
    assert v["quantity"].startswith("D_X(s) = PDMS(X, seed s) - PDMS(attr, seed s)")
    for a in RULES.ARMS:
        b = v["arms"][a]
        assert b["outcome_row"]["mean_D_x100"] > 0.15 and set(b["paired_vs_attr"]) == {"PDMS", "NC", "DAC", "TTC", "EP", "C"} and "all_tokens" in b["cap_slices_vs_attr"]
        assert b["four_families_vs_attr"]["complete"] and set(b["four_families_vs_attr"]["families"]) == {"LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"}
        assert set(b["vs_a1xc_beside"]["families"]["families"]) == {"LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"}
        assert b["selected_plan_length"]["s0"]["paired"]["x_minus_attr"]["path_len_delta_mean_m"] == 1.2
        r = b["rates"]
        assert r["fallback_rate_rows"] == pytest.approx(40 / (2 * S.N)) and r["ep_floor_rate_rows"] == pytest.approx(25 / (2 * S.N)) and r["veto_rate_candidates"] > 0
        assert isinstance(b["pi_list_every_separated_worse_row"], list)


def test_GREEN_every_control_of_sec4_is_in_the_verdict_and_passes(green):
    c = green["controls"]
    for a in RULES.ARMS:
        for k in ("K6_self_pair_zero", "K6_shuffled_pairing_widens", "EQ_A1XC_in_this_mode_on_the_patched_tree", "eval_rank_reach_check", "switch_reached_the_roll",
                  "K0_POD_identity_record", "scorer_count_guards"):
            assert c[f"{a}.{k}"]["pass"] is True, (a, k)
    assert c["attr_read_equals_its_banked_verdict"]["pass"] is True and c["scorer_count_guards_all_score_sets"]["pass"] is True


def test_SELFIX_PASS_one_arm_only_P_wins(mod_tmp):
    v = _read(_spec(mod_tmp, shift_v=(0.0, 0.0), shift_p=(0.25, 0.25)))
    s = v["selfix"]
    assert s["outcome"] == "SELFIX-PASS" and s["arm_outcomes"]["sv"] != "PASS" and s["arm_outcomes"]["sp"] == "PASS" and s["winner"] == "sp" and s["winner_mode"] == "ep_geom"


def test_SELFIX_NONE_when_nothing_moves(mod_tmp):
    v = _read(_spec(mod_tmp, shift_v=(0.0, 0.0), shift_p=(0.0, 0.0)))
    s = v["selfix"]
    assert v["status"] == "STOPPED_CONTROL_FAILED" or s["outcome"] == "SELFIX-NONE"
    # identical scores: the roll control (`switch_reached_the_roll`) comes from the diag file, which still says 120 tokens differ, so the verdict is quotable and reads NONE
    assert s["outcome"] == "SELFIX-NONE" and s["arm_outcomes"] == {"sv": "NULL", "sp": "NULL"} and "listwise" in s["named_next_arm"]


def test_SELFIX_NONE_with_an_ADVERSE_arm_and_the_row_is_reported(mod_tmp):
    v = _read(_spec(mod_tmp, shift_v=(0.0, 0.0), dac_hurt_v=4, shift_p=(0.0, 0.0)))        # sv zeroes DAC on every 4th token: a loss
    s = v["selfix"]
    assert s["arm_outcomes"]["sv"] == "ADVERSE" and s["outcome"] == "SELFIX-NONE"
    assert any("sv minus attr, all tokens PDMS" in r["row"] for r in v["arms"]["sv"]["pi_list_every_separated_worse_row"])      # every separated-worse row is listed


def test_RED_a_pass_row_cannot_be_read_when_the_mean_is_under_the_bar(mod_tmp):
    v = _read(_spec(mod_tmp, shift_v=(0.003, 0.003), shift_p=(0.003, 0.003)))               # EP shift 0.003 ~ D +0.11 x100: separated above 0 but the mean D is below +0.15
    assert v["selfix"]["arm_outcomes"] == {"sv": "NULL", "sp": "NULL"} and v["selfix"]["outcome"] == "SELFIX-NONE"


# ------------------------------------------------------------------------------------------------------ controls RED
@pytest.mark.parametrize("arm", RULES.ARMS)
@pytest.mark.parametrize("what,control", [("eq_fail", "EQ_A1XC_in_this_mode_on_the_patched_tree"), ("eq_tree", "EQ_A1XC_in_this_mode_on_the_patched_tree"),
                                          ("reach_fail", "eval_rank_reach_check"), ("reach_not_ranked", "eval_rank_reach_check"), ("reach_wrong_mode", "eval_rank_reach_check"),
                                          ("roll_zero_s1", "switch_reached_the_roll")])
def test_RED_each_failed_control_withholds_the_verdict(mod_tmp, arm, what, control):
    def mut(spec):
        root = os.path.dirname(spec["eq_json"][arm])
        if what == "eq_fail":
            spec["eq_json"][arm] = _eq(root, arm, verdict="FAIL", mx=0.5)
        elif what == "eq_tree":
            spec["eq_json"][arm] = _eq(root, arm, tree="3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e_attr_426dfd7e")
        elif what == "reach_fail":
            spec["reach_json"][arm], spec["reach_selfix_json"][arm] = _reach(root, arm, verdict="FAIL")
        elif what == "reach_not_ranked":
            spec["reach_json"][arm], spec["reach_selfix_json"][arm] = _reach(root, arm, ok=False)
        elif what == "reach_wrong_mode":
            spec["reach_json"][arm], spec["reach_selfix_json"][arm] = _reach(root, arm, mode="blended")
        elif what == "roll_zero_s1":
            spec["diag_json"][arm] = _diag(root, arm, n_changed=(120, 0))
    v = _read(_spec(mod_tmp, mutate=mut))
    assert v["status"] == "STOPPED_CONTROL_FAILED" and f"{arm}.{control}" in v["failed_controls"] and "WITHHELD" in v["selfix"] and v["presentable"] is False
    assert "verdict_withheld_reason" in v


def test_RED_P_reach_without_the_floor_quote_match_is_a_failure(mod_tmp):
    def mut(spec):
        root = os.path.dirname(spec["eq_json"]["sp"])
        spec["reach_json"]["sp"], spec["reach_selfix_json"]["sp"] = _reach(root, "sp", floor_ok=False)
    v = _read(_spec(mod_tmp, mutate=mut))
    assert "sp.eval_rank_reach_check" in v["failed_controls"] and "sv.eval_rank_reach_check" not in v["failed_controls"]


def test_RED_missing_files_are_failures_not_passes(mod_tmp):
    def mut(spec):
        spec["eq_json"]["sv"] += ".missing"
        spec["reach_selfix_json"]["sp"] = ""
        spec["diag_json"]["sp"] = ""
    v = _read(_spec(mod_tmp, mutate=mut))
    assert set(v["failed_controls"]) >= {"sv.EQ_A1XC_in_this_mode_on_the_patched_tree", "sp.eval_rank_reach_check", "sp.switch_reached_the_roll"} and v["status"] == "STOPPED_CONTROL_FAILED"


def test_RED_the_attr_comparator_that_is_not_the_banked_read_fails_the_attr_control(mod_tmp):
    def mut(spec):
        j = json.load(open(spec["attr_verdict"]))
        j["reads_x100"]["attr"]["s0"] += 0.01                      # 100 x the 5e-4 tolerance
        json.dump(j, open(spec["attr_verdict"], "w"))
    v = _read(_spec(mod_tmp, mutate=mut))
    assert "attr_read_equals_its_banked_verdict" in v["failed_controls"] and v["status"] == "STOPPED_CONTROL_FAILED"
    v = _read(_spec(mod_tmp, mutate=lambda s: s.update(attr_verdict="")))
    assert "attr_read_equals_its_banked_verdict" in v["failed_controls"]


def test_RED_K0_pod_not_supplied_withholds(mod_tmp):
    v = _read(_spec(mod_tmp, mutate=lambda s: s.update(k0pod_json="")))
    assert "sv.K0_POD_identity_record" in v["failed_controls"] and v["status"] == "STOPPED_CONTROL_FAILED"


def test_RED_a_scorer_count_guard_failure_withholds(mod_tmp):
    def mut(spec):
        p = spec["x_csv"]["sp"]["s1"][:-4] + ".counts.json"
        j = json.load(open(p))
        j["status"] = "FAIL"
        json.dump(j, open(p, "w"))
    try:
        v = _read(_spec(mod_tmp, mutate=mut))
    except Exception:                                                # the scorer's own count guard may refuse outright: also a non-verdict
        return
    assert v["status"] == "STOPPED_CONTROL_FAILED"


def test_RED_token_set_difference_is_refused(mod_tmp):
    def cut(spec):
        p = spec["x_csv"]["sv"]["s0"]
        pd.read_csv(p).iloc[:-1].to_csv(p, index=False)
    with pytest.raises(Exception):
        _read(_spec(mod_tmp, mutate=cut))


def test_RED_wrong_step_is_refused(mod_tmp):
    with pytest.raises(R.R10Refusal):
        _read(_spec(mod_tmp, mutate=lambda s: s.update(arm_step=24956)))


def test_RED_incomplete_families_make_it_not_presentable(mod_tmp):
    v = _read(_spec(mod_tmp, mutate=lambda s: s["fam_attr_dir"].update(sv="")))
    assert v["status"] == "OK" and v["presentable"] is False and v["arms"]["sv"]["four_families_vs_attr"]["complete"] is False


def test_the_rates_say_not_supplied_when_the_counters_are_missing(mod_tmp):
    v = _read(_spec(mod_tmp, mutate=lambda s: s["stats_json"].update(sp="")))
    assert v["arms"]["sp"]["rates"]["status"] == "NOT SUPPLIED" and v["status"] == "OK"


# ------------------------------------------------------------------------------------------------------ CLI
def test_cli_writes_the_verdict_file_and_exit_codes(mod_tmp):
    spec = _spec(mod_tmp)
    out = os.path.join(str(mod_tmp), "cli_out")
    argv = ["read", "--inputs", spec["inputs"], "--attr-s0", spec["attr_csv"]["s0"], "--attr-s1", spec["attr_csv"]["s1"], "--ctrl-s0", spec["ctrl_csv"]["s0"], "--ctrl-s1", spec["ctrl_csv"]["s1"],
            "--arm-step", str(S.READ), "--ctrl-step", str(S.READ), "--f-inf-file", spec["f_inf_file"], "--a1xc-selection", spec["a1xc_selection"], "--run-dir", spec["run_dir"],
            "--glive-json", spec["glive_json"], "--glive-metrics", spec["glive_metrics"], "--cap-labels-dir", spec["cap_labels_dir"], "--k0pod-json", spec["k0pod_json"],
            "--attr-verdict", spec["attr_verdict"], "--tree-id", TREE_ID, "--out-dir", out, "--expect-n", str(S.N), "--no-sub-scores",
            "--sv-s0", spec["x_csv"]["sv"]["s0"], "--sv-s1", spec["x_csv"]["sv"]["s1"], "--sp-s0", spec["x_csv"]["sp"]["s0"], "--sp-s1", spec["x_csv"]["sp"]["s1"]]
    for a in RULES.ARMS:
        argv += [f"--{a}-eq-json", spec["eq_json"][a], f"--{a}-reach-json", spec["reach_json"][a], f"--{a}-reach-selfix-json", spec["reach_selfix_json"][a], f"--{a}-diag-json", spec["diag_json"][a],
                 f"--{a}-stats-json", spec["stats_json"][a], f"--{a}-fam-a1xc-dir", spec["fam_a1xc_dir"][a], f"--{a}-fam-attr-dir", spec["fam_attr_dir"][a]]
    assert SX.main(argv) == 0
    j = json.load(open(os.path.join(out, "R10_R10SCR_SELFIX_VERDICT.json")))
    assert j["status"] == "OK" and j["selfix"]["outcome"] == "SELFIX-PASS" and j["presentable"] is True
    rc = SX.main([x for x in argv if x != spec["attr_verdict"]] if False else argv[:argv.index("--attr-verdict")] + ["--attr-verdict", ""] + argv[argv.index("--attr-verdict") + 2:])
    j = json.load(open(os.path.join(out, "R10_R10SCR_SELFIX_VERDICT.json")))
    assert rc == 3 and j["status"] == "STOPPED_CONTROL_FAILED" and j["failed_controls"] == ["attr_read_equals_its_banked_verdict"]
