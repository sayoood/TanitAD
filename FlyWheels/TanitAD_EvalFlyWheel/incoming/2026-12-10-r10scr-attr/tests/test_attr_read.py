"""End-to-end tests of r10_attr_read.read_attr on STAND-IN data (synthetic tokens, logs, scores, labels, run folder; the arm-read kit's generator). Not NAVSIM data, not a result.
Three score sets over the same 600 stand-in tokens: A1X-C (control), `heads` (the R10-SCR read: worse than A1X-C on EP) and `attr` (heads + an EP shift). ONE input is mutated per RED arm."""
import json
import os

import numpy as np
import pandas as pd
import pytest

import r10_attr_read as AR_
import r10_read as R
import r10_attr_rules as RULES
import standin as S

TREE_ID = "3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e_attr_426dfd7e"
_n = [0]


@pytest.fixture(scope="module")
def mod_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("attr")


def _attr_scores(paths, root, shift):
    """attr = the heads read's scores with EP shifted per seed; PDMS recomputed with the NAVSIM v1.1 formula (the stand-in's)."""
    out = {}
    for si, s in enumerate(("s0", "s1")):
        df = pd.read_csv(paths["arm"][s])
        ep = np.clip(df[S.COLS["EP"]].to_numpy() + shift[si], 0, 1)
        df[S.COLS["EP"]] = ep
        d = {k: df[S.COLS[k]].to_numpy() for k in ("NC", "DAC", "TTC", "EP", "C")}
        df[S.COLS["PDMS"]] = S.pdms(d)
        lab = f"r8nt_ra_{S.SEED_LABEL[s]}"
        os.makedirs(os.path.join(root, "attr", lab), exist_ok=True)
        p = os.path.join(root, "attr", lab, lab + ".csv")
        df.to_csv(p, index=False)
        json.dump({"status": "PASS", "log_failed": 0, "C3_missing": 0, "C3_unexpected": 0, "rows_jsonl_tokens": S.N}, open(p[:-4] + ".counts.json", "w"))
        out[s] = p
    return out


def _mk_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    return path


def _spec(mod_tmp, *, heads_shift=(-0.08, -0.08), attr_shift=(0.06, 0.06), eq="PASS", eq_tree=TREE_ID, reach="PASS", reach_attr="PASS", reach_ok=True, k0=True, diag=True, mutate=None):
    _n[0] += 1
    root = os.path.join(str(mod_tmp), f"c{_n[0]}")
    paths = S.build(root, arm="r10scr", shift=heads_shift)
    S.make_f_inf(R, paths)
    paths["selection"] = S.make_selection(root)
    attr = _attr_scores(paths, root, attr_shift)
    # the registered heads delta for the stand-in = what the heads stand-in reads vs the control (the real one is -2.183; the control checks the SAME relation)
    ctrl = {s: pd.read_csv(paths["ctrl"][s]) for s in ("s0", "s1")}
    heads = {s: pd.read_csv(paths["arm"][s]) for s in ("s0", "s1")}
    hd = {s: round(100.0 * float(heads[s][S.COLS["PDMS"]].mean() - ctrl[s][S.COLS["PDMS"]].mean()), 4) for s in ("s0", "s1")}
    hv = _mk_json(os.path.join(root, "HEADS_VERDICT.json"), {"reads_x100": {"delta": hd}})
    eqj = _mk_json(os.path.join(root, "EQ_A1XC.json"), {"verdict": eq, "tree_commit": eq_tree, "n_tokens": 20, "max_abs_m": {"R8_LEGAL": 0.0, "R8_LEGAL_s1": 0.0 if eq == "PASS" else 0.5}})
    names = ("env_is_blended", "model_eval", "scorer_is_attr_tree", "stamp_says_blended", "ranks_by_blended")
    rj = _mk_json(os.path.join(root, "r10_reach.json"), {"verdict": reach, "checks": []})
    ra = _mk_json(os.path.join(root, "r10_reach_attr.json"), {"verdict": reach_attr, "checks": [{"name": n, "ok": (reach_ok if n == "ranks_by_blended" else True)} for n in names]})
    spec = {"inputs": paths["inputs"], "attr_csv": attr, "heads_csv": paths["arm"], "ctrl_csv": paths["ctrl"], "arm_step": S.READ, "ctrl_step": S.READ, "f_inf_file": paths["f_inf"],
            "a1xc_selection": paths["selection"], "run_dir": paths["run_dir"], "glive_json": paths["glive_json"], "glive_metrics": paths["glive_metrics"], "cap_labels_dir": paths["cap_dir"],
            "families_dir": paths["families_dir"], "k0pod_json": paths["k0pod"] if k0 else "", "heads_verdict": hv, "eq_json": eqj, "reach_json": rj, "reach_attr_json": ra, "tree_id": TREE_ID,
            "heads_delta_registered": float(np.mean(list(hd.values()))), "expect_n": S.N, "sub_scores": False}
    if diag:
        _rr = {"frac_tokens_attr_ne_heads_gt_1e-3": 0.6, "max_abs_pose_diff": 3.0, "n": S.N}
        spec["diag_json"] = _mk_json(os.path.join(root, "diag.json"), {"paired": {"attr_minus_heads": {"path_len_delta_mean_m": 2.5}}, "reach_roll": _rr})
        _mk_json(os.path.join(root, "diag_s1.json"), {"paired": {"attr_minus_heads": {"path_len_delta_mean_m": 2.5}}, "reach_roll": _rr})
    if mutate:
        mutate(spec, paths)
    return spec


@pytest.fixture(scope="module")
def base(mod_tmp):
    return AR_.read_attr(_spec(mod_tmp, diag=True))


def test_green_selector_dominant_when_attr_recovers_more_than_the_threshold_and_is_separated(base):
    v = base
    assert v["status"] == "OK" and v["failed_controls"] == [] and v["attribution"]["outcome"] in RULES.OUTCOMES
    a = v["attribution"]
    assert a["R_x100"] > 1.09 and a["clause_separated_above_0_both_seeds_log_and_drive"] and a["outcome"] == "SELECTOR-DOMINANT"
    assert v["quantity"].startswith("R = mean over the two inference seeds of (PDMS_attr - PDMS_heads)")
    # the three pairings are all present and add up
    ctl = v["controls"]["three_way_identity"]
    assert ctl["pass"] and abs(ctl["attr_minus_a1xc"]["s0"] - (ctl["heads_minus_a1xc"]["s0"] + ctl["attr_minus_heads"]["s0"])) < 1e-3
    assert set(v["attr_vs_heads"]["paired_all_tokens"]) >= {"PDMS", "NC", "DAC", "TTC", "EP"} and "all_tokens" in v["attr_vs_heads"]["cap_slices"]
    assert set(v["attr_vs_a1xc"]["families"]["families"]) == {"LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC"}
    assert v["beside_deciding_nothing"]["selected_plan_length"]["paired"]["attr_minus_heads"]["path_len_delta_mean_m"] == 2.5
    assert v["beside_deciding_nothing"]["EP_delta_attr_minus_heads_x100"]["s0"] > 0
    assert v["presentable"] is True and v["heads_delta_vs_a1xc_registered"] < 0
    for k in ("K6_self_pair_zero", "K6_shuffled_pairing_widens", "K0_POD_identity_record", "EQ_A1XC_on_the_patched_tree", "eval_rank_reach_check", "K6_self_pair_zero_attr_heads"):
        assert v["controls"][k]["pass"] is True, k


def test_decoder_dominant_when_attr_recovers_nothing(mod_tmp):
    v = AR_.read_attr(_spec(mod_tmp, attr_shift=(0.0, 0.0)))
    assert v["status"] == "OK" and v["attribution"]["outcome"] == "DECODER-DOMINANT" and v["attribution"]["R_x100"] == pytest.approx(0.0, abs=1e-9)
    assert "q DETACHED" in v["attribution"]["named_next_arm"]


def test_decoder_dominant_when_the_recovery_is_below_the_threshold(mod_tmp):
    v = AR_.read_attr(_spec(mod_tmp, attr_shift=(0.012, 0.012)))
    a = v["attribution"]
    assert 0 < a["R_x100"] < 1.09 and a["outcome"] == "DECODER-DOMINANT"


@pytest.mark.parametrize("kw,control", [(dict(eq="FAIL"), "EQ_A1XC_on_the_patched_tree"), (dict(eq_tree="3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e"), "EQ_A1XC_on_the_patched_tree"),
                                         (dict(reach_attr="FAIL"), "eval_rank_reach_check"), (dict(reach_ok=False), "eval_rank_reach_check"), (dict(reach="FAIL"), "eval_rank_reach_check"),
                                         (dict(k0=False), "K0_POD_identity_record")])
def test_RED_each_failed_or_missing_control_withholds_the_verdict(mod_tmp, kw, control):
    v = AR_.read_attr(_spec(mod_tmp, **kw))
    assert v["status"] == "STOPPED_CONTROL_FAILED" and control in v["failed_controls"] and "WITHHELD" in v["attribution"] and v["presentable"] is False
    assert "verdict_withheld_reason" in v


def test_RED_a_missing_eq_or_reach_file_is_a_failure_not_a_pass(mod_tmp):
    def drop(spec, paths):
        spec["eq_json"] = spec["eq_json"] + ".missing"
        spec["reach_attr_json"] = ""
    v = AR_.read_attr(_spec(mod_tmp, mutate=drop))
    assert set(v["failed_controls"]) >= {"EQ_A1XC_on_the_patched_tree", "eval_rank_reach_check"} and v["status"] == "STOPPED_CONTROL_FAILED"


def test_RED_heads_csv_that_is_not_the_banked_read_fails_the_heads_control(mod_tmp):
    def tamper(spec, paths):                                       # the banked verdict says another delta than the CSVs given read
        j = json.load(open(spec["heads_verdict"]))
        j["reads_x100"]["delta"]["s0"] += 0.5
        json.dump(j, open(spec["heads_verdict"], "w"))
    v = AR_.read_attr(_spec(mod_tmp, mutate=tamper))
    assert "heads_read_equals_its_banked_verdict" in v["failed_controls"]


def test_RED_a_wrong_registered_heads_delta_fails_the_heads_control(mod_tmp):
    def reg(spec, paths):
        spec["heads_delta_registered"] = -2.183                    # the REAL registered value does not match the stand-in heads read
    v = AR_.read_attr(_spec(mod_tmp, mutate=reg))
    assert "heads_read_equals_its_banked_verdict" in v["failed_controls"]


def test_RED_token_set_difference_is_refused(mod_tmp):
    def cut(spec, paths):
        p = spec["attr_csv"]["s0"]
        df = pd.read_csv(p).iloc[:-1]
        df.to_csv(p, index=False)
    with pytest.raises(Exception):
        AR_.read_attr(_spec(mod_tmp, mutate=cut))


def test_RED_wrong_step_is_refused(mod_tmp):
    def step(spec, paths):
        spec["arm_step"] = 24956
    with pytest.raises(R.R10Refusal):
        AR_.read_attr(_spec(mod_tmp, mutate=step))


def test_RED_incomplete_families_make_it_not_presentable(mod_tmp):
    def nofam(spec, paths):
        spec["families_dir"] = ""
    v = AR_.read_attr(_spec(mod_tmp, mutate=nofam))
    assert v["status"] == "OK" and v["presentable"] is False


def test_cli_writes_the_verdict_file_and_exit_codes(mod_tmp, capsys):
    spec = _spec(mod_tmp)
    argv = ["read", "--inputs", spec["inputs"], "--attr-s0", spec["attr_csv"]["s0"], "--attr-s1", spec["attr_csv"]["s1"], "--heads-s0", spec["heads_csv"]["s0"], "--heads-s1", spec["heads_csv"]["s1"],
            "--ctrl-s0", spec["ctrl_csv"]["s0"], "--ctrl-s1", spec["ctrl_csv"]["s1"], "--arm-step", str(S.READ), "--ctrl-step", str(S.READ), "--f-inf-file", spec["f_inf_file"],
            "--a1xc-selection", spec["a1xc_selection"], "--run-dir", spec["run_dir"], "--glive-json", spec["glive_json"], "--glive-metrics", spec["glive_metrics"],
            "--cap-labels-dir", spec["cap_labels_dir"], "--families-dir", spec["families_dir"], "--k0pod-json", spec["k0pod_json"], "--heads-verdict", spec["heads_verdict"],
            "--eq-json", spec["eq_json"], "--reach-json", spec["reach_json"], "--reach-attr-json", spec["reach_attr_json"], "--tree-id", TREE_ID, "--out-dir", os.path.join(str(mod_tmp), "cli_out"),
            "--expect-n", str(S.N), "--no-sub-scores", "--diag-json", spec["diag_json"]]
    rc = AR_.main(argv)                                           # the stand-in heads delta is not the real -2.183: the heads control fails, exit 3, and the file is written anyway
    j = json.load(open(os.path.join(str(mod_tmp), "cli_out", "R10_R10SCR_ATTR_VERDICT.json")))
    assert rc == 3 and j["status"] == "STOPPED_CONTROL_FAILED" and j["failed_controls"] == ["heads_read_equals_its_banked_verdict"]


def test_RED_without_the_post_roll_diag_the_verdict_is_withheld(mod_tmp):
    """MM 2026-12-10: `switch_reached_the_roll` not supplied = FAIL (a control not supplied is not a pass)."""
    v = AR_.read_attr(_spec(mod_tmp, diag=False))
    assert v["status"] == "STOPPED_CONTROL_FAILED" and "switch_reached_the_roll" in v["failed_controls"]
