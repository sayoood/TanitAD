"""R10S3-READKIT: the S3 mode of the read kit (code/r10_s3.py + its three hooks in r10_read.py). Stand-in data only (standin.py / s3_standin.py): NOT A RESULT.
Every new mode has RED arms (a mutation that must turn it red) and the OFF-identity of the S2 paths is pinned. Run the WHOLE file."""
import json
import os
import shutil

import pytest

import r10_read as R
import r10_s3 as S3
import s3_standin as SS
import standin as S


@pytest.fixture(scope="module")
def mod_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("s3read")


@pytest.fixture(scope="module")
def pair(mod_tmp):
    root = str(mod_tmp / "pair")
    p = SS.build_pair(root)
    p["sel"] = S.make_selection(root)
    S.make_f_inf(R, p["h_build"])
    p["fi"] = p["h_build"]["f_inf"]
    return p


def _runs(root, h_seed=0, f_seed=0, **kw):
    return (SS.make_s3_run(root, "h", h_seed, **kw), SS.make_s3_run(root, "f", f_seed, **kw))


# ---- 1. the run-finished check of a --stop-at-step run -----------------------------------------------------------------------------------------
def test_stop_plan_is_read_from_the_arms_own_argv_in_both_flag_forms():
    for argv in (["--steps", "24956", "--stop-at-step", "21837"], ["--steps=24956", "--stop-at-step=21837"], ["x", "--stop-at-step", "21837", "--steps", "24956"]):
        assert S3.stop_plan({"argv": argv}) == {"stop_at_step": 21837, "steps": 24956}
    assert S3.stop_plan({"argv": ["--steps", "100", "--stop-at-step", "40"]}) == {"stop_at_step": 40, "steps": 100}       # not a literal: any registered K


@pytest.mark.parametrize("argv", [["--steps", "24956"], ["--steps", "24956", "--stop-at-step", "1", "--stop-at-step", "2"], ["--steps", "24956", "--stop-at-step", "abc"],
                                  ["--steps", "100", "--stop-at-step", "200"], ["--stop-at-step", "21837"], ["--steps", "24956", "--stop-at-step"], []])
def test_RED_stop_plan_refuses_a_missing_repeated_or_malformed_stop(argv):
    with pytest.raises(S3.S3Refusal):
        S3.stop_plan({"argv": argv})
    with pytest.raises(S3.S3Refusal):
        S3.stop_plan({})


def test_run_finished_green_and_each_mutation_turns_it_red(tmp_path):
    root = str(tmp_path)
    ok = SS.make_s3_run(root, "h", 0)
    rec = S3.load_run(ok)
    assert rec["finished"]["stop_at_step"] == 21837 and rec["finished"]["steps"] == 24956
    for i, kw in enumerate([dict(summary_over={"final_step": 24956, "step": 24956}),      # an S2-style full-schedule value: the run was registered to stop at 21,837
                            dict(summary_over={"final_step": 21836, "step": 21836}),
                            dict(summary_over={"done": False}),
                            dict(drop=("r10_stop",)),
                            dict(summary_over={"r10_stop": {"stopped_at_step": 21000, "steps": 24956}}),
                            dict(summary_over={"r10_stop": {"stopped_at_step": 21837, "steps": 20000}}),
                            dict(drop=("final_step", "step")),
                            dict(summary_over={"step": 24956})]):       # one key right, the other wrong
        bad = SS.make_s3_run(root, "h", 10 + i, **kw)
        with pytest.raises(S3.S3Refusal):
            S3.load_run(bad)


def test_run_finished_accepts_the_trainers_own_step_key_when_final_step_is_absent(tmp_path):
    d = SS.make_s3_run(str(tmp_path), "h", 0, drop=("final_step",))        # refc_v3_train.py:12920 writes `step`
    assert S3.load_run(d)["finished"]["final_step_key_used"] == "step"


def test_the_stop_is_not_a_literal_a_run_registered_at_another_K_passes_its_own_check_but_not_the_read_step_control(pair, tmp_path):
    d = SS.make_s3_run(str(tmp_path), "h", 0, stop=20000)
    assert S3.load_run(d)["finished"]["stop_at_step"] == 20000
    out = str(tmp_path / "out")
    assert R.main(SS.read_argv(pair, pair["h_build"], out, d, pair["sel"], pair["fi"])) == 3         # STOPPED_CONTROL_FAILED: stop 20,000 != the read step 21,837
    v = json.load(open(os.path.join(out, "R10_R10S3H_S0_VERDICT.json")))
    assert "run_stop_step_equals_the_read_step" in v["failed_controls"] and v["presentable"] is False


# ---- 2. OFF-identity: the S2 paths are what they were ---------------------------------------------------------------------------------------
def test_OFF_the_S2_table_and_run_check_are_untouched(mod_tmp):
    assert set(R.ARMS) == {"r10bev", "r10scr", "r10wps"} and R.FINAL_STEP == 24956 and all(not a.get("s3") for a in R.ARMS.values())
    assert set(S3.ARMS) == {"r10s3h", "r10s3f"} and not set(S3.ARMS) & set(R.ARMS)
    root = str(mod_tmp / "off")
    p = S.build(root, final_step=21837)                   # a S3-style finished step on an S2 arm's run dir: the S2 check still demands 24,956
    with pytest.raises(R.R10Refusal, match="not finished at 24956"):
        R.run_record(p["run_dir"], R.ARMS["r10bev"], R.load_glive(p["glive_json"], p["glive_metrics"], R.ARMS["r10bev"]))
    p2 = S.build(str(mod_tmp / "off2"))
    assert R.run_record(p2["run_dir"], R.ARMS["r10bev"], R.load_glive(p2["glive_json"], p2["glive_metrics"], R.ARMS["r10bev"]))["final_step"] == 24956


def test_OFF_an_S2_arm_never_takes_a_train_seed_and_its_verdict_has_no_S3_keys(pair, tmp_path):
    root = str(tmp_path / "s2")
    p = S.build(root)
    sel = S.make_selection(root)
    S.make_f_inf(R, p)
    argv = ["read", "--arm", "r10bev", "--inputs", p["inputs"], "--arm-s0", p["arm"]["s0"], "--arm-s1", p["arm"]["s1"], "--ctrl-s0", p["ctrl"]["s0"], "--ctrl-s1", p["ctrl"]["s1"],
            "--arm-step", "21837", "--ctrl-step", "21837", "--f-inf-file", p["f_inf"], "--a1xc-selection", sel, "--run-dir", p["run_dir"], "--glive-json", p["glive_json"],
            "--glive-metrics", p["glive_metrics"], "--cap-labels-dir", p["cap_dir"], "--families-dir", p["families_dir"], "--k0pod-json", p["k0pod"], "--expect-n", str(S.N),
            "--no-sub-scores", "--dry-standin"]
    assert R.main(argv + ["--out-dir", str(tmp_path / "o1"), "--train-seed", "0"]) == 2          # an S3 option on an S2 arm: refused
    assert R.main(argv + ["--out-dir", str(tmp_path / "o2")]) == 0
    v = json.load(open(tmp_path / "o2" / "R10_R10BEV_VERDICT.json"))
    assert v["id"] == "R10_ARM_VERDICT" and v["outcome"] == "PASS" and "train_seed" not in v and "card_sealed" not in v
    for a in ("--glive-json", "--glive-metrics"):          # the S2 arms still REQUIRE the minting gate's G-LIVE reading (argparse error)
        i = argv.index(a)
        with pytest.raises(SystemExit) as e:
            R.main(argv[:i] + argv[i + 2:] + ["--out-dir", str(tmp_path / "o3")])
        assert e.value.code == 2


# ---- 3. the S3 arm read ----------------------------------------------------------------------------------------------------------------------
def test_s3_arm_read_green_is_beside_only_unsealed_and_never_presentable(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", None)          # the DRAFT-card state this test pins (the real card was sealed 2026-12-15: r10_s3.py:35)
    h_run = SS.make_s3_run(str(tmp_path), "h", 0)
    out = str(tmp_path / "out")
    assert R.main(SS.read_argv(pair, pair["h_build"], out, h_run, pair["sel"], pair["fi"])) == 0          # no --glive-* flags: optional for S3
    v = json.load(open(os.path.join(out, "R10_R10S3H_S0_VERDICT.json")))
    assert v["id"] == "R10S3_ARM_VERDICT" and v["status"] == "OK" and v["failed_controls"] == [] and v["run"] == "nt-r10s3h-s0" and v["train_seed"] == 0
    assert v["outcome"] == "BESIDE-ONLY" and v["card_sealed"] is False and v["presentable"] is False and "DRAFT" in v["not_presentable_reason"]
    assert "lever_pass" not in v and "dose" not in v and v["run_record"]["fail_build"]["fail_build"] is None
    assert v["run_record"]["finished"]["stop_at_step"] == 21837 and v["controls"]["run_dir_is_this_arms_and_training_seed"]["pass"]
    assert v["paired_all_tokens"]["PDMS"]["s0"]["status"] == "OK" and v["a1xc_selection"]["chosen_step"] == 21837


def test_RED_s3_arm_read_refuses_by_exit_2(pair, tmp_path):
    ok_run = SS.make_s3_run(str(tmp_path), "h", 0)
    base = lambda **k: SS.read_argv(pair, pair["h_build"], str(tmp_path / "o"), k.pop("run", ok_run), pair["sel"], pair["fi"], **k)       # noqa: E731
    assert R.main(base(seed=None)) == 2                                                                               # no --train-seed: the run name is unknown
    bad = SS.make_s3_run(str(tmp_path), "h", 0, name="bad", summary_over={"final_step": 24956, "step": 24956})
    assert R.main(base(run=bad)) == 2                                                                                 # S2's value is not this run's registered stop
    assert R.main(base(run=SS.make_s3_run(str(tmp_path), "h", 0, name="nostop", argv=["--steps", "24956"]))) == 2
    with pytest.raises(SystemExit):
        R.main(base(arm="r10s3x"))
    glive = SS.make_s3_run(str(tmp_path), "h", 0, name="g")
    jj = str(tmp_path / "G-LIVE.json")
    json.dump({"check": "G-LIVE", "status": "FAIL", "binding": {"commit": "c" * 40}, "details": {"run_dir": "/x/gate_cccccccccccc_nt-r10s3h-s0/smoke/t"}}, open(jj, "w"))
    assert R.main(base(run=glive, extra=("--glive-json", jj))) == 2                                                   # a supplied G-LIVE must be a recorded PASS for THIS run


def test_RED_s3_arm_read_with_the_wrong_run_dir_name_fails_a_control(pair, tmp_path):
    d = SS.make_s3_run(str(tmp_path), "f", 0)          # an R10-F run dir offered to the R10-H read
    out = str(tmp_path / "out")
    assert R.main(SS.read_argv(pair, pair["h_build"], out, d, pair["sel"], pair["fi"])) == 3
    v = json.load(open(os.path.join(out, "R10_R10S3H_S0_VERDICT.json")))
    assert "run_dir_is_this_arms_and_training_seed" in v["failed_controls"]


def test_s3_arm_read_with_the_real_sealed_card_is_sealed_but_a_dry_standin_is_still_not_presentable(pair, tmp_path):
    assert S3.CARD_SEALED_SHA256 is not None and len(S3.CARD_SEALED_SHA256) == 64          # the real constant
    h_run = SS.make_s3_run(str(tmp_path), "h", 0)
    out = str(tmp_path / "out")
    assert R.main(SS.read_argv(pair, pair["h_build"], out, h_run, pair["sel"], pair["fi"])) == 0          # argv keeps --dry-standin
    v = json.load(open(os.path.join(out, "R10_R10S3H_S0_VERDICT.json")))
    assert v["status"] == "OK" and v["failed_controls"] == [] and v["outcome"] == "BESIDE-ONLY"
    assert v["card_sealed"] is True and v["presentable"] is False and "not_presentable_reason" not in v and "NOT A RESULT" in v["WARNING"]      # r10_s3.py:241: dry_standin alone blocks it


def test_s3_seal_flag_is_the_only_gate_to_presentable(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", "0" * 64)
    out = str(tmp_path / "out")
    h_run = SS.make_s3_run(str(tmp_path), "h", 0)
    argv = SS.read_argv(pair, pair["h_build"], out, h_run, pair["sel"], pair["fi"])
    argv.remove("--dry-standin")
    assert R.main(argv) == 0
    v = json.load(open(os.path.join(out, "R10_R10S3H_S0_VERDICT.json")))
    assert v["card_sealed"] is True and v["presentable"] is True      # RED arm of the previous: with the card sealed and nothing failing the same read IS presentable


# ---- 4. the H - F pairing --------------------------------------------------------------------------------------------------------------------
def _pair(pair, tmp_path, name="pf", **kw):
    h, f = _runs(str(tmp_path / name))
    argv = SS.pair_argv(pair, str(tmp_path / name / "out"), kw.pop("h_run", h), kw.pop("f_run", f), pair["sel"], **kw)
    return R.main(argv), str(tmp_path / name / "out")


def test_pair_hf_green_same_tree(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(S3, "CARD_SEALED_SHA256", None)          # DRAFT-card state (the real card is sealed: r10_s3.py:35)
    rc, out = _pair(pair, tmp_path, h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H)
    assert rc == 0
    v = json.load(open(os.path.join(out, "R10S3_HF_PAIR_s0.json")))
    assert v["status"] == "OK" and v["failed_controls"] == [] and v["training_seed"] == 0 and v["card_sealed"] is False and v["presentable"] is False
    assert v["controls"]["C_EQHF"]["mode"] == "SAME_TREE" and v["read_step"] == 21837
    for i in ("i0", "i1"):
        c = v["delta_HF"][i]
        assert c["delta_x100"] > 0 and c["separated_above_0_log_and_drive"] is True and c["separated_below_0_log_and_drive"] is False
    assert v["reads_x100"]["H"]["s0"] > v["reads_x100"]["F"]["s0"] and "HIER-1" in v["not_decided_here"]
    assert set(v["guard_metrics_HF"]) == {"NC", "DAC", "TTC", "EP"} and v["H_minus_A1XC"]["s0"]["delta_x100"] > v["F_minus_A1XC"]["s0"]["delta_x100"]


def test_pair_hf_with_the_real_sealed_card_is_sealed_but_a_dry_standin_is_still_not_presentable(pair, tmp_path):
    assert S3.CARD_SEALED_SHA256 is not None
    rc, out = _pair(pair, tmp_path, h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H)
    assert rc == 0
    v = json.load(open(os.path.join(out, "R10S3_HF_PAIR_s0.json")))
    assert v["status"] == "OK" and v["card_sealed"] is True and v["presentable"] is False and "not_presentable_reason" not in v      # r10_s3.py:368: dry_standin blocks it


def test_pair_hf_direction_flips_when_the_arms_are_swapped(pair, tmp_path):
    q = dict(pair, h=pair["f"], f=pair["h"])           # F's score files offered as H and the reverse: the sign must flip (the pairing is a - b, not symmetric)
    rc, out = _pair(q, tmp_path, "sw", h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H)
    assert rc == 0
    v = json.load(open(os.path.join(out, "R10S3_HF_PAIR_s0.json")))
    assert v["delta_HF"]["i0"]["delta_x100"] < 0 and v["delta_HF"]["i0"]["separated_below_0_log_and_drive"] is True


def test_C_EQHF_different_commits_need_a_PASS_record_under_Fs_tree(pair, tmp_path):
    rc, _ = _pair(pair, tmp_path, "e0")
    assert rc == 2                                                                         # commits differ, no --eqhf-json: refused
    eq = SS.write_eq(str(tmp_path / "eq_ok.json"))
    rc, out = _pair(pair, tmp_path, "e1", extra=("--eqhf-json", eq))
    assert rc == 0
    v = json.load(open(os.path.join(out, "R10S3_HF_PAIR_s0.json")))
    assert v["controls"]["C_EQHF"]["mode"] == "EQ_RECORD" and v["controls"]["C_EQHF"]["max_abs_m"] == {"R8_LEGAL": 0.0, "R8_LEGAL_s1": 0.0}
    for i, bad in enumerate([dict(tree_commit=SS.COMMIT_H), dict(verdict="FAIL"), dict(n=19), dict(tol=1e-3), dict(worst=(0.0, 2e-4)), dict(schema="other"), dict(tree_commit="c" * 40)]):
        rc, _ = _pair(pair, tmp_path, f"ebad{i}", extra=("--eqhf-json", SS.write_eq(str(tmp_path / f"eq_bad{i}.json"), **bad)))
        assert rc == 2, bad
    rc, _ = _pair(pair, tmp_path, "emiss", extra=("--eqhf-json", str(tmp_path / "does_not_exist.json")))
    assert rc == 2


def test_RED_pair_hf_refusals(pair, tmp_path):
    same = dict(h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H)
    assert _pair(pair, tmp_path, "r0", h_commit="short", f_commit="short")[0] == 2                      # not a 40-hex commit
    h0, f1 = SS.make_s3_run(str(tmp_path / "r1"), "h", 0), SS.make_s3_run(str(tmp_path / "r1"), "f", 1)
    assert _pair(pair, tmp_path, "r1x", h_run=h0, f_run=f1, **same)[0] == 2                              # two different training seeds are not a pair
    hf = SS.make_s3_run(str(tmp_path / "r2"), "f", 0)
    assert _pair(pair, tmp_path, "r2x", h_run=hf, f_run=hf, **same)[0] == 2                              # H's run dir must be an h run
    bad = SS.make_s3_run(str(tmp_path / "r3"), "f", 0, summary_over={"final_step": 24956, "step": 24956})
    assert _pair(pair, tmp_path, "r3x", f_run=bad, **same)[0] == 2                                       # C-RUN applies to BOTH arms
    other = SS.make_s3_run(str(tmp_path / "r4"), "h", 0, stop=20000)
    assert _pair(pair, tmp_path, "r4x", h_run=other, **same)[0] == 2                                     # the stop is the read step
    assert _pair(pair, tmp_path, "r5", step="18717", **same)[0] == 2                                     # not the selection's chosen step
    same_files = dict(pair, f=pair["h"])
    assert _pair(same_files, tmp_path, "r6", **same)[0] == 2                                             # H and F score files are the SAME file


def test_RED_pair_hf_a_copy_of_H_under_Fs_name_fails_the_content_control(pair, tmp_path):
    cp = {s: str(tmp_path / f"copy_{s}.csv") for s in ("s0", "s1")}
    for s in cp:
        shutil.copy(pair["h"][s], cp[s])
        shutil.copy(pair["h"][s][:-4] + ".counts.json", cp[s][:-4] + ".counts.json")
    q = dict(pair, f=cp)
    rc, out = _pair(q, tmp_path, "cp", h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H)
    assert rc == 3
    v = json.load(open(os.path.join(out, "R10S3_HF_PAIR_s0.json")))
    assert "H_and_F_score_files_differ_in_content" in v["failed_controls"] and v["presentable"] is False
    assert v["delta_HF"]["i0"]["delta_x100"] == 0.0


def test_pair_hf_dry_standin_flag_is_what_makes_the_warning_appear(pair, tmp_path):
    rc, out = _pair(pair, tmp_path, "w", h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H)
    assert "NOT A RESULT" in json.load(open(os.path.join(out, "R10S3_HF_PAIR_s0.json")))["WARNING"]
