#!/usr/bin/env python3
"""dry_run -- proves the whole reader path (f_inf -> read -> verdict JSON) runs end to end on the dev-box CPU with STAND-IN data, and that each outcome row
is reachable by mutating ONE input. NOT A RESULT: every token, score, label and run row is synthetic (tests/standin.py). Nothing here may be quoted.

    python dry_run.py --scratch <fresh empty dir> --out-dir <dir>     (env: A1READ_CODE / NAVSIM_BARS8_PATH / NAVSIM_CI_PATH or R10_EXPORT, as for the tests)
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
import conftest  # noqa: E402,F401   (sets the pinned-instrument env)
import r10_read as R  # noqa: E402
import standin as S  # noqa: E402

SCENARIOS = [  # name, build kwargs, expected outcome (arm r10bev unless the name starts with r10scr_ / r10wps_)
    ("green", {}, "PASS"),
    ("one_seed_arm_equals_control", {"shift": (0.04, 0.0)}, "NULL"),
    ("dac_worse", {"dac_drop": (0.1, 0.1)}, "ADVERSE"),
    ("cap9_slice_worse_both_seeds", {"slice_hurt": "cap9"}, "ADVERSE"),
    ("labelled_below_batch", {"glive_short": True}, "FAIL-BUILD"),
    ("training_only_shortfall_clean_glive", {"n_lab_short": True}, "PASS"),
    ("dose_mean_out_of_band", {"shares": [0.9, 0.9] + [0.03] * 23}, "INVALID-DOSE"),
    ("r10scr_green", {"arm": "r10scr"}, "PASS"),
    ("r10scr_null", {"arm": "r10scr", "shift": (0.04, 0.0)}, "NULL"),
    ("r10scr_dac_worse", {"arm": "r10scr", "dac_drop": (0.1, 0.1)}, "ADVERSE"),
    ("r10scr_labelled_below_batch", {"arm": "r10scr", "glive_short": True}, "FAIL-BUILD"),
    ("r10scr_glive_no_parts", {"arm": "r10scr", "glive_no_parts": True}, "FAIL-BUILD"),
    ("r10scr_training_only_no_parts_clean_glive", {"arm": "r10scr", "no_parts_at": 6}, "PASS"),
    ("r10scr_out_of_band_dcb_rows_ignored_no_invalid_dose", {"arm": "r10scr", "shares": [0.9] * 25}, "PASS"),
    ("r10wps_green", {"arm": "r10wps"}, "PASS"),
    ("r10wps_null", {"arm": "r10wps", "shift": (0.04, 0.0)}, "NULL"),
    ("r10wps_dac_worse", {"arm": "r10wps", "dac_drop": (0.1, 0.1)}, "ADVERSE"),
    ("r10wps_labelled_below_batch", {"arm": "r10wps", "glive_short": True}, "FAIL-BUILD"),
    ("r10wps_no_waypoint_supervised_over_the_smoke", {"arm": "r10wps", "glive_zero_wp": True}, "FAIL-BUILD"),
    ("r10wps_training_only_shortfall_clean_glive", {"arm": "r10wps", "n_lab_short": True}, "PASS"),
    ("r10wps_dose_mean_out_of_band", {"arm": "r10wps", "shares": [0.9, 0.9] + [0.03] * 23}, "INVALID-DOSE"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.scratch) and os.listdir(a.scratch):
        print("scratch dir must be empty/new", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    rep = {"NOT_A_RESULT": True, "note": "stand-in, not a result: synthetic tokens / scores / labels / run rows (tests/standin.py)", "scenarios": {}}
    ok_all = True
    for name, kw, want in SCENARIOS:
        root = os.path.join(a.scratch, name)
        arm = kw.get("arm", "r10bev")
        p = S.build(root, **kw)
        fi = os.path.join(root, "F_INF_A1XC.json")
        sel = S.make_selection(root)            # STAND-IN selection file (chosen_step 21837, status OK); not A1X-C's real one
        rc1 = R.main(["f_inf", "--inputs", p["inputs"], "--ctrl-s0", p["ctrl"]["s0"], "--ctrl-s1", p["ctrl"]["s1"], "--ctrl-step", str(S.READ), "--a1xc-selection", sel, "--out", fi])
        out = os.path.join(a.out_dir, name)
        rc2 = R.main(["read", "--arm", arm, "--inputs", p["inputs"], "--arm-s0", p["arm"]["s0"], "--arm-s1", p["arm"]["s1"], "--ctrl-s0", p["ctrl"]["s0"],
                      "--ctrl-s1", p["ctrl"]["s1"], "--arm-step", str(S.READ), "--ctrl-step", str(S.READ), "--f-inf-file", fi, "--a1xc-selection", sel, "--run-dir", p["run_dir"], "--glive-json", p["glive_json"], "--glive-metrics", p["glive_metrics"],
                      "--cap-labels-dir", p["cap_dir"], "--families-dir", p["families_dir"], "--k0pod-json", p["k0pod"], "--out-dir", out,
                      "--expect-n", str(S.N), "--dry-standin"] + ([] if name in ("green", "r10scr_green", "r10wps_green") else ["--no-sub-scores"]))
        v = json.load(open(os.path.join(out, f"R10_{arm.upper()}_VERDICT.json"), encoding="utf-8"))
        good = bool(rc1 == 0 and rc2 == 0 and v["outcome"] == want and v["presentable"] is False and "NOT A RESULT" in v["WARNING"])
        ok_all &= good
        rep["scenarios"][name] = {"expected": want, "got": v["outcome"], "ok": good, "lever_pass": v["lever_pass"]["pass"], "metric_guard_holds": v["metric_guard"]["holds"],
                                  "cap_guard_holds": v["cap_guard"]["holds"], "dose_mean_share": v["dose"].get("mean_share"), "fail_build_reasons": v["fail_build"]["reasons"], "training_rows_reported_never_decides": v["run_record"]["training_rows_labelled_reported_never_decides"],
                                  "prediction_2": v["prediction_2_knockout"]["status"]}
    # ---- S3 (R10S3-READKIT, opt-in): one GREEN case (arm read + H - F pairing of one stand-in training-seed pair) and one REFUSAL case (a run stopped at the S2 value) ------------------
    import s3_standin as SS  # noqa: E402
    root = os.path.join(a.scratch, "s3_pair")
    p = SS.build_pair(root)
    sel = S.make_selection(root)
    S.make_f_inf(R, p["h_build"])
    fi = p["h_build"]["f_inf"]
    h_run, f_run = SS.make_s3_run(root, "h", 0), SS.make_s3_run(root, "f", 0)
    o_arm, o_pair, o_bad = (os.path.join(a.out_dir, n) for n in ("s3_green_arm_read", "s3_green_pair_hf", "s3_refusal"))
    rc_arm = R.main(SS.read_argv(p, p["h_build"], o_arm, h_run, sel, fi))
    va = json.load(open(os.path.join(o_arm, "R10_R10S3H_S0_VERDICT.json"), encoding="utf-8"))
    rc_pair = R.main(SS.pair_argv(p, o_pair, h_run, f_run, sel, h_commit=SS.COMMIT_H, f_commit=SS.COMMIT_H))
    vp = json.load(open(os.path.join(o_pair, "R10S3_HF_PAIR_s0.json"), encoding="utf-8"))
    bad_run = SS.make_s3_run(root, "h", 0, name="refusal_stopped_at_the_S2_value", summary_over={"final_step": 24956, "step": 24956})
    rc_bad = R.main(SS.read_argv(p, p["h_build"], o_bad, bad_run, sel, fi))
    s3_ok = bool(rc_arm == 0 and va["outcome"] == "BESIDE-ONLY" and va["presentable"] is False and "NOT A RESULT" in va["WARNING"] and rc_pair == 0 and vp["status"] == "OK"
                 and vp["delta_HF"]["i0"]["separated_above_0_log_and_drive"] and "NOT A RESULT" in vp["WARNING"] and rc_bad == 2 and not os.path.exists(o_bad))
    ok_all &= s3_ok
    rep["s3"] = {"ok": s3_ok, "arm_read": {"rc": rc_arm, "outcome": va["outcome"], "run": va["run"]}, "pair_hf": {"rc": rc_pair, "status": vp["status"], "delta_HF_i0_x100": vp["delta_HF"]["i0"]["delta_x100"]},
                 "refusal_run_stopped_at_the_S2_value": {"rc": rc_bad, "expected_rc": 2}}
    rep["ALL_OK"] = bool(ok_all)
    json.dump(rep, open(os.path.join(a.out_dir, "DRY_RUN_REPORT.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"ALL_OK": rep["ALL_OK"], "scenarios": {k: v["got"] for k, v in rep["scenarios"].items()}}))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
