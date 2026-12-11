#!/usr/bin/env python3
"""dry_run -- proves every INPUT PATH and the whole reader path resolve, on the dev box CPU, with A1's own banked reads as STAND-INS.

NOT A RESULT. Nothing it prints may be quoted. It exists to answer "will `select` and `read` run end to end on the day the A1X-C CSVs land?".

  1. select: the four "new" snapshots are A1's EMA 1,560 / 6,239 / 9,359 / 12,478 sample CSVs relabelled r8sel_ema{15598,18717,21837,24956}_*;
     the incumbent is A1's real banked EMA-12,478 (so the stand-in 24,956 ties it and the EARLIER step, the incumbent, must win:
     the NO-SAMPLE-GAIN branch on real CSVs, and `read` must REFUSE it).
  2. select again with an illustrative stand-in set where one new snapshot beats the incumbent (A1's CSVs with the per-token PDMS of the best arm
     uniformly shifted is NOT done: the selection is built from the pure function with illustrative means, flagged dry_standin), then
  3. read: A1X-C := A1's own navtest CSVs (so A1X - A1 must read EXACTLY 0.0 [0, 0], a built-in control), A0 and A1 as banked.
Run:  python dry_run.py --a1-results <.../2026-12-02-nt-a1-navtest-read/results> --navtest-inputs <navtest_inputs.json.gz>
        [--a1read-code ..] [--bars8-path ..] [--ci-path ..] --out-dir <dir> --scratch <fresh empty dir (deleted at the end)>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import a1xc_read as R  # noqa: E402
import a1xc_rules as AR  # noqa: E402


def _cp(src_dir, src_label, dst_dir, dst_label):
    os.makedirs(os.path.join(dst_dir, "scores", dst_label), exist_ok=True)
    for ext in (".csv", ".counts.json"):
        shutil.copyfile(os.path.join(src_dir, src_label, src_label + ext), os.path.join(dst_dir, "scores", dst_label, dst_label + ext))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1-results", required=True)
    ap.add_argument("--navtest-inputs", required=True)
    ap.add_argument("--a1read-code", default="")
    ap.add_argument("--bars8-path", default="")
    ap.add_argument("--ci-path", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scratch", required=True)
    a = ap.parse_args(argv)
    sel_src = os.path.join(a.a1_results, "selection_pod", "scores")
    nt = os.path.join(a.a1_results, "x2_pod", "scores")
    if os.path.exists(a.scratch) and os.listdir(a.scratch):
        print("scratch dir must be empty/new", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.scratch, exist_ok=True)
    report = {"NOT_A_RESULT": True, "steps": {}}
    try:
        smp = os.path.join(a.scratch, "sample")
        for new, old in zip(AR.STEPS_X, (1560, 6239, 9359, 12478)):
            for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
                _cp(sel_src, f"r8sel_ema{old}_{arm}", smp, f"r8sel_ema{new}_{arm}")
        out1 = os.path.join(a.out_dir, "SELECTION_A1XC_DRY_tie.json")
        res = R.select(smp, sel_src, a.a1read_code, True, a.bars8_path, a.ci_path, dry_standin=True)
        json.dump(res, open(out1, "w", encoding="utf-8"), indent=1, default=R._jd)
        report["steps"]["select_real_csv_tie"] = {k: res[k] for k in ("status", "chosen_step", "chosen_is_incumbent", "navtest_read", "F_inf", "plateau_holds", "means")}
        assert res["chosen_is_incumbent"] is True and res["chosen_step"] == 12478, "tie must go to the earlier step (the incumbent)"
        # read must refuse the incumbent-wins selection
        base = {"inputs": a.navtest_inputs, "r2": "apply", "dry_standin": True, "selection": out1, "bars8_path": a.bars8_path, "ci_path": a.ci_path}
        for k in ("a1x", "a1", "a0"):
            base[k] = {}
        try:
            R.read({**base, "a1x": {"s0": "x", "s1": "x"}, "a1": {"s0": "x", "s1": "x"}, "a0": {"s0": "x", "s1": "x"}}, a.a1read_code)
            report["steps"]["read_refuses_incumbent_selection"] = "FAIL: read did not refuse"
        except R.A1XCRefusal as e:
            report["steps"]["read_refuses_incumbent_selection"] = f"PASS (refused: {str(e)[:90]})"
        # a selection that beats the incumbent (illustrative numbers, from the pure function)
        ill = AR.select_a1xc({15598: (89.8, 89.7), 18717: (90.1, 90.0), 21837: (90.3, 90.2), 24956: (90.5, 90.4)})
        ill.update({"schema": R.SCHEMA, "status": "OK", "dry_standin": True, "controls": {}, "tier": R.TIER})
        out2 = os.path.join(a.out_dir, "SELECTION_A1XC_DRY_illustrative.json")
        json.dump(ill, open(out2, "w", encoding="utf-8"), indent=1)
        report["steps"]["select_illustrative"] = {k: ill[k] for k in ("chosen_step", "navtest_read", "F_inf", "plateau_gap", "plateau_holds")}
        c = lambda t, arm: os.path.join(nt, f"r8nt_{t}_{arm}", f"r8nt_{t}_{arm}.csv")   # noqa: E731
        pair = lambda t: {"s0": c(t, "R8_LEGAL"), "s1": c(t, "R8_LEGAL_s1")}   # noqa: E731
        spec = {"inputs": a.navtest_inputs, "a1x": pair("a1"), "a1": pair("a1"), "a0": pair("a0"), "selection": out2, "r2": "apply",
                "dry_standin": True, "bars8_path": a.bars8_path, "ci_path": a.ci_path}
        res2 = R.read(spec, a.a1read_code)
        json.dump(res2, open(os.path.join(a.out_dir, "A1XC_VERDICT_DRY_standin.json"), "w", encoding="utf-8"), indent=1, default=R._jd)
        d = res2["paired_A1X_minus_A1_beside_never_deciding"]["per_inference_seed"]["s0"]
        report["steps"]["read_standin"] = {"status": res2["status"], "verdict": res2.get("verdict"), "P_X(stand-in = A1)": res2.get("P_X"),
                                           "A1X_minus_A1_s0_delta": d["delta_x100"], "A1X_minus_A1_s0_log_ci": [d["log_name"]["lo"], d["log_name"]["hi"]],
                                           "controls_checked": {k: v["pass"] for k, v in res2["controls"]["checked"].items()}}
        assert d["delta_x100"] == 0.0 and d["log_name"]["lo"] == 0.0 and d["log_name"]["hi"] == 0.0, "A1X - A1 with A1X := A1 must be exactly 0.0 [0, 0]"
        report["ALL_OK"] = True
    finally:
        shutil.rmtree(a.scratch, ignore_errors=True)
        report["scratch_deleted"] = not os.path.exists(a.scratch)
    json.dump(report, open(os.path.join(a.out_dir, "DRY_RUN_REPORT.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(report, indent=1))
    return 0 if report.get("ALL_OK") else 3


if __name__ == "__main__":
    sys.exit(main())
