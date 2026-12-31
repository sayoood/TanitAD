#!/usr/bin/env python3
"""r10rlv_s3_read.py -- DERIVED 2026-12-23 from stage3/r10rl_s3_read.py (git blob 0bbdce583cce3ac1b99cebf0c893f5a3ae018880) by derive_read_v.py, 9 named, counted edits; the arm is nt-r10rl-veto-s0, update 356.
Source text: r10rl_s3_read.py -- the R10-RL stage-3 (navtest) reader.  PREP, never run on data by its author.  CPU only, dev box.

WHY A WRAPPER.  `r10_read.py read --arm r10rl` is refused today (r10_read.py:517-519 `ARMS.get(arm) or S3.ARMS.get(arm)` is None; :713 argparse `choices`).  The
card's own reader `stack/scripts/r10rl_read.py` has NO navtest mode (its modes are the eight stage-2 dumps + halt + dose; r10rl_read.py:47, :122 print "stage 3 pending").
The SMALLEST pre-data fix that edits no sealed file: register an S3-style arm entry at run time and replace ONLY the S3 tail (`r10_s3.finish_read`), so the whole shared
pairing / controls / CAP / metric-guard body of `r10_read.read` (the estimator R10-H's read used, B 2000, seed 0, log + drive cluster) runs unchanged.

What the tail adds (PREREG_R10RL.md sec. 6, 7):
  * LEVER-PASS = RR.lever_pass(deltas, pairs, F_inf)  [paired CI-lo > 0 at log AND drive, both seeds; mean gain >= max(1.0, 2 x F_inf)]
                 AND metric_guard (none of NC/DAC/TTC/EP separated worse)  AND cap_guard (no CAP slice n >= 50 separated worse)
  * the run check REPLACES r10_s3's --stop-at-step check (an RL run is --steps 1422, no --stop-at-step): halt_status.json halted false, summary.json done and
    final_step == the checkpoint's update, DOSE.json present, zerograd_gate.json PASS.
  * PASS (card sec. 7) = stage-2 OFFLINE-PASS (from --s2-read, stage 2's read.json) AND LEVER-PASS.  Without --s2-read the outcome is NO_VERDICT, never a pass.
  * ARM-STEP MAPPING.  r10_read.read:528-529 refuses arm_step != ctrl_step.  The RL arm has no "step 21,837": it is A1X-C's EMA 21,837 plus 1,422 RL updates.  The caller passes
    --arm-step 21837 --ctrl-step 21837 (the base step both arms descend from) and this tail records rl_update=1422 and CHECKS it against summary.json and the checkpoint name.
Usage (run_read.sh phase `read` builds this):  python -I r10rl_s3_read.py --kit-code <.../2026-12-07-r10-arm-read/code> --rl-update 1422 --s2-read <read.json> -- <r10_read.py read args, WITHOUT --arm/--train-seed>
"""
import hashlib
import json
import os
import sys


def _sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv):
    if "--" not in argv:
        print("usage: r10rl_s3_read.py --kit-code DIR --rl-update N [--s2-read F] -- <r10_read read args>", file=sys.stderr)
        return 2
    i = argv.index("--")
    own, rest = argv[:i], argv[i + 1:]
    kw = {"--kit-code": None, "--rl-update": None, "--s2-read": ""}
    j = 0
    while j < len(own):
        if own[j] not in kw:
            print(f"unknown own argument {own[j]}", file=sys.stderr)
            return 2
        kw[own[j]] = own[j + 1]
        j += 2
    if not kw["--kit-code"] or not kw["--rl-update"]:
        print("--kit-code and --rl-update are required", file=sys.stderr)
        return 2
    rl_update = int(kw["--rl-update"])
    sys.path.insert(0, kw["--kit-code"])
    import r10_read as R          # noqa: E402
    import r10_s3 as S3           # noqa: E402
    RR = R.RR

    S3.ARMS["r10rlv"] = {
        "s3": True, "letter": "r", "run_tmpl": "nt-r10rl-veto-s{seed}", "run": "nt-r10rl-veto-s0", "tag": "rrv",
        "sealed": "PREREG_R10RL_VETO.md sec. 5-6 with PREREG_R10RL.md sec. 6-7 (stage 3: navtest, 12,146 tokens, both inference seeds, A1X-C re-read on the same backend)", "sealed_sha256": None,
        "claim": "H-RL-VETO-1 (the veto-only arm; a lever claim needs the same arm at training seed 1)", "feed": "n/a",
        "expected_moves": ["card sec. 1: the RL-tuned plan generator raises the pick's PDMS over A1X-C on navtest (LEVER-PASS)"],
        "named_next": None, "telemetry": [], "dose": None, "prediction_1": None, "prediction_2": None,
    }

    def _json(p):
        return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None

    def rl_tail(spec, carm, sel, ctx):
        controls, run_dir = ctx["controls"], spec["run_dir"]
        files = {n: os.path.join(run_dir, n) for n in ("halt_status.json", "summary.json", "DOSE.json", "zerograd_gate.json", "metrics.jsonl")}
        miss = [n for n, p in files.items() if not os.path.isfile(p)]
        if miss:
            raise S3.S3Refusal(f"run record missing in {run_dir}: {miss} (a truncated copy reads like a complete one)")
        halt, summ, dose, zg = (_json(files[n]) for n in ("halt_status.json", "summary.json", "DOSE.json", "zerograd_gate.json"))
        controls["rl_run_clean_end"] = {"pass": bool(halt.get("halted") is False), "halt_status": halt}
        controls["rl_run_done_at_the_checkpoint_update"] = {"pass": bool(summ.get("done") is True and int(summ.get("final_step", -1)) == rl_update == int(halt.get("update", -1))),
                                                            "summary_final_step": summ.get("final_step"), "rl_update_arg": rl_update, "halt_update": halt.get("update")}
        controls["rl_zerograd_gate_pass"] = {"pass": bool((summ.get("zerograd_gate") or {}).get("status") == "PASS" and int((summ.get("zerograd_gate") or {}).get("n_untrained", -1)) == 0),
                                             "zerograd_gate": {k: (summ.get("zerograd_gate") or {}).get(k) for k in ("status", "n_registered", "n_trained", "n_untrained")}}
        controls["run_dir_is_this_arms_and_training_seed"] = {"pass": os.path.basename(os.path.normpath(run_dir)) == carm["run"], "run_dir": run_dir, "want": carm["run"]}
        # card sec. 6: LEVER-PASS and its three guards, read on the shared pairing (the same RR functions the S2 arms use)
        lp = RR.lever_pass(ctx["deltas"], ctx["pairs"], ctx["fi"]["F_inf"])
        lever = bool(lp["pass"] and ctx["mg"]["holds"] and ctx["cg"]["holds"])
        s2 = _json(kw["--s2-read"]) if kw["--s2-read"] else None
        s2_out = json.dumps(s2.get("outcome")) if isinstance(s2, dict) else None
        if s2_out is None:
            outcome, why = "NO_VERDICT", "stage 2's read.json (--s2-read) not supplied: PASS = OFFLINE-PASS and LEVER-PASS (card sec. 7); the stage-3 half alone is reported below"
        elif (s2.get("outcome") or {}).get("row") != "OFFLINE-PASS":
            outcome, why = "NO_VERDICT", f"stage 2 outcome {s2_out[:80]} is not OFFLINE-PASS: stage 3 should not have been read (card sec. 6)"
        else:
            outcome, why = ("PASS" if lever else "OFFLINE-PASS, navtest miss"), "card sec. 7 table"
        fam = R.families_block(spec.get("families_dir", ""), spec["arm"])
        failed = [k for k, c in controls.items() if c.get("pass") is False]
        res = {"id": "R10RL_S3_NAVTEST_VERDICT", "arm": "r10rlv", "run": carm["run"], "sealed": carm["sealed"], "tier": R.TIER.replace("backend B_POD (RTX A5000 CUDA roll, pod CPU scorer", "backend Thor (CUDA roll, Thor CPU scorer"),
               "estimator": R.ESTIMATOR, "evidence_class": "MEASURED (artifact paths in `inputs`) for every number",
               "checkpoint": {"base_step_a1xc": int(spec["ctrl_step"]), "rl_update": rl_update, "note": "arm_step==ctrl_step==21837 is the base both arms descend from (see module docstring); the RL ckpt is update 356"},
               "a1xc_selection": {"file": sel["file"], "sha256": sel["sha256"], "chosen_step": sel["chosen_step"]},
               "inputs": {"arm_csv": spec["arm_csv"], "ctrl_csv": spec["ctrl_csv"], "f_inf_file": spec["f_inf_file"], "cap_labels_dir": spec["cap_labels_dir"], "inputs": spec["inputs"],
                          "run_files_sha256": {n: _sha256(p) for n, p in files.items()}, "s2_read": kw["--s2-read"] or None},
               "reads_x100": {"arm": ctx["P_arm"], "a1xc": ctx["P_ctrl"], "delta": ctx["deltas"]}, "paired_all_tokens": {"PDMS": ctx["pairs"], **{m: ctx["by_metric"][m] for m in RR.GUARD_METRICS}},
               "lever_pass": lp, "metric_guard": ctx["mg"], "cap_guard": ctx["cg"], "cap_slices": ctx["capr"], "lever_pass_all_clauses": lever,
               "dose_beside": dose, "stage2_outcome": s2_out, "outcome": outcome, "outcome_note": why,
               "pi_list_every_separated_worse_row": S3.pi_list_rows(ctx["by_metric"], ctx["capr"]), "families": fam, "controls": controls, "failed_controls": failed,
               "claim_status": "one training seed, a quarter epoch: the lever claim waits for the same arm at training seed 1 (veto card sec. 6-7; H-ESTIM-SEED-1)"}
        res["presentable"] = bool(not failed and fam["complete"] and not spec.get("dry_standin"))
        res["status"] = "OK" if not failed else "STOPPED_CONTROL_FAILED"
        if failed:
            res["verdict_withheld_reason"] = "a control did not read its known value: no verdict may be quoted"
        if not fam["complete"]:
            res["incomplete_reason"] = ("four-family report incomplete (CLAUDE.md: PDMS alone is INCOMPLETE). On this bridge STRATEGIC and distance-keeping are UNAVAILABLE "
                                        "(paired_families_navsim.py:96-100); the card's S_DEC / S_GOAL / distance-keeping cells need r10rl_probe.py --family-inputs dumps on navtest: a WORK ITEM")
        return res

    S3.finish_read = rl_tail
    return R.main(["read", "--arm", "r10rlv", "--train-seed", "0"] + rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
