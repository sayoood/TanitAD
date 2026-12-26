# HANDOFF R10-WPS profile + prereg draft (2026-12-06, A&I build agent)
Export tree: C:/Users/Admin/r10wps_prof (stack/ of b9ed1dce + 3 new/changed files + prereg). Nothing committed or pushed.

## Tests (venv python -I, CUDA_VISIBLE_DEVICES=-1; logs _tools/baseline.log, _tools/after.log)
Set: all test_launch_gate*.py (31 files), test_r10_bev_gate, test_r10_gate, test_r10_wps, test_declared_vs_built, test_r9_e1_bx_arms.
- BEFORE edits: 1115 passed, 3 skipped, 0 failed.
- AFTER: 1138 passed, 3 skipped, 0 failed = 1115 + 22 (new file) + 1 (a parametrized case `test_launch_gate_pinned_split::test_split_flags_are_REFUSED_on_every_other_profile[r10wps]`, auto-added by the new profile). No baseline test id lost or changed outcome.
- Mutations (RED runs, each restored byte-identical): drop md5 pin -> 3 RED (test_RED_a_wrong_labels_md5_is_refused, test_profile_exists_..., test_x4c_profile_is_not_moved...); drop placeholder refusal -> 2 RED (test_RED_pending_calibration_is_refused_by_name_..., test_x4c_..._not_moved); drop R10W-CALIBRATION open item -> 2 RED (test_profile_exists_and_every_open_item_keeps_a_token_from_pass, test_GREEN_a_calibrated_...).
  Note: with the placeholder refusal removed, `required_positive` still refuses PENDING-CALIBRATION (a non-numeric is not > 0) with different wording: a second, redundant guard; the named RED test checks the REFUSED text.

## Checks about existing refusals
- Trainer pin_args (refcv10_wps.py:132) already refuses --r10-bev-sem and --online-pdm-scorer with --r10-wps. The profile adds them (and --r10-dose-terms, which pin_args does NOT refuse) as `forbidden_levers`.
- Grad-share: base pins --grad-share-at 18700,24950 and A1X-C names --grad-share-terms tac_v6,map_hires. r10_wps is in grad_share.TERMS, but a 500-step r10_wps reading needs an argv change beyond the one lever and an override of the pinned --grad-share-at. NOT forced; OPEN QUESTION OQ-1 in PREREG_R10WPS sec. 2.
