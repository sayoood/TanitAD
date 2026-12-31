# R10-BEV dose controller (package_v3) -- tests on the Jetson Thor (CPU only), 2026-12-05

Base tree `/home/nvidia/r8ns/nt/launch_tree_e56b7d72e079` copied with `cp -a` (3 copies in `/home/nvidia/r8ns/nt/r10bev_k2dc_test`: `tree_v2` = base + package_v2 overlay (identity reference), `tree_v3` = base + package_v3 overlay, `tree_plain` = base). Runner `tools/run_k2dc_tests_thor.sh` = `run_r10bev_tests_thor.sh`'s list + `test_r10_bev_dose_ctl` + every K2DC / dose / grad-share test file (`grep -l "grad_share|map_dose_ctl|_mdc"` over the tip's `stack/tests`, 19 files, 5 of them already in the earlier list). Whole files, one `nice -n 19` pytest at a time, `OMP/MKL_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=` empty; GPU, locks and all `nt/` run dirs untouched. Evidence class: MEASURED on Thor, logs in `logs_thor_k2dc/`.

## Results (rc, counts) -- FINAL overlay = `logs_ov/`, un-overlaid = `logs_plain/`
| file | overlay (package_v3) | un-overlaid |
|---|---|---|
| labels | rc 0, 9 passed in 1.09s | rc 4, no tests ran in 0.00s |
| r10bevsem | rc 0, 36 passed, 1 warning in 28.26s | rc 4, no tests ran in 0.00s |
| r10bevgate | rc 0, 21 passed in 2.13s | rc 4, no tests ran in 0.00s |
| r10bevdose | rc 0, 49 passed, 1 warning in 132.33s (0:02:12) | rc 4, no tests ran in 0.00s |
| dvb | rc 0, 40 passed in 5.32s | rc 0, 40 passed in 5.54s |
| test_nt_x4c | rc 0, 9 passed, 1 skipped in 0.37s | rc 0, 9 passed, 1 skipped in 0.15s |
| test_v6_effective_weights | rc 0, 40 passed in 47.60s | rc 0, 40 passed in 47.96s |
| test_refcv8_eval_determinism | rc 0, 13 passed, 1 skipped in 18.79s | rc 0, 13 passed, 1 skipped in 18.40s |
| test_refcv8_warm_start | rc 0, 13 passed in 11.68s | rc 0, 13 passed in 11.74s |
| test_refcv8_trainer_pin | rc 0, 58 passed in 2.33s | rc 0, 58 passed in 2.06s |
| test_refcv8_init_from | rc 0, 5 passed in 5.94s | rc 0, 5 passed in 6.01s |
| test_refcv8_ema_guard | rc 0, 69 passed in 15.86s | rc 0, 69 passed in 15.11s |
| test_refcv8_launch_profile | rc 0, 24 passed in 2.15s | rc 0, 24 passed in 1.92s |
| test_refcv7_eval_loader | rc 0, 10 passed in 15.83s | rc 0, 10 passed in 15.83s |
| test_nt_decide | rc 0, 44 passed in 2.21s | rc 0, 44 passed in 1.99s |
| test_launch_gate_refcv8 | rc 0, 59 passed in 5.44s | rc 0, 59 passed in 4.66s |
| test_launch_gate_pinned_split | rc 0, 57 passed in 7.06s | rc 0, 56 passed in 7.30s |
| test_launch_gate | rc 0, 150 passed, 2 skipped in 16.30s | rc 0, 150 passed, 2 skipped in 15.99s |
| test_map_hires_wiring | rc 0, 58 passed in 29.07s | rc 0, 58 passed in 29.16s |
| test_map_only_ft | rc 0, 39 passed, 1 skipped in 16.36s | rc 0, 39 passed, 1 skipped in 16.44s |
| test_map_dose_ctl | rc 0, 88 passed, 1 warning in 97.04s (0:01:37) | rc 0, 88 passed, 1 warning in 96.69s (0:01:36) |
| test_k2dc_replay_builds_controller | rc 0, 7 passed in 8.47s | rc 0, 7 passed in 8.14s |
| test_launch_gate_k2dc_final_gate | rc 0, 15 passed in 0.38s | rc 0, 15 passed in 0.16s |
| test_launch_gate_sharealarm_a | rc 0, 13 passed in 2.12s | rc 0, 13 passed in 1.84s |
| test_r9_e3_make_argv | rc 0, 137 passed in 4.63s | rc 0, 137 passed in 4.35s |
| test_r9_fam1_levers | rc 0, 44 passed, 1 warning in 35.67s | rc 0, 44 passed, 1 warning in 35.33s |
| test_r9_l2sp_grad_provider | rc 0, 9 passed in 8.10s | rc 0, 9 passed in 7.90s |
| test_r9e2_k2dc02_argv | rc 0, 5 passed in 2.08s | rc 0, 5 passed in 1.79s |
| test_r9e2_k2dc02cl_argv | rc 0, 9 passed in 3.11s | rc 0, 9 passed in 2.87s |
| test_r9e2_kit_k2dc02cl | rc 0, 22 passed in 0.36s | rc 0, 22 passed in 0.36s |
| test_r9e2_kit_k2dc02nh | rc 0, 13 passed in 0.22s | rc 0, 13 passed in 0.22s |
| test_r9e2_kit_k2dc02s1 | rc 0, 13 passed in 0.21s | rc 0, 13 passed in 0.20s |
| test_grad_share_layer2 | rc 0, 12 passed, 1 skipped in 32.77s | rc 0, 12 passed, 1 skipped in 32.61s |
| test_refcv8_grad_share | rc 0, 9 passed, 1 warning in 3.17s | rc 0, 9 passed, 1 warning in 3.33s |
| test_refcv8_grad_share_at | rc 0, 12 passed in 1.82s | rc 0, 12 passed in 1.83s |
| test_refcv8_grad_share_fp32 | rc 0, 7 passed in 4.70s | rc 0, 7 passed in 4.63s |
| test_refcv8_grad_share_keep | rc 0, 7 passed in 3.38s | rc 0, 7 passed in 3.56s |
| test_grad_reach_census | rc 0, 5 passed in 2.95s | rc 0, 5 passed in 2.81s |

38 files each. **Overlay: all rc 0.** Un-overlaid: all rc 0 except the four new files, which do not exist there (rc 4, "no tests ran"). Skips (nt_x4c 1, eval_determinism 1, launch_gate 2, map_only_ft 1, grad_share_layer2 1) are identical with and without the overlay. `test_launch_gate_pinned_split` +1 = the `r10bev` profile (as in package_v2). `test_r10_bev_gate` 17 -> 21 (+4: the four dose flags' literal changes refused by name). The registry pin in `test_declared_vs_built` is now 350 (40 pass).

## Classification of the failures seen on the way
(a) pre-existing: **0** (the plain tree has no failure beyond the four absent new files).
(b) NEW with the package, found in the FIRST overlay run (`logs_ov_run1/`: `test_map_dose_ctl` 16 failed / 72 passed, `test_launch_gate_k2dc_final_gate` 1 failed / 14 passed), both caused by the edit's PLACEMENT, not by the controller; fixed in the code, no test touched:
1. `test_map_dose_ctl.py::test_H_MUTANT_deleting_any_hop...` (16): the K2DC test pins the textual adjacency `_ema_ckpt_extra(..), **_mdc.ckpt_extra(model), **_p10_ckpt_extra(model)` in both checkpoint writers; my `**_bdc.ckpt_extra(model)` sat between them. Moved to BEFORE `**_ema_ckpt_extra(...)` (dict keys are disjoint; order is irrelevant).
2. `test_launch_gate_k2dc_final_gate.py::test_job_model_wraps_judge_dvb_in_the_attachment`: pins `with dose_ctl_for_dvb(T, model, args) as _dc_att:` directly followed by the `judge_dvb` call; my combined `with a, b:` broke it. Now nested: the R10-BEV attach is the OUTER `with`, K2DC's wrap and its `judge_dvb` call stay textually unchanged.
(c) test DEFECTS of the new file, fixed in the test (assertions never weakened): four bounds cases missing `--r10-bev-share-every 2` (hit "never fire" first), a case-sensitive regex, a mutant that replaced a line with a wrong-indent `pass`, the mutant rig building the REAL module's controller (so the "controller never updates w_eff" mutant was not exercised until `_rig` took the module under test), `bev_pool` is a real group (the empty-group refusal is tested with an injected empty group).

## New tests (`tests/test_r10_bev_dose_ctl.py`, 49 pass)
* A flags/pin (defaults DISABLED; every incoherent declaration refuses) -- B the maths equals the K2DC controller's (same probe numbers in, same weight/share out, other names) -- E checkpoint + resume incl. the ONE warm-restart exemption -- F G-DVB -- G launch gate (static, smoke argv = exactly one firing, G-LIVE rows, replay count, attach, cost amortization, profile) -- H OFF.
* **C reachability** on the real tiny RefCV3 model, the trainer's own three hops: argv -> `controller_for` -> weight on the term -> `refcv10_bevsem.loss_term` -> the loss. Non-zero update: the firing at row 2 moves `_w_r10_bev_sem` away from 1.0 (the share at the initial weight is NOT the target: asserted non-vacuous); the next loss differs from the old by exactly `(w_new - w_old) x term` (1e-5); the share RE-READ at the new weight equals the target (2e-4); the firing step itself ran at the old weight. **Control: controller off (or on but not yet due) -> `_w_r10_bev_sem` reads EXACTLY 1.0 (`==`) at every step, with SGD steps in between.** The fp32-replay path (`dcbp_fp32_replay`) reads the same share as the plain path.
* **D mutations (in-test):** the module source with the `setattr(model, WEIGHT_ATTR, ...)` line replaced by `pass` -> the reachability check goes RED; with `self.w_eff = float(k)` gone -> RED; every trainer hop deleted from a copy of the trainer source (12 hops + the two checkpoint writers) -> the wiring check goes RED by that hop's name.
* **D mutation (the REAL file on Thor, `logs_thor_k2dc/mut_real.sh`, sha256 before == after):** (i) the line DELETED outright leaves an empty `if` -> the module no longer imports, collection error (RED, but trivially); (ii) the line replaced by `pass` in `tree_v3/stack/tanitad/train/bev_dose_ctl.py` -> `test_C_REACHABILITY...` FAILED (`SystemExit` from hop 2's own desync guard (`bev_dose_ctl.py:194`) at the next reading, because `model._w_r10_bev_sem` never followed `w_eff`); `test_C_a_firing_row...` (reads rows only) still passed, as it must. File restored byte-identical (`RESTORED_IDENTICAL`).

## Flags OFF == package_v2, bit for bit (`tools/k2dc_identity_check.py`, `logs_thor_k2dc/id/`)
Run once in `tree_v2` and once in `tree_v3` (and `tree_v3` twice for the noise floor), CPU, fixed seeds: lever OFF (loss sha256 + the sha256 of every parameter gradient), lever ON at the fixed weight 1.0 with no controller (loss, the BEV term, every gradient), the `grad_share.measure` rows on the K2DC rig (values by `repr`, wall-clock keys excluded), and the `map_dose_ctl` controller loop of `test_map_dose_ctl` (5 steps, fires at rows 2 and 4: weights, `dc_*` rows, loss hashes). **`cmp v2.json v3.json` equal; `v3.json` equals its own repeat.** So with the new flags off the `map_hires` controller, the K7 rows and the whole forward/loss are identical to package_v2. `map_dose_ctl.py` is not in the package (byte-identical to the tip).

## Not run / limits
* `train()` itself was not run (CPU, no data): the trainer wiring is asserted by source needles + mutants and exercised hop-by-hop on the real model; the first run of the full step is G-LIVE on Thor with the new profile (which, for this arm, also needs the label store). The bf16-trunk replay path was exercised with a faked bf16 lever on CPU (no real bf16 forward).
* `git apply --check` of `code/diffs/*.diff` against the tip blobs `483d691d`: ok (5 diffs).
