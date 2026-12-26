# HANDOFF: refcv9 lever PR in its PR-S form (B1, B2, B3 + tests T1-T8). CPU only, nothing committed or pushed.

Base: mirror tip `7c575187593a26b0877abe9fdf0fd83688685b1c` (FETCH_HEAD of `agent/arch-inf-20260803`). No launch_gate edit. No Thor/GPU.

## Staged files (`stage/stack/...`), each with its BASE blob sha
| file | base blob | note |
|---|---|---|
| `tanitad/refs/refcv9_progress.py` | `9a8a3026756b` | B1a-e; LF |
| `tanitad/refs/refc_v3.py` | `9854c9901186` | B3; LF |
| `scripts/refc_v3_train.py` | `e60fdbefbb12` | B2a-d; **CRLF kept** (14722/14722) |
| `tanitad/refs/refcv9_prog_resume.py` | NEW | B2c warm-restart exemption (clone of `refcv10_wpi_resume`); LF |
| `tests/test_r9_progress_residual.py` | NEW | 39 tests; LF |
| `tests/test_declared_vs_built.py` | `cba8d12025c1` | registry pin 373 -> 376 (+3 levers); CRLF kept |
| `tests/test_lr_schedule_wsd.py` | `db40ca6cb9da` | source-text pin of the `branch_preflight` call updated |
| `tests/test_r9_fam1_levers.py` | `96aca839adb8` | same pin (`good = ...`) |

The last three are pinned-text tests that the new call/flags legitimately move; they failed (1 + 7 + 1) until updated.

## New flags (all default OFF; OFF == tip, T1)
`--r9-prog-joint` (store_true), `--r9-prog-ztac-grad` (float 0.0), `--r9-prog-scalar-only` (store_true, PR-S); `--r9-decision` gains `none`.
PR-S argv minimum: `--r9-progress-head --r9-prog-joint --r9-prog-scalar-only --r9-decision none --w-r9-prog 1.0 --residual-prior ha0_ext_pose --opt dd` (+ E3's own flags). Head = BN(affine=False, 9) -> Linear(9,128) -> GELU -> Linear(128,8): **2,312 params** (z form with decision none: 67,848).
Refusals (each names its flag, `refcv9_progress.pin_args`): scalar-only without joint; scalar-only with ztac-grad != 0; ztac-grad > 0 without joint or outside [0,1]; joint without head / with calib-stage / decision != none / `--w-r9-regime` != 0 / `--r9-decel-tau` / residual-prior != ha0_ext_pose / **`--opt` != dd (my addition: the head's own AdamW group is split out of the dd head group)**. The old calibration-only refusal is unchanged for non-joint use.

## Hop table: argparse -> config -> model -> forward -> loss -> backward (post-edit line numbers)
| hop | where |
|---|---|
| argparse | `refc_v3_train.py:14192/14196/14199` (`g9`) |
| refusals | `refc_v3_train.py:872` `_r9p.pin_args(args)` -> `refcv9_progress.py:337` |
| config | `refc_v3_train.py:874` `config_from_args` -> `refcv9_progress.py:327` (R9Config.joint/ztac_grad/scalar_only) |
| model build | `refc_v3.py:1523-1526` -> `enable_refcv9` `:2134` (n_profiles, scalar_only) |
| forward (TRAINING path reaches it) | `refc_v3.py:2771` `_r9_forward` (unconditional on `self.training`; z_tac optional under PR-S `:2143/2153`) -> `refcv9_progress.py:239` `head_forward` |
| loss | `refc_v3_train.py:7315` `r9_losses` (`refcv9_progress.py:289`, `none` branch: no CE, `r9_l_regime` exactly 0.0) |
| **B2b hop** | `refc_v3_train.py:7320` `elif cfg.refcv9.joint: loss = loss + _l9; extra["r9"] = _l9` |
| optimiser group | `refc_v3_train.py:9523` `split_head_group` (head leaves `head` for last group `r9_prog`, wd 0.1); recipe check accepts it (same file, `assert_optimizer_matches_recipe`) |
| branch exempt | `refc_v3_train.py:10131` `_fam1.branch_exempt(args) | _r9p.branch_exempt(args)` |
| branch resume | `refc_v3_train.py:11500` `refcv9_prog_resume.warm_resume`; EMA extend at the `_ema_resume` block; stamp at `:11878` (`config.json[r9_prog_joint]`, absent when OFF) |
| G-DVB | `refcv9_progress.py:466` `register_dvb_levers` (`r9_prog_joint`, `r9_prog_ztac_grad`, `r9_prog_scalar_only`, `r9_decision` now also checks "no regime head under none") |
| weight gate | `REFC_WEIGHT_GATES["w_r9_prog"]`: head AND (calib OR joint); `w_r9_regime` unchanged |

B3 answer: the training forward DOES reach `_r9_forward` (it is gated on `self.r9_prog is not None`, not on `eval()`); only the re-timing stays eval-only. Proven by T2 through `compute_losses_v3` (head grads non-zero).

## Tests (venv python, `-I -m pytest`, CUDA_VISIBLE_DEVICES=-1, `;` PYTHONPATH, whole files)
Before (tip tree) -> after (staged tree), 19 files: all identical except `test_encoder_lr_multiplier_survives_the_schedule.py` **3 failed, 1 passed on the TIP as well** (pre-existing, untouched), and the three pin edits above (40/46/44 pass after).
Key counts: test_refcv9_progress 31 -> 31; test_r9_pr_v1 11p/8s -> same; test_refcv9_alloc_force 40 -> 40; test_full_model_warm_start_r9 59 -> 59; test_declared_vs_built 40 -> 40; test_built_heads_receive_gradient 12 -> 12; test_lr_schedule_wsd 46 -> 46; test_r9_fam1_levers 44 -> 44; test_r9_train_only 93; test_refcv8_trainer_pin 58; test_v6_effective_weights 40; test_zerograd_trainer_payload 5; test_r9_e1_train_sites 10; test_resume_rng 38; test_p3_wpi_resume 6; test_launch_gate 150p/2s; test_launch_gate_refcv9_full 17; test_launch_gate_r9_wcost 68. New: `test_r9_progress_residual.py` **39 passed**. The full `stack` suite was NOT run.
Not run: `test_refc_v3_train*.py` (none exists by that name).

## RED (mutation) arms, each restored byte-identically (sha256 checked, `restored_ok True`), whole new file run
| mutation (single edit) | result |
|---|---|
| M1 delete the B2b hop in `refc_v3_train.py` (sha d0ae694d... -> restored) | 5 RED: T2 x3, T3, PRS-b |
| M2 delete the scalar-only branch (`d_in = N_SCALARS if scalar_only ...`) in `refcv9_progress.py` (cd074c59...) | 13 RED incl. PRS-a, PRS-count, T2-PRS, T4b, T5, T6, T8 |
| M3 delete the `ztac_grad > 0` branch | RED: T2 lambda=1 control |
| M4 delete `split_head_group` call in `build_optimizer` | RED: T7 resume, T7 recipe check |
| M5 loss sign flip `s_p - d_s - s_h` | RED: T4c |
T3 also re-executes the trainer from source with the hop deleted in memory (no disk change).

## Controls that read EXACT values
`_l9` -> non-head grads: exactly 0.0 / None at lambda_z = 0 (T2 PRS and z-form); lambda_z = 1 reaches `phi_tac` (non-zero). `L_PR` = exactly 0.0 at GT, exactly 0.25 / 0.5 at +0.25 / +0.5 (linear, not a switch). `r9_l_regime` exactly 0.0 under `none`. PR-S `r9_s_target` bit-identical under a z_tac perturbation; changes under the z form.

## Open questions / UNVERIFIED
1. **`train()`'s resume branch (`:11500`) and the EMA extend were not executed end to end** (no full `train()` run here). Covered at unit level (T7: `warm_resume`, `extend_ema_state`, optimiser re-key, preflight); first real exercise is V2's launch. Suggest a 2-step CPU smoke of `train()` from a branch ckpt before Thor.
2. `--opt dd` requirement for joint is my addition (E3 launches `--opt dd`; `adam` has one L2-coupled group so wd 0.1 would be a different object). Confirm.
3. G-DVB `r9_prog_joint` checks cfg + absent calibration marker only; the optimiser-group existence is asserted by the trainer's recipe check, not G-DVB (G-DVB reads the model). BUILD_SPEC's "every source group keeps requires_grad" is not checked (a frozen-by-other-lever model would false-positive).
4. Batch >= 6 rows needed in tests: BN over fewer rows can standardise an identical column to exactly 0 -> a zero grad that reads like unreachable. Real batch 20: no issue.
5. Scalar-only drops `z_tac`: the G1 guard (vision-blind speed) is the prereg's binding guard, not tested here.

## What B4 / T9 needs for PR-S (not built; PI authorisation for a gate edit, prereg 7.5)
- Profile `refcv9-full-pr` = `dict(PROFILES["refcv9-full-d1"], ...)` as FL1; `wsd_branch_rule = dict(_FAM1_BRANCH, optional_delta=PR_FLAGS)` with PR_FLAGS = `--r9-progress-head --r9-prog-joint --r9-prog-scalar-only --r9-decision --w-r9-prog` (+ `--r9-hidden`, `--r9-seed` if named); same source 60,500 / decay 12,780 / steps 73,280.
- `required_values`: `--r9-decision none`, `--w-r9-prog 1.0`, `--r9-hidden 128`, `--r9-prog-ztac-grad` 0.0 (PR-S refuses != 0).
- `lever_attach_needles`: `--r9-prog-joint` -> the B2b line (exact text pinned in `_HOP` of the new test file).
- Classify the three new flags + `--r9-progress-head/--w-r9-prog/--r9-decision` by exact name on this profile only (`_R9W_PF_FLAGS` / R9F refusal stays on every other profile).
- G-LIVE rule `w_r9_prog` gate: `r9_progress_head AND (r9_calib_stage OR r9_prog_joint)`; require `r9_l_prog` finite AND `grad_abs_sum > 0` on the `r9_prog` group. Regression arm: smoke with B2b disabled must FAIL (the M1 mutation here is the template).
- G-DVB rows already registered (T8 regression arms are the template). New trainer flags without G-DVB entry are refused by the gate: all 3 have entries.
- T9 + the ~69 launch_gate tests: pinned fingerprints move with a gate edit; launch_gate tests passed unchanged with the new flags present in the parser (this change did not touch the gate).
- Post-training: `zerograd_gate` must show Adam state for all 4 `r9_prog.*` params (PR-S).

## Deleted temp data (by literal path; this session's own)
`C:/Users/Admin/prs_build/tree`, `tree_tip`, `bt`, `scratch` (sizes logged in the hand-back). Kept: `stage/`, this file.
