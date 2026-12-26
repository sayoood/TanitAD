# BUILD_SPEC: refcv9 trained progress residual (lever PR)

DRAFT, 2026-12-05. Companion to `PREREG_R9_PROGRESS_RESIDUAL.md`, section 1 (its parametrisation is binding here).
Source facts are from mirror tip `ee797111`. **Nothing is built.**

## 0. What the existing machinery covers, and what it does not

| need | existing | covers it? |
|---|---|---|
| the prior `P` and its arc | `kinematic_prior.py` `ha0_ext_pose` + `OUT_KEYS` (`:233`: `residual_prior_ctrl`, `_v`, `_path`), exported by every E3 forward; `r9p.arc_at_slots` (`refcv9_progress.py:111`) | **YES.** No new prior code. E3 already trains with `--residual-prior ha0_ext_pose` (MEASURED, argv). |
| t0 scalars (v0, a0, ω0, ceiling) | `r9p.ego_t0`, `r9p.admissible_scalars` (`:129-157`), yaw rate from the pose track | **YES** |
| head body | `R9ProgressHead` (`:160-185`), forked-RNG build in `enable_refcv9` (`refc_v3.py:2111-2134`) | **PARTLY.** It always builds a 3-way regime head and 3 profiles; PR needs 1 profile and no regime. |
| re-timing of the SELECTED path before the cap | `refc_v3._r9_forward` (`:2136-2155`), called at `:2765-2768`, before `plan_vmax_clamp` (`:2769`) | **YES** in eval. ⚠️ Whether the TRAINING forward reaches this E9 block is UNVERIFIED: the calibration stage runs the inference path (`apply_calib_freeze` record: "forward_mode eval"). B3 below. |
| progress loss | `r9_losses` (`:248-272`): `w_prog`·L1 + `w_regime`·CE, profile teacher-forced on the GT regime | **PARTLY.** PR needs the decision-free form. |
| loss reaches `backward()` | `refc_v3_train.py:7260-7268`: `_l9` is computed, and **`loss = _l9` only if `calib_stage_active`**. Otherwise `_l9` is logged and DROPPED. | **NO.** As built, a joint head would get zero gradient, the "built, tested, unreachable" class. B2a below. |
| joint training allowed | `pin_args` (`refcv9_progress.py:286-306`) REFUSES `--r9-progress-head` without `--r9-calib-stage` | **NO.** B1c below. |
| z_tac gradient | `head_forward` hard-codes `z_tac.detach()` (`:216`) | **NO** (for λ_z = 1). B1b below. |
| branch resume with NEW params | `lr_schedule.branch_preflight` + `fam1_levers.branch_exempt` (`fam1_levers.py:88-99`), a template for exempt flags only. FL1 / FL2 add NO parameters. | **NO.** The source `ckpt.pt` has no `r9_prog.*` model, optimizer or EMA entries. B2c below. |
| launch-gate profile | `refcv9-full-fl1/fl2` (`launch_gate.py:2136-2170`) is the template. R9-PF flags are refused on the full family (`_R9W_PF_FLAGS`, `:1531`; doc `:1972`). G-LIVE rules `w_r9_prog` / `w_r9_regime` require the calibration stage (`:5589-5592`). | **NO.** B4 below. |
| V0 / V1 re-timing on dumps | `retime_stage.py` (numpy port; S2/S6 grid caveat `:29-36`), `r9e3_h2cn9.py` rows / fit / apply (gather is a stub, rc 5; `H2CN_TRACE` §6) | **PARTLY.** B5 below. |

## 1. Code changes (each flag DEFAULT disables it; the V2 argv must NAME every one)

### B1 `stack/tanitad/refs/refcv9_progress.py`
* **B1a decision `none`.**
  * `DECISIONS = ("regime", "trunk_lon", "none")`.
  * `R9ProgressHead(d_lat, n_slots, hidden, n_profiles)`: with `none`, `n_profiles = 1` and NO `regime` Linear, giving 67,848 params at (512, 8, 128).
  * `head_forward`: `d_s = profiles[:, 0]`; `r9_decision = -1`; `r9_regime_logits` absent.
  * `r9_losses`: with `none`, `total = w_prog · l_prog` and the CE term is not formed (`r9_l_regime` = 0.0 exactly, logged).
* **B1b `R9Config.ztac_grad: float = 0.0`.**
  * 0.0 → `z_tac.detach()`. This is the TODAY path, bit-identical.
  * > 0 → `grad_scale(z_tac, λ)`: identity forward, backward × λ.
  * Scalars and `s_prior` are always detached.
* **B1c `R9Config.joint: bool = False`. `pin_args` refusals, each naming its flag:**
  * `--r9-prog-joint` without `--r9-progress-head`;
  * `--r9-prog-joint` with `--r9-calib-stage`;
  * `--r9-prog-joint` with `--r9-decision` ≠ `none` (the LH lesson: no hard decision in the joint form);
  * `--r9-prog-joint` with `--w-r9-regime` ≠ 0;
  * `--r9-prog-ztac-grad` > 0 without `--r9-prog-joint`, or outside [0, 1];
  * `--r9-prog-joint` with `--residual-prior` ≠ `ha0_ext_pose` (this lever's prior is the floor's).
  * The existing calibration-only refusal stays for every NON-joint use.
* **B1d constants:** `JOINT_HEAD_WD = 0.1`, `JOINT_HEAD_LR_MULT = 1.0` (prereg §1). These are module constants, not flags, so no new tunable exists.
* **B1e `register_dvb_levers`:** add `r9_prog_joint` (built: `cfg.refcv9.joint` == argv, and when on, `_tanitad_r9_calib` is ABSENT, i.e. nothing frozen) and `r9_prog_ztac_grad` (`_near`, `cfg.refcv9.ztac_grad`). `r9_decision` already registers and picks up `none`.

### B2 `stack/scripts/refc_v3_train.py`
* **B2a argparse** (group `g9`, `:14029-14059`):
  * `--r9-prog-joint` (store_true, default False);
  * `--r9-prog-ztac-grad` (float, default 0.0);
  * `--r9-decision` gains `none` via `_r9p.DECISIONS`.
  * `config_from_args` carries both new fields.
* **B2b the loss hop (`:7260-7268`).** Add `elif cfg.refcv9.joint: loss = loss + _l9`, with `extra["r9"] = _l9` attached, as the r8 / r10 terms do. `w_prog` is already inside `_l9`. ⛔ **This single line is the reachability fix.** Mutation T3 deletes it.
* **B2c branch resume with a new module** (the resume path that `lr_schedule.stage_branch` feeds; `:10066`, `:11358`):
  * model `load_state_dict(strict=False)`, then **REFUSE** unless `missing` == exactly the head's `r9_prog.*` keys and `unexpected` == ∅;
  * optimizer: load the source state for the source's groups, then `add_param_group({"params": head, "lr": base_lr·mult, "weight_decay": JOINT_HEAD_WD, "name": "r9_prog"})`, with the WSD multiplier applied to it like every other group;
  * EMA: insert the head's init tensors into the shadow at branch start;
  * stamp `config.json[r9_prog_joint] = {ztac_grad, n_params, init_sha256}`.
* **B2d `branch_exempt`:** a `refcv9_progress.branch_exempt(args)` mirroring `fam1_levers.branch_exempt`. When joint is ON, the exempt set is {`r9_progress_head`, `r9_prog_joint`, `r9_prog_ztac_grad`, `w_r9_prog`, `r9_decision`, `r9_hidden`, `r9_seed`}; OFF → ∅. Union it at `:10066` with `_fam1.branch_exempt(args)`.

### B3 `stack/tanitad/refs/refc_v3.py`
* `enable_refcv9` passes `n_profiles`.
* **Verify by test (T2) that the training forward reaches `_r9_forward`.** If the E9 block is eval-only, emit the head outputs on the training path from `cache["z_tac"]`, the scalars and `out["residual_prior_path"]` (the head needs no selected path in training). The re-timing stays `eval()`-only.

### B4 `stack/scripts/launch_gate.py` (⚠️ a gate edit: PI authorisation, prereg §7.5)
* **Profile `refcv9-full-pr`** = `dict(PROFILES["refcv9-full-d1"], ...)`, as FL1, with:
  * `wsd_branch_rule = dict(_FAM1_BRANCH, optional_delta=PR_FLAGS)` (same source 60,500, decay 12,780, steps 73,280, `src_sha256_file="SHA256"`);
  * `required_values` = {`--steps` 73280, `--wsd-branch-decay` 12780, `--r9-decision` none, `--w-r9-prog` 1.0, `--r9-hidden` 128, `--r9-prog-ztac-grad` ∈ {0.0, 1.0} as the V1 rule wrote it into the sealed arm record};
  * `lever_attach_needles`: `--r9-prog-joint` → the B2b line;
  * the `_R9W_PF_FLAGS` / R9F refusal classified by EXACT name on this profile only. Every other profile still refuses R9-PF flags (fail closed).
* **G-LIVE rule `w_r9_prog`:** gate = `r9_progress_head AND (r9_calib_stage OR r9_prog_joint)`; terms (`r9_l_prog`,) finite. ⭐ The real-data smoke also requires `grad_abs_sum > 0` on the `r9_prog` group.
* **Deliberate-regression arm:** the same smoke with B2b disabled must FAIL G-LIVE.

### B5 V0 / V1 tools (CPU; new files under `stack/ops/r9e3_read/`)
* **`r9_pr_v0.py`:** loads dumps with `r9_e3_w12.load_dump`; re-times `plan_full_nav_true` with the torch-CPU `r9p.retime` / `monotone_progress`; sub-samples to S2 / S6; writes staged dumps the SEALED readers consume.
  * Arms V0-A..E.
  * The identity controls of prereg §5 V0 refuse with rc 2.
  * The V0-E cross-fit uses `l1_fit_score.h2n_fit` with episode-grouped folds.
  * ⛔ No definition is re-implemented: FD / MD come from `window_indicators`, and W5 / FAM-1 from the egofloor / families tools.
* **V1:** extends `r9e3_h2cn9.py`, whose `rows` / `fit` already wrap refcv8's loaders.
  * A `--target 8knot` single surface.
  * A `--rows train300` source.
  * The TS-D / TS-S / CF-D / K-DER fits.
  * The O2-signature R² table.
  * `gather` (a stub today) must be built for `apply`.

## 2. G-DVB entries (argv lever ↔ built value)

| flag | default | G-DVB check | deliberate-regression arm (must FAIL) |
|---|---|---|---|
| `--r9-progress-head` | off | `model.r9_prog is not None` (exists) | declared on, head not built |
| `--r9-prog-joint` | off | `cfg.refcv9.joint` == argv; when on: no calibration marker, the `r9_prog` optimizer group exists, and every source group keeps `requires_grad` | joint declared, calibration freeze applied |
| `--r9-prog-ztac-grad` | 0.0 | `_near(cfg.refcv9.ztac_grad)` | argv 1.0, built 0.0 |
| `--r9-decision` | regime | `cfg.refcv9.decision`; with `none`: `not hasattr(r9_prog, "regime")` | `none` declared, regime head built |
| `--w-r9-prog` | 0.0 | `_near(cfg.refcv9.w_prog)` (exists) | argv 1.0, built 0.0 |
| `--r9-hidden`, `--r9-seed` | 128, 20261026 | exist | unchanged |

## 3. Tests: `stack/tests/test_r9_progress_residual.py` (run the WHOLE file, not `-k`)

| id | test | control that must read a known value | mutation that must go RED |
|---|---|---|---|
| T1 | **OFF bit-identity:** every new flag at default ⇒ state_dict keys, forward outputs and loss on a synthetic batch identical to the tip build | comparator RED when joint is on (keys differ) | — |
| T2 | **Gradient reach (λ_z = 0):** one training step. Every `r9_prog.*` param has a non-zero grad. `torch.autograd.grad(_l9, non_head_params, allow_unused=True)` gives every entry None or EXACTLY 0.0. **λ_z = 1:** `phi_tac` params receive a non-zero grad from `_l9` alone. | the exact-zero control (λ_z = 0, non-head) | λ_z = 1 must make the non-head control non-zero |
| T3 | **Mutation of the hop:** monkeypatch the trainer's loss assembly without B2b | — | T2's head-gradient check must read 0 / None: RED |
| T4 | **Analytic identities:** (a) `retime(path, arc_at_slots(path)) == path` (≤ 1e-6 m); (b) with the profile weight and bias zeroed, `r9_s_target == monotone_progress(s_P)`, and on a selected path equal to `P` the plan equals `P`; (c) `L_PR` with `Δs = s_GT − s_P` is exactly 0.0, and with `Δs + c` (no clipping) it is `|c|`, so the loss is a partial, linear measure and not a switch | (c) exact 0.0 | (c) a sign flip in the loss → non-zero |
| T5 | **Lateral untouched (L-4):** eval forward PR on vs off, same seed: `sel_idx` equal; max distance of the emitted points to the selected polyline or its end ray ≤ 1e-5 m | PR off: distance 0 | re-time with an un-detached / perturbed path → RED |
| T6 | **Leaks (L-1..L-3):** perturb `traj_tgt`, future poses (≥ n_past) and the lon logits in an eval forward ⇒ `r9_s_target` and `traj` bit-identical | a perturbation of the OBSERVED window must change them | feed `traj_tgt` into the scalars → RED |
| T7 | **Branch resume:** a source state without `r9_prog.*` loads; one extra missing key → refused; the optimizer gains exactly one group; the EMA holds the head; `branch_preflight` admits the PR delta only with joint on | — | joint off + PR flags in the delta → refused |
| T8 | **G-DVB** rows of section 2, each with its regression arm | — | each listed |
| T9 | **Gate profile:** `refcv9-full-pr` refuses any non-PR delta and `--r9-calib-stage`; other profiles still refuse `--r9-progress-head`; the G-LIVE regression arm (B2b off) FAILS | — | — |
| T10 | **V0 tool:** the identity controls refuse on a synthetic dump whose `os` ≠ `plan_full` sub-sample; V0-A reproduces a banked `w12` row exactly | exact equality | — |

* **Suite:** `cd stack && pytest -q` green before landing.
* **Pinned profile fingerprints move with a launch-gate edit:** run all ~69 launch_gate tests (memory note).
* **Post-training gate (V2):** `zerograd_gate` on the branch checkpoint shows Adam state for every `r9_prog.*` parameter. A head with no state never trained.

## 4. Cost of the build (ESTIMATED)

* B1–B3 and T1–T8: about one Sonnet build session.
* B4 + T9: a second session, after the PI authorises the gate edit.
* B5: one session.
* CPU only; the dev-box suite inside the usual limits; < 1 GB per python job.
