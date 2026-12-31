# ADD188 build note — the two-regressor (gap + ego speed) act-cons target

Card: `F:/TanitAD-scratch/v8proof/next_arms/DRAFT_PREREG_ADD188.md` (DRAFT). Written 2026-12-14 by the design agent. **Nothing below is built and no tree was edited.**

Base tree: `F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184` (the 873-file tree on box 2, unchanged since ADD185). sha256 prefixes read 2026-12-14: trainer `v8f_mini_train.py` f489adc4, `act_cons_vec.py` 98667568, `act_cons_lvl.py` ad076e23. New tree: `tree_a188` = that tree plus the files below (build root `F:/TanitAD-scratch/v8proof/a188/`). Line numbers are tree_a184's.

## 1. Changes

### 1.1 NEW `stack/tanitad/models/act_cons_joint.py`
`act_cons_vec.py` and `act_cons_rh.py` stay sha-equal.
* `PROBE_FORM = "gap_speed_response"`, `EPS_M = 1e-6`.
* `load_joint(probe) -> dict`: re-opens `probe["path"]`, whose sha `ACR.load_probe` has already checked, and returns `beta_g`, `beta_v`, `kappa`. Needed because `ACR.load_probe` (act_cons_rh.py:85) returns only w, b, sha, path and meta. Do not put the vectors in `meta`: `ACR.build_record` copies `meta` into `selfcheck.json`, and a tensor breaks the JSON.
* `check_probe_joint(probe)`: refuse unless `probe_form` matches, b == 0, both vectors are finite, non-zero and of the probe width, and |kappa − |w|| ≤ 1e-5.
* `act_cons_term_joint(model, adapt, batch, d, max_off, probe)`: copy of `act_cons_vec.act_cons_term_vec` up to `dd`, then per read (k, T):
  `tgt = -0.5 * dd[:, None] * T**2 * beta_g + dd[:, None] * T * beta_v`; `r = (rolled[:, k-1] - ref[:, k-1]) - tgt`; `per = sqrt(kappa**2 * (r*r).sum(-1) + EPS_M**2)`.
  Detached logs from the dual matrix `D = pinv([beta_g; beta_v])`: `rg = mean |r @ D_g|` (m), `rv = mean |r @ D_v|` (m/s), `perp = kappa * ‖r − (r@D_g) beta_g − (r@D_v) beta_v‖` (m). Empty valid set: exactly 0.0, no graph.
* `build_record_joint(...)`: `ACR.build_record` plus `target "vector2"`, `beta_g_norm`, `beta_v_norm`, `kappa`, `eps_m`, `probe_form`.

### 1.2 EDIT `stack/tanitad/models/act_cons_lvl.py` (dispatch only)
* `TARGETS = ACV.TARGETS + ("vector2",)`; the default stays `scalar`.
* `check_buildable`: the level-2-only refusal covers `vector2`. `check_probe_target`: `vector2` → `check_probe_joint`. The existing `vector` check keeps refusing the new file, and the reverse.
* `build_record`, `act_cons_term`: `vector2` branches, level 2 only. `check_record`: compare `probe_form` and `eps_m` per target.
* `apply_act_cons`: the `T["total"] = before + w * r["term"]` line and the `ZZACT-CONS-NOT-APPLIEDZZ` guard are shared, unchanged. Add: for `vector2` log `act_cons_rg`, `act_cons_rv`, `act_cons_perp`.

### 1.3 EDIT `stack/scripts/v8f_mini_train.py`
| line | change |
|---|---|
| 152 | none: the `act_cons_target` FLAG_CHECKS entry covers the new choice. No new flag is added |
| 194 | help text only; `choices=ACLV.TARGETS` picks up `vector2` |
| 3347 | `vector2`: record `rg`, `rv`, `perp` |
| 3356 | none: every non-scalar target already goes through `ACLV.apply_act_cons` |
| 3371–3375 | `vector2` branch: the three logs finite, `perp <= term + 1e-6`, the three keys present in `TT` |
| 3455–3459 | none: `check_probe_target` and `build_record` dispatch |
| 3677, 3814–3822 | NEW separate loop block `elif target == "vector2"`, after the vector block so ADD184's mutation tests keep their text: same `draw_offsets`, one `ACLV.apply_act_cons` call, guard `ZZACT-CONS-VEC2-NOT-APPLIEDZZ` if any of the three keys is missing, three new sums |
| 3824 | none: the condition is already `target == scalar` |
| 3912–3914 | `vector2`: summary means of the three logs. The present line reads `par_sum`, which this arm never fills, and would print 0.0 |

### 1.4 NEW probe file `PROBE188_JOINT_RH_s0.pt`
Tool `a188/tools/make_probe188.py` from `next_arms/a188_design/BETAS188_s0.npz` (`bg_joint`, `bv_joint`): schema as `ACR.save_probe`, w = the w of `PROBE180_U2_RH_s0.pt` (sha 03c9abe3), b = 0, extra keys `beta_g`, `beta_v` (float32), `kappa` 12.4087, `meta.probe_form` `gap_speed_response`, `meta.base_sha256` 351bb5f2. The tool refits from the states cache and refuses unless the npz reproduces to 1e-6.

### 1.5 Chain and reads
* Chain: from `a187/code/b2_a187_chain.py` by counted replacements. ⚠️ Its checks at lines 263–267 demand `beta_norm == 1/|w|` and the lever `vector`; both must become the `vector2` forms. `KEY_FILES` gains the two new files. New `expected_tree.json` (875 files). **The parent-tree equality check must pin tree_a184 for the reused controls and tree_a188 for the new arms**, backed by T1.
* Reads: ADD187's kit with the new labels. New bar inputs: `speed` from RESULT_IMAG A4 and READER_CEILING_L2; bar 2b from `restore188.py`; beside: `resp188.py`, `diag188.py`. These three are design scripts, so each needs a test and its banked-skill reproduction check kept as a control.

## 2. Tests (`stack/tests/test_v8f_act_cons_joint.py`; all pass before freeze)

* **T1 identity (decides whether controls can be reused):** tree_a188 against tree_a184, 100 steps, the shapes of `a184/checks/identity184.py` plus the ADD186 vector shape at W 2.51125e-05 and W 0 at seeds 0, 100, 200: max abs state-dict difference **exactly 0.0**. Run the base against itself first as the rig's own noise.
* **T2 reduction:** with beta_v = 0 and beta_g = old β, the term equals `act_cons_term_vec` per pair (rtol 1e-6). This pins the copied rollouts, valid set and offsets.
* **T3 planted world**, predictor patched; reference values in `next_arms/a188_design/PLANTED188.json` at d = 1 m/s²:
  * exact response planted → term ≤ 1e-5 m, `rg` and `rv` ≤ 1e-5;
  * no response planted → term 11.687 m (T 1.2) and 19.313 m (T 2.0), rtol 1e-4;
  * the OLD target's response planted → 12.308 m and 21.026 m, while the old vector term reads ≤ 1e-5 m. This shows the two targets exclude each other;
  * exact response plus e orthogonal to both betas → term = kappa ‖e‖, `rg`, `rv` ≤ 1e-5;
  * d = −1 gives the same four values (sign symmetry).
* **T4 reach:** abs-sum gradient > 0 on `predictors.1`, `macro_encoders.0`, `act_embed`; **exactly 0.0** elsewhere; all-invalid batch exactly 0.0 without a graph.
* **T5 stiffness:** ‖∂per/∂z_off‖ = kappa (rtol 1e-5) for r ≠ 0.
* **T6 refusals:** `vector2` with W 0; at level 1; with the U2 probe; `vector` with the joint probe; b ≠ 0; a zero or wrong-width beta; declared `vector2` against a built `vector` record.
* **T7 mutations, each RED:** (a) drop the beta_v term → T3 exact; (b) flip its sign → T3 exact; (c) use T² for T on the speed part → T3 at T 1.2 (T 2.0 alone catches it too: 4 against 2); (d) use the final read's T for both reads → T3 at T 1.2; (e) delete the total line → `ZZACT-CONS-NOT-APPLIEDZZ`; (f) delete the loop call → `ZZACT-CONS-VEC2-NOT-APPLIEDZZ`; (g) swap beta_g and beta_v in the loader → T3.
* **T8 selfcheck** on the ADD188 argv (synthetic, CPU): built record, levers, G-LIVE PASS, and a train log carrying the three keys with non-zero values. Run it through the trainer's `main()`, not the module.
* Unchanged suites on tree_a188: `test_v8f_act_cons_vec.py` 16, `_lvl.py` 14, `_rh.py` 18. Then the paired G-SUITE against tree_a184, one file at a time: 0 failures only on tree_a188.

## 3. Calibration C-1 (CPU, before freeze; sets the weight)

`a188/tools/rho188.py` from `a184/tools/rho184.py`: RH_s0, 16 seed-0 training batches, `--lr 0`; RMS gradient on `predictors.1` of `vector2` over `vector`, per batch, median and batch-bootstrap interval; also the cosine between the two gradients and the step-0 `rg`, `rv`, `perp`. W2 = W_dose / ρ2, 6 significant figures; gate ρ2 ∈ [0.25, 4]. It needs the training cache and about 5.5 GB of free commit, so it was not run in this design pass.

## 4. Order of work and cost

1. Coordinator answers Q1 and Q2 of the card (Q2 may end this line before any build). 2. Build, T1 to T8. 3. G-SUITE. 4. C-1. 5. Freeze. 6. Ship, smoke, arms. CPU only up to step 5.
