# ADD184 build note — the vector (direction-space) act-cons target

Card: `F:/TanitAD-scratch/v8proof/DRAFT_PREREG_V8F_PROOF_ADD184.md` (DRAFT). Written 2026-12-10 by the design agent; nothing below is built. Line numbers are in the `tree_a180` files as banked under `actcons180/tree_patch/stack/` (trainer sha 6f5b0079…, `act_cons_lvl.py` 6c984a57…) and `actcons_rh/tree_patch/stack/` (`act_cons_rh.py`). Build root proposed: `F:/TanitAD-scratch/v8proof/actcons184/` (tree_patch, checks, tools, calib), mirroring actcons180. ⛔ Never edit `E:/Projects/TanitAD/stack`; the tree is a scratch tree until landed.

## 1. What changes (tree_a184 = tree_a180 + these files)

### 1.1 NEW `stack/tanitad/models/act_cons_vec.py`
* `beta_from_probe(probe) -> Tensor`: β = w / (w·w), float32. `check_probe_vec(probe) -> list`: refuse unless `meta.probe_form == "u_response_direction"` and `b == 0.0`.
* `act_cons_term_vec(model, adapt, batch, d, max_off, probe) -> dict`: a copy of `act_cons_rh.act_cons_term` lines 160–186 (valid set, detached start states, ref / rolled rollouts, `vr`, `dd`), with lines 187–191 replaced by:
  `r = (rolled[:, k-1] - ref[:, k-1]) + 0.5 * dd[:, None] * T**2 * beta[None, :]`; `nb = 1/|β|`; `par = (r @ beta) / (beta·beta)` (= the scalar resid, exactly); `perp2 = (r*r).sum(-1)*nb**2 - par**2` (clamped ≥ 0); `per = sqrt(par**2 + perp2 + EPS**2)`, EPS = 1e-6 m; accumulate `(per * vr).sum()`, and beside (detached) `(par.abs()*vr).sum()` and `(perp2.sqrt()*vr).sum()`. Returns `term`, `n_valid`, `n_rows`, `par`, `perp` (both detached, metres). The `n_valid == 0` branch returns exactly 0.0 with no graph (as ACR line 168–170).
  ⚠️ Copying the rollout block rather than refactoring `act_cons_rh.py` keeps the ADD157 file sha-equal; T2 below pins that the copy computes the same rollouts.
* `build_record_vec(...)`: `ACR.build_record(...)` plus `"target": "vector"`, `"beta_norm": float(1/|w|)`, `"eps_m": 1e-6`.

### 1.2 EDIT `stack/tanitad/models/act_cons_lvl.py` (dispatch; level 2 scalar path untouched)
* `TARGETS = ("scalar", "vector")`, `TARGET_DEFAULT = "scalar"`.
* `act_cons_term` (line 131), `apply_act_cons` (line 139), `build_record` (line 62), `check_record` (line 73), `check_buildable` (line 28): add keyword `target="scalar"` (keyword with default, so every existing positional call and the 14 tests are unchanged). `level == 2 and target == "scalar"` → the ACR call exactly as today. `level == 2 and target == "vector"` → `act_cons_vec`. `level == 1 and target == "vector"` → refused in `check_buildable`.
* `apply_act_cons` vector branch: the same one-line `T["total"] = before + w * r["term"]` and `ZZACT-CONS-NOT-APPLIEDZZ` guard as lines 145–149, plus `T["act_cons_par"]`, `T["act_cons_perp"]` (logged only by the vector branch).
* `check_record` vector: `rec["target"] == "vector"` and `rec["level"] == 2`; scalar: the record has no `target` key or `"scalar"`.
* `check_probe_target(probe, target)`: scalar → `[]`; vector → `act_cons_vec.check_probe_vec`.

### 1.3 EDIT `stack/scripts/v8f_mini_train.py`
| site (tree_a180 line) | change |
|---|---|
| 72–150 `FLAG_CHECKS` (act-cons entries 148–150) | add `"act_cons_target": "data:act_cons"`. Without it the gate refuses the flag (test_g11 pattern). |
| 188–191 argparse | `--act-cons-target {scalar,vector}` default `scalar`, help citing PREREG_V8F_PROOF_ADD184. |
| 1676–1684 `bad_act_cons`, W 0 branch | refuse `act_cons_target != "scalar"` with W 0 ("declared and does nothing"). |
| 1686 | `ACLV.check_buildable(cfg, model, level, target=a.act_cons_target)` (level 1 + vector refused). |
| 1694 | `ACLV.check_record(rec, cfg, level, target=a.act_cons_target)`. |
| 3441 (probe load) | add `+ ACLV.check_probe_target(probe_ac, a.act_cons_target)`. |
| 3445 | `ACLV.build_record(..., level, target=a.act_cons_target)`. |
| 3311–3367 `act_cons_probe` (G-LIVE) | 3332 and 3356: pass `target=`. 3347: route to `ACR.apply_act_cons` only when `level == 2 and target == "scalar"`; else `ACLV.apply_act_cons(..., target=...)`. Add for vector: assert `rec["par"] <= rec["term"] + 1e-6` (decomposition) and `act_cons_perp` key present. |
| 3790 / 3798 loop conditions | 3798 becomes `ac_on and level == 2 and target == "scalar"` (ACR line 3800 unchanged); 3790 becomes `ac_on and not (level == 2 and target == "scalar")` with `target=` passed at 3792. For vector add a guard: `"act_cons_perp" not in T` → `SystemExit("ZZACT-CONS-VEC-NOT-APPLIEDZZ …")`; accumulate `ac_tot["par_sum"]`, `ac_tot["perp_sum"]` and write both into `train_log.jsonl` at each log step (vector runs only). |
| 3595–3599 `levers` | `levers["act_cons_target"] = info["act_cons"]["target"]` only when vector (scalar arms keep the ADD157 key set, as 3598 does for level). |

### 1.4 NEW `stack/tests/test_v8f_act_cons_vec.py` (the reachability proof; every test must pass before freeze)
* **T1 identity at the default** (extends `actcons180/checks/identity180.py`): tree_a184 vs tree_a180 trainer, synthetic world, 100 steps, shapes M2b / M2b W 0.1 level 2 / M2b R1 / M1 **and** the ADD182 shape (level 2, scalar, U2-format probe, W 5.55723e-06): max abs state-dict difference **exactly 0.0** in all five. Also: a W 0 run at `--seed 100` on tree_a184 vs tree_a180 = 0.0 (the seed-100 pair's tree control, card section 8).
* **T2 projector identity:** on a real-shaped synthetic batch, `par` of `act_cons_term_vec` equals `ACR.act_cons_term(...)["term"]` per pair (rtol 1e-6) — proves the copied rollouts, valid set and offsets are ACR's; and vector term ≥ scalar term.
* **T3 analytic planted world:** predictor patched so z_off − z_ref = −0.5 d T² β exactly → vector term ≤ 1e-6 m and scalar ≤ 1e-6 m; add a planted e ⊥ β → vector term = ‖e‖ / |β| (rtol 1e-5), scalar ≤ 1e-6 m (the scalar form is blind to e; the vector form is not).
* **T4 reach + exact zeros:** vector term abs-sum gradient > 0 on `predictors.1`, `macro_encoders.0`, `act_embed`; **exactly 0.0** on every other parameter; all-invalid batch → term exactly 0.0 and `requires_grad` False.
* **T5 per-pair stiffness:** ∂per / ∂z_off has norm |w| (rtol 1e-5) for a pair with r ≠ 0, as the scalar form (card section 2 property 2).
* **T6 G-DVB refusals:** vector with W 0; vector at level 1; vector with `PROBE179_RH_s0`-format probe (no `probe_form`) or b ≠ 0; declared vector vs built scalar record; `FLAG_CHECKS` without `act_cons_target` → "flags without a declared-vs-built entry".
* **T7 mutations, each must go RED (the `_mutated_module` pattern of test_v8f_act_cons_lvl.py:201):** (a) delete the `perp2` addend in `per` → T3's ⊥ check RED; (b) delete the vector total line → `ZZACT-CONS-NOT-APPLIEDZZ`; (c) flip the sign of the `0.5 * dd * T**2 * beta` term → T3 planted zero RED; (d) route vector to the ACR call in the loop (mutate the 3798 condition back) → `ZZACT-CONS-VEC-NOT-APPLIEDZZ`.
* **T8 selfcheck on the ADD184 argv** (synthetic, CPU): built record target vector, `beta_norm` = 1/|w|, `levers.act_cons_target` vector, G-LIVE PASS; the U2D30 argv on tree_a184: no `act_cons_target` lever key.
* Unchanged suites on tree_a184: `test_v8f_act_cons_lvl.py` 14 pass, `test_v8f_act_cons_rh.py` 18 pass (counts MEASURED on tree_a180, ADD180 card section 6).

## 2. Calibration C-1 (dev-box CPU, before freeze; decides W_V)
Tool `actcons184/tools/rho184.py`: load RH_s0 (sha 351bb5f2…), the training loader as the trainer builds it (seed 0), 16 batches; per batch offsets `ACR.draw_offsets(0, step, B, 1.5)`; backward of the scalar term and of the vector term separately (unweighted, model.zero_grad between); RMS of `predictors.1` grads → ratio. Output `actcons184/calib/RHO184_s0.json`: per-batch ρ, median, batch-bootstrap 95 % interval, and the step-0 split mean(par), mean(perp) of the vector term. W_V = 5.55723e-06 / median ρ, 6 significant figures. Gate: ρ ∈ [0.25, 4] else back to the coordinator. Use the venv python by path (`python3` on the dev box is the Store stub), `-I` with the tool folder on `sys.path`; ⚠️ dev-box commit-limit gate ≥ 5.5 GB before running.

## 3. Chain, gate, reads (derived, no new instrument)
* `next_arms/make_a184.py` → `a184_chain.py` from `a182b_chain.py` by counted replacements: arms (V2T_s0, V2Tb_s0), argv tokens (`--act-cons-target vector`, `--w-act-cons W_V`, `--seed 100` for V2Tb), tree a180 → a184 (merged expected tree checked before every step), budget = the PI's line. `test_a184_chain.py`: render equals `dry_add184`; the argv-diff card controls of card section 6; budget case smoke 474 + 2 × 960 ≤ line.
* New tree ⇒ new G-SUITE (v8f suite on tree_a184 against `anticopy/ADD157_pre_existing.txt`, each new failure re-run alone) and a launch_gate PASS token per arm bound to commit, argv sha256 and data-manifest sha256s. Re-judge any refused check on a scratch tree before landing.
* Reads: `ac_reads_driver_a181.py` derivation for two arms (pseudo seeds 9040, 9041); `reader_ceiling_a180.py --level 2` on V2T_s0, V2Tb_s0 and C0R0b_s0 (its L2 c* is not banked); `own_probe_read180.py` with `PROBE180_U2_RH_s0.pt`; `adam_sat182.py` extended to the pairs (V2T_s0, C0R0_s0) and (V2Tb_s0, C0R0b_s0 if its optimizer state is banked); family read `read_acfam_a182.py` derivation with the second pair V2Tb_s0 − C0R0b_s0 and the card-level replicated-cost rule; assembler writes the card names of section 5.

## 4. Manifest of this design pass
* `F:/TanitAD-scratch/v8proof/DRAFT_PREREG_V8F_PROOF_ADD184.md` (new, scratch, unstaged)
* `F:/TanitAD-scratch/v8proof/next_arms/ADD184_BUILD_NOTE.md` (this file, scratch, unstaged)
* No other file written; no deletion.
