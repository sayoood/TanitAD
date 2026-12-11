# HANDOFF A184 build (2026-12-10) -- zero pod GPU; nothing staged, committed or pushed; draft card and tree_a180 untouched

Everything under `F:/TanitAD-scratch/v8proof/a184/`; shas (first 16): `SHA_A184.txt`; deletions: `DELETIONS.log` (own pytest/identity run dirs 1.8 GB, pycache, pod `calib/work` 83 MB).

## What exists
* **tree_a184** (dev `tree_a184`, pod `/workspace/v8proof/a184/tree_a184`) = pod tree_a180 (pulled, 871 pinned files verified, kept as `tree_a180_ref`, 469 MB: delete when landed) + trainer f489adc4, `act_cons_lvl.py` ad076e23 (dispatch `target=`, default scalar), NEW `act_cons_vec.py` 98667568, NEW `test_v8f_act_cons_vec.py` 9a396de1. Diffs: `TRAINER_DIFF_A184.diff`, `LVL_DIFF_A184.diff`. `code/expected_tree.json` = 873 files, verified on dev and on the pod (pod tree bad: []).
* Level-1 mutation lines of the existing tests are byte-identical (the vector loop block is separate, the scalar loop condition gained `and target == scalar` only).
* **Tests (dev CPU, OMP 2):** `test_v8f_act_cons_vec.py` 16 pass; existing whole files on the new tree: `test_v8f_act_cons_lvl.py` 14 + `test_v8f_act_cons_rh.py` 18 pass; chain `test_a184_chain.py` 10 pass; reads `test_card_a184.py` 5 + `test_reads_a184.py` 3 pass.
* **Identity at default scalar (T1):** `checks/identity184.json`: six shapes (M2b, M2b W0.1 L2, M2b R1, M1, ADD182 shape, W0 seed 100), 3 fresh processes each (tree_a180 twice = the rig's cross-process noise, tree_a184 once): noise **exactly 0.0**, tree difference **exactly 0.0** in all six (not the ~1e-6 noise ADD183 saw on tree_b2).
* **Red arms checked:** orth addend deleted (T7a), planted-zero sign flipped (T7c), vector total line deleted -> ZZACT-CONS-NOT-APPLIEDZZ (T7b), loop vector call deleted -> ZZACT-CONS-VEC-NOT-APPLIEDZZ (T7d), scalar loop condition mutated back (vector arm double-applied; read by train-log `act_cons > act_cons_par`) (T7e, NOT a guard in the trainer), split keys dropped (T7f); G-DVB: W 0, level 1, no probe_form / forward_ridge / b != 0, declared vector vs built scalar (and reverse), FLAG_CHECKS without the entry; chain: 60+ broken selfcheck records, W equality, W rule/placeholder refusals, argv-diff controls, budget.
* Reach (T4): vector term abs-grad > 0 on predictors.1 / macro_encoders.0 / act_embed, exactly 0.0 elsewhere, all-invalid term exactly 0.0 no graph. Planted world (T3): zero planted -> vector and scalar <= 1e-5; planted orthogonal e -> vector = closed form (rtol 1e-4), scalar blind; stiffness (T5): per-read gradient norm |w|/2 for both forms.

## rho (C-1) -- `calib/RHO_A184.json` (sha c7595b26, pod copy equal)
Method: trainer `main()` on the pod CPU (CUDA hidden, nice 10, 2 threads, `a184/` only) with the U2D30_s0 argv + `--act-cons-target vector --device cpu --steps 16 --lr 0` (model stays RH_s0 sha 351bb5f2; the real-data vector G-LIVE ran and passed); `ACLV.apply_act_cons` wrapped to take both terms' unweighted gradients on `predictors.1` (496,384 params) by `autograd.grad` on the same batch/offsets, steps 0..15.
**median rho 1.1499, batch-bootstrap 95 % [1.008, 1.320]** (n 16, per-batch 0.71 to 1.61, in the gate [0.25, 4]); step-0 means: par 8.25 m, perp 11.08 m (the orthogonal part is larger than the along-beta part), grad cosine 0.58. **W_V = 5.55723e-06 / 1.14988 = 4.8329e-06** (rule rho). Tool `tools/rho184.py` ba9b9b03.

## Chain / ship
`code/a184_chain.py` (from a182b by `make_a184.py`, counted replacements), arms V2T_s0 (seed 0) then V2Tb_s0 (seed 100), `--selftest`, `--dry DEST SRC_ARGV`. `PROBES_ADD184.json` carries `@@FILL` W placeholders; chain REFUSES to render/run with them (also unequal W, a W not given by the rule, rho outside the gate). BUDGET_S = 2600 is the draft's placeholder. `PRESHIP=1 ship184.sh` already run: 5 files sha-equal on the pod, selftest ok, tree = expected, W refused (as designed).

## Freeze / launch steps
1. Decide Q3 (rule `rho`: 4.8329e-06, or `u2d30_exact`: 5.55723e-06, effective dose x1.15 of U2D30) and set the PI's GPU line in `make_a184.py` (`BUDGET_S`), re-run it.
2. `cd a184/code; python -I freeze_w184.py --rho ../calib/RHO_A184.json --rule rho` (fills PROBES_ADD184.json, copies RHO_A184.json, writes `dry/`, checks argv-diff controls); `pytest test_a184_chain.py`.
3. Freeze the card; `bash ship184.sh <frozen card>` (ZZ SHIP184 OK); re-grep seeds 9040/9041.
4. Still to do before launch (not done here): G-SUITE of the v8f suite on tree_a184 against `ADD157_pre_existing.txt`; launch_gate PASS token per arm if the supervisor needs it (a182b used selfcheck PASS binding instead); chain launch under the pod GPU lock; reads (below).

## Reads (`reads/`, derived from the a182 files by `make_reads_a184.py`; copy targets as the a182 originals: next_arms/, anticopy/read2/, anticopy/b2fam/, anticopy/b2/read/)
Names V2T/V2Tb, pairs V2T-C0R0 and V2Tb-C0R0b (each against its own-seed control), floor pair beside, pseudo seeds 9040/9041, reused ceilings for C0R0_s0 and C0R0b_s0 (its L2 c* computed; L1 k10 check 0.153 is NOT wired), `adam_sat184.py` with the card's mechanism prediction (own-seed control, implied coefficient band), `card_a184.py` = per-arm and card-level names, replicated-cost rule, co-movement, orth-fall (pure, tested). **NOT built: `assemble_a184.py`** (I/O + controls port of assemble_a182: build/run/reader/ceiling/W-equality controls, A3/A4 bar extraction per arm with ref = own-seed control, dose-curve/own-probe sections); `run_assemble_a184.sh` calls it. Box-2 scripts are renamed copies, not run.

## Decisions the draft did not fix (mine; overrule freely)
1. Orthogonal part via explicit `r - par*beta` (no subtraction clamp); EPS 1e-6 m as drafted (Q2).
2. The loop's vector branch is a separate block (keeps the existing mutation tests byte-identical); scalar double-apply is caught only by a test.
3. beta_norm check uses |w| = 12.408699989318848 (measured from the probe file) in the chain.
4. Table has no row for "slope lower bound <= 0, s >= 0": `UNCLASSIFIED`; a floor cell not read counts as OUTSIDE the floor; names share one prefix `ACTCONS-V2-` for per-arm and card level.
5. Mechanism prediction uses W_V x rho (card: 1.04), not W_V alone.
6. Draft problem: section 6 says A4/G-LIVE first logged step carries both keys; they are logged every step from `T` (also `act_cons_par` of the summary means added).

## Addendum 2026-12-10 (assembler + G-SUITE)
* `reads/assemble_a184.py` BUILT (from assemble_a182; a180 helpers imported; `card_a184.py` loaded from its own dir, so copy BOTH to anticopy/read2/ for run_assemble_a184.sh). Own-seed pairs, replicated-cost rule, unread floor cell = outside, C0R0b_s0 L2 ceiling control (L1 k10 0.153 beside, not read), W = rho rule (4.8329e-06, checked against RHO json/PROBES), vector-target run controls, W-equality, argv-diff (decides only when RUN_RECORD carries argv), mechanism/orth-fall/co-movement beside. A bar-3-undecided family read gives PENDING, never CARRY.
* `card_a184.py` edited: lower bound <= 0 (no other row) -> `FAIL-RESPONSE[-WRONG-SIGN]` instead of UNCLASSIFIED; test_card updated. `test_assemble_a184.py` (11 synthetic-world tests, broken control reads INVALID). reads: 19 passed (whole folder). Temp pt_reads deleted, logged.
* G-SUITE NOT FINISHED: `checks/suite_a184.sh` runs in background (61 v8f files, OMP 2, basetemp F:/.../a184/pt_gsuite, F: had ~3 GB free, watch it). Done when `checks/suite_a184.log` ends `ZZSUITE184-DONE`; it lists failures outside ADD157's list (`only_a184.txt`) and re-runs each alone (`ALONE rc`). Then delete `a184/pt_gsuite` and `pt_gsuite_one` by literal path, log in DELETIONS.log. Early read at ~12 %: 2 F, not yet compared.

## 2026-12-11 reads launch
* Installed (cp -n, no a182/landed file touched): next_arms/{pull_a184.sh, run_a184_reads.sh, run_reads_a184.cmd, watch_a184_reads.sh, watch_a184.sh, run_assemble_a184.sh, adam_sat184.py}; anticopy/read2/{ac_reads_driver_a184.py, assemble_a184.py, card_a184.py, read_acfam_a184.py, a184_cfg_export.py, test_card/test_reads/test_assemble_a184.py}; anticopy/b2fam/{box2_a184_queue.py, mk_a184_sha.py, drive_a184.sh, a184_q.cmd, run_drive_a184.cmd}; anticopy/b2/read/wua_a184.py. make_reads_a184.py / edits_adam184.py stay in a184/reads.
* Grep for a182 leftovers: none unintended (A182 pseudo-seed labels 9038/9039, reused a182 reads dir in assemble and U2D30 comparators are by design). No fixes needed.
* Tests: reads folder 19 passed. Installed copies in read2: 18 passed, 1 failed (test_other_files_name_the_new_arms_only opens box2/pull/run_assemble/adam files from HERE; they live in other folders, so FileNotFoundError, a layout artifact, not a defect; the same test passes in a184/reads).
* pt_reads deleted (2.2 MB), logged in DELETIONS.log.
* Pull+bank: pull_a184.sh PULL_BANK_DONE; C:/Users/Admin/v8proof_runs/A184_{V2T_s0,V2Tb_s0}, PULLED==BANKED. HF private, folder actcons_v2/V2T_s0 and actcons_v2/V2Tb_s0. ckpt sha256: V2T_s0 d921aeb2daaea2bf..., V2Tb_s0 9cf7cffa7bbe5ca5... (full in BANKED.txt).
* A184_SHA.json written (2 entries) and verified OK before launch.
* Launched 2026-12-11T02:53:52Z (WMI): reads pid 63636, fam (box 2 queue) pid 33264; pids file next_arms/a184_reads.pids.
* Markers: C:/Users/Admin/v8proof_reads_a184/A184_READS_DONE.txt (driver log driver_a184.out there); ZZA184-DONE in anticopy/b2fam/drive_a184.out.
* Next: `bash F:/TanitAD-scratch/v8proof/next_arms/watch_a184_reads.sh`, then after both markers `bash .../next_arms/run_assemble_a184.sh`.
