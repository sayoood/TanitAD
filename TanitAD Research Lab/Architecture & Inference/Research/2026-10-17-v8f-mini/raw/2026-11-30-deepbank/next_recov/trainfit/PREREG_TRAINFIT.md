# PREREG_TRAINFIT -- did T8 learn its label on the rows it trained on?
Written and saved BEFORE any T8-vs-T6 number on bank rows exists (no trainfit run has produced any; the only prior material read is code and c5_t8.json counts). Frozen: nothing below changes after data.

## Question
T8 = T6 + `--dagger-label speed_v1` (7.9 % of rows replaced, argv-diff in speeddb). The rollout read found no effect (RESULT_SPEEDDB.json: T8-T6 aged along excess +0.0375 m [-0.027,+0.101]; beta 0.9467 vs 0.9462). Separate a DOSE limit (label not learned at p 0.1) from a TRANSFER limit (learned on bank states, rollouts unchanged).

## Rows (reuse the trainer's own code path; no reimplementation)
- Per seed k in {0,1}: the argv of T8_sk (C:/Users/Admin/lever3/runs/T8_sk/argv.json) with `--out` redirected, `--device cpu`, `--fit-join` dropped (as kit8/t8_c5.py does), run through the trainer tree C:/Users/Admin/deepbank/tree_recov/stack: `build_data`, `V8FMiniWindows`, `ChunkedSampler(seed=a.seed).epoch(0)`, `D.collate`, `make_dagger` (bank s{k}, speed_v1 labeller, cache or labeller as the trainer loads it), `DaggerSwap.apply(batch, step, p=1.0)`.
- p = 1.0 (instead of the trainer's 0.1) only changes HOW MANY of a batch's eligible rows are swapped; the per-row bank draw (`pick`) and the label install (`swap_rows`) are the unchanged functions. Step index s = 0,1,2,... over the epoch-0 batches, DaggerSwap seed = the argv's `--dagger-seed`.
- A drawn row is KEPT iff its bank record carries a speed_v1 label (`bank.rl["slot"][idx] >= 0`; exactly the rows the trainer replaces). Rows are collected in draw order; at most 3,000 per tick per seed (ticks 1,2,3 = 2,4,6 s); stop at 3,000 for tick 3 or after 1,500 batches. Primary = tick 3; ticks 1,2 beside.
- Both arms see the SAME swapped batch (their inputs do not depend on the label; `forward_infer` reads no label).

## Estimand
- Plan = `forward_infer(swapped_batch)["traj30"]` of the arm's own `train/ckpt_last.pt` (model weights), CPU, `model.eval()`, `torch.no_grad()`, CUDA_VISIBLE_DEVICES=-1.
- E(arm, label) = mean over kept rows of the per-row mean over knots 10..29 of |along-track error| of the plan against the label's target, along = projection on the unit tangent of the TARGET track (statepart2.decompose, the read's definition; rows whose target has no valid tangent over knots 10..29 are dropped for both arms). Labels: speed_v1 = the swapped `gt`; human = the batch's un-swapped `gt`.
- D_fit = E(T8, speed_v1) - E(T6, speed_v1), per tick, both seeds pooled. CI: paired episode-cluster bootstrap over the rows' clips (clip index = episode), ratio-of-sums estimator, B = 2000, numpy default_rng(0), 95 % percentile [2.5, 97.5]. Per-seed D_fit also reported (no CI needed).

## Names (decided on tick 3, the primary)
Let E6 = E(T6, speed_v1) pooled, tick 3.
- LABEL-LEARNED: upper CI of D_fit < 0 AND D_fit <= -0.25 x E6 AND per-seed D_fit < 0 for both seeds.
- LABEL-NOT-LEARNED: the whole CI inside (-0.10 x E6, +0.10 x E6).
- UNRESOLVED otherwise.
- BLOCKED if any control fails, or tick-3 kept rows < 500 for either seed.
Meaning, committed: NOT-LEARNED => the dose / optimisation at p 0.1 is the binding limit (next: a dose arm, a PI card). LEARNED => a transfer or inference limit (next: the longitudinal target design L2, a PI card).

## Beside (names nothing)
E(arm, human) for both arms; beta on bank rows per arm = slope of signed along error of the plan vs the HUMAN target (knots 10..29, valid rows) on dv x t_k (dv = own v - logged v from the swapped vs un-swapped `kin3[:,0]`, t_k = (k+1) x 0.2 s), statepart2.r2 / statepart4.beta definition; all of it on ticks 1 and 2 as well.

## Controls
- C-A identity: T6 in both slots, D_fit EXACTLY 0.0 (two separate forward passes on >= 256 rows).
- C-B label path: (i) on the first 32 kept rows the speed_v1 targets equal the bank labeller's output (`bank.rl["label"][slot[idx]]`) bit for bit after the batch dtype cast, and differ from the human `gt` on at least one of them; (ii) a 200-apply p = 1.0 draw on the first epoch-0 batch with step seeds 1,000,000+i (t8_c5.py's probe) reproduces c5_t8.json `probe.replaced_by_tick` of that seed exactly (s0: 4,580 / 3,011 / 1,170), or the reason it cannot is stated precisely.
- C-C mutant: a copy of v8f_dagger.py with the single line `gt[rows[hm]] = ...` (the plan-target install) deleted, loaded from trainfit/tmp; C-B(i) on the same first 32 rows through the mutant's `swap_rows` MUST read RED while the original reads GREEN.

Evidence class: everything produced is MEASURED (ours, artifact path trainfit/RESULT_TRAINFIT.json).
