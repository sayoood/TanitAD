# BUILD_NOTES -- L7-NS-0 Stage A kit (prereg `PREREG_L7NS0_RERANK.md`, sealed in ddcd7a63, NOT edited)

## BLOCKER FOR THE FULL READ (found on the real data, MEASURED by the smoke, `smoke_out/L7NS0_VERDICT.json`)
**Control C1 as sealed cannot pass.** It requires `argmax(sel_score) == sel_idx` on 2,089/2,089 tokens. On A1's real fans it holds on
**1,914 / 2,089 (91.6 %) at s0 and 1,907 / 2,089 (91.3 %) at s1**; no ties. `sel_idx`'s candidate ranks 1st-by-sel_score on 1,914, 2nd on 155,
3rd on 16, worse on 4 (s0). `refined_logits` argmax matches only 83 %. So A1's emitted pick is not the argmax of the `sel_score` stored in the fan
(a post-selection step the fan dump does not carry is the likely cause; UNVERIFIED). Consequences: with the sealed C1 the full read ends
`NO_OUTCOME_DRAWN_CONTROL_FAILED` (everything else is still written). The mean gap of argmax(sel_score) vs own is -0.1932 (s0) / -0.2144 (s1) x100
PDMS (diagnostics block) -- i.e. the "identity" re-ranker is itself slightly worse than own, which also bears on how G should be read.
Options for the Master Mind (a new sealed amendment is the MM's act, not mine): (a) amend C1 to "pick == argmax(sel_score) on 2,089/2,089 and G equals the
independently recomputed mean gap" -- implemented as the OFF-by-default flag `--amend-c1-argmax`, which stamps the outcome
`<PASS|WEAK|FAIL>_UNDER_UNSEALED_C1_AMENDMENT` and the verdict (`unsealed_c1_amendment_applied: true`); (b) re-dump the fans with the final pick's score.
Without the flag nothing is changed from the seal.

## Ambiguities resolved (reasoning)
* **A1 (C1 above)** -- sealed text implemented literally; amendment only as an opt-in, stamped flag.
* **A2 misnomer:** prereg sec. 4 names `taniteval/ci.py`; its binding phrase is "the E-NS-HEAD reader's call" = `fan_headroom.bootstrap_H` over
  `taniteval/adapters/navsim_ci.py` (log-cluster bootstrap, B 2000, seed 0, single stage, pins checked by `fan_headroom.load_navsim_ci`). Used that.
* **A3 floor in the PASS rule:** "G > 2 x max(F_train, F_inf)" -- per cell, the max of that cell's F_train (its inference seed) and F_inf (its
  training seed). The stricter global-max variant (max over all four floors) is also computed (`all_G_gt_2x_floor_global_max_variant`) but does not gate.
* **A4 geometry (features 7-16):** knots are at 0.5-4.0 s from the ego origin, so the origin (0,0) is PREPENDED (8 segments). progress = sum of segment
  lengths; mean speed = mean segment length / 0.5; final-segment speed = last segment / 0.5; "max |longitudinal accel| (second difference)" = max
  |diff of segment speeds| / 0.5 (7 values); end heading = atan2 of the last segment; heading change = wrapped difference of consecutive segment
  headings; a zero-length segment (stopped tail, common in the fan) has no heading and CARRIES the previous one (else every stopping plan gets a fake
  jump); "mean |lateral offset|" = mean |y| of the 8 knots (max |y| is feature 10). Frame = A1's ego frame (x forward, y lateral), as dumped.
* **A5 rank (feature 4):** 0 = best `sel_score`, ties -> lower candidate index (stable). `reach_keep` enters as 0/1. On the real fans `reach_keep` is
  True for every candidate (mean 1.0): features 3 and 23 are constant, 22 equals the fan's max progress. Not a bug; prereg-listed anyway.
* **A6 feature 22** with no `reach_keep` candidate at all falls back to the max over the whole fan (never occurs on the real data).
* **A7 model:** `HistGradientBoostingRegressor` with exactly the listed parameters and sklearn defaults otherwise -- including `early_stopping='auto'`,
  which is ON above 10,000 rows (always here), so `random_state` (the training seed) also drives a random 10 % row-level validation split and the fit
  may stop before 300 iterations. Not tuned or changed; flagged because the validation split is by row, not by token.
* **A8 threads:** `fan_headroom` sets BLAS/OMP threads to 1 at import; this script sets them to cpu_count-1 first (env override still wins).
* **A9 C2** compares G(oracle pick) with the banked H of `--banked-verdict` (FANHEAD_VERDICT.json `seeds.<sd>.H`, 4-dp rounded) within 1e-4 AND with the
  independently recomputed mean(oracle-own) within 1e-9. No banked verdict given => C2 FAILS (never silently skipped).
* **A10 C5** also requires the fan tokens == the sample tokens of `--tokens-json`, unique, all with a log. `scores_s0` holds **2,090 files: 2,089
  `<token>.npz` + `_score_record.json`** (E-NS-HEAD's scoring log: n_tokens 2089, errors [], cpu_s_per_token 1.169, wall 413.9 s). `load_scores` reads per
  fan token, so the extra file is harmless.
* **A11 smoke:** fold 0 only, training capped at `--max-train-tokens` (500) tokens per fit; 6 held-out logs < the bootstrap's 8-cluster minimum so intervals
  are UNAVAILABLE (lo = None) -- expected; outcome is always `SMOKE_NO_OUTCOME`. Controls C1/C1-MUT/C2/C3/C4-names/C5 run on all 2,089 tokens; the
  leak arm on the fold-0 held-out tokens (compared with H on the same tokens). The full run's leak arm is the 5-fold G on all tokens vs the s0 H.
* **A12 own-score-only baseline:** same regressor, feature 1 (`sel_score`) alone, per cell, with its own bootstrap; beside, never gating.
* **A13 families (beside):** not computable here (needs the NAVSIM-side families tool); `pod/pod_l7ns0_fam.sh` does it on the pod for the training-seed-0
  picks. `write_oracle_seam` hard-codes the arm label `ORACLE_<arm>`; `pod/l7ns0_mkseam.py` relabels it `L7NS0_<arm>` after writing (the seam schema is
  otherwise unchanged). Never run on the pod by me; the pod script's helper functions (`pc_*`, `stage_*`) are mirrored from `pod_fanhead.sh`, whose
  `pod_common.sh` I did not have -- UNVERIFIED on the pod (try `--dry` first, as pod_fanhead.sh supports).
* **A14** fan_headroom is referenced by path (sibling `fanhead_build/code`, or `$FANHEAD_CODE`), not copied; its sha256 is recorded in each verdict.

* **MM 2026-12-03 (after the hand-back):** A1 is resolved by `PREREG_L7NS0_RERANK.AMENDMENT-1.md`. C1 now uses predictions := one_hot(sel_idx), because the dumped `sel_score` is the pre-graft score and the pick ranks `sel_score_v3` (`refc_v3.py:2151-2165`). The `--amend-c1-argmax` flag above was REMOVED, and the sealed C1 is reported as the diagnostic `C1_as_sealed_<sd>`.
