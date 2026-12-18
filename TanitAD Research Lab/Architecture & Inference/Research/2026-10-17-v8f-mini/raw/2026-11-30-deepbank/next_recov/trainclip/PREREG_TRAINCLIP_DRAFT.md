# PREREG (DRAFT, NOT FROZEN, NO SHA): does the gap between g_eval and g_fit come from the clips or from how the rows are built? (diagnostic beside PREREG_DVKEY and PREREG_CODECARRY)

DRAFT by the instrument builder, 2026-12-17. The MM sets the thresholds and freezes it. It applies only if `codecarry` names CODE-NOT (or CODE-PART, after its own reading).
CPU replays only, no training, no name of another pre-registration changes.

## Why (MEASURED, files named)
* `dvkey/RESULT_DVKEY_{BS,BS4}.json`: g_eval on the 141 eval clips, first scored call, 1,271 aged windows: BS_s0 0.036 [0.019, 0.055], BS_s1 0.033 [0.017, 0.053], BS4_s0 0.055 [0.029, 0.083], BS4_s1 0.041 [0.019, 0.069].
* `bs4r/HEADFIT_*.json`: g_fit on training rows (swapped, p_gt 0.5): BS4_s0 0.724, BS_s0 0.657, BS_s1 0.641. BS4_s1: not measured.
* The two numbers differ in the clips (eval vs training) AND in the rows (training: DAgger-swapped, teacher-forced, batch-built; eval: own aged rollout, own code). This read changes ONLY the clips.

## Measurement
`make_inputs.py` picks 141 training clips (rule in `SELECTION.json`: corpus part, sha256 order, 139 x 101 frames + 2 x 104 frames; 1,271 windows by the eval window rule). The four arms' banked aged argv is replayed with only
tracks, cache, grid and join swapped (`INPUTS.md`), through dvkey's own keyed code path (`offset_replay_resume.py --key` -> `dvkey.py`, unchanged). g, Pearson, skill, r_key as `dvkey_read.py`.
`trainclip_read.py` compares g_train with g_eval of the SAME arm: difference with a 95 % interval, train clips and eval clips resampled independently (B 2000, rng 0; clip question only, one training run per seed).

## Names (per arm pair, seeds 0 and 1). PROPOSED thresholds, the MM may change them before the freeze
| name | condition |
|---|---|
| CLIPS-CARRY | g_train >= 0.25 AND Pearson >= 0.30 on both seeds, AND the lower end of the (g_train - g_eval) interval > 0.10 on both seeds |
| ROWS-CARRY | g_train < 0.10 on both seeds |
| UNRESOLVED | otherwise |
Reported beside, names nothing: share of the gap closed = (g_train - g_eval) / (g_fit - g_eval) (BS4_s1 has no g_fit); mean dv_tgt and dv_hat; r_key.
(Same 0.25 / 0.30 / 0.10 bars as PREREG_DVKEY, so the three names read on one scale.)

## Controls (a failure makes the name BLOCKED; the gate set is in `trainclip_read.py`)
* T0 (replaces K0, there is no banked replay for training clips): the keyed (ci, t0) equal the grid's windows in order, n 1,271, dv and dv_hat finite, no bad call.
* K1 as dvkey: the kinematic base the model was given equals the window's own base to 1e-5 m, and differs from the next window's for most.
* K2: dvkey's single shuffle (bar 0.10) is reported (`K2_value`). dvkey showed 4 to 8 % of single shuffles miss that bar, so the gate is K2b: 5,000 shuffles, |null mean| < 0.02 (share missing 0.10 reported).
* K3 as dvkey: dv_hat := dv_tgt reads g 1.0 and skill 1.0, dv_hat := 0 reads 0.0, exactly.
* P1 argv rule (driver refuses): only the 4 swapped values differ from the banked argv. P2 encoder: the clips are the corpus part (same encoder as eval), recorded in SELECTION.json.
* Instrument test: `selftest_read.py` (synthetic, real grid and join index): a g 0.5 head names CLIPS-CARRY, a noise head ROWS-CARRY, a wrong-order key names BLOCKED. PASS 2026-12-17.

## Meaning (committed, for the MM to confirm)
* CLIPS-CARRY: the head says the gap on clips it was trained on and not on new ones, with eval-style rows. The gap is generalisation across clips. First lever: what makes the head generalise across clips (clip count for the term, regularisation, checkpoint choice on held-out clips); not row construction.
* ROWS-CARRY: even on training clips the head says nothing at the aged scored call, so the 0.6 to 0.7 of g_fit comes from the way training rows are built (swapped, teacher-forced rows; with CODE-NOT the true code is not the carrier, so the next suspects are the swapped ego state and the target's scale). First lever: make the eval-style row a training row (supervise on aged own-rollout windows); a CPU headfit on such rows comes first, then a PI card.
* UNRESOLVED: both contribute. Report the share closed; next cheapest read: 400 clips (about 25 min per arm, ESTIMATED), or the 10k part (other encoder) to separate clips from encoder.
It never changes the name of H-ST-BS-1, H-ST-BS4-1, PREREG_DVKEY or PREREG_CODECARRY.

## Caveats the MM should rule on before the freeze
1. Pool membership is not exposure: 3,000 steps x 64 rows is about 192,000 rows of 985,048 windows (arm argv), so a given clip may have been seen few times at this stage (the init checkpoint saw the pool before). The sampler order is not derived here.
2. Eval-141 has 11 clips inside the parity train set (`cache/eval/meta.json` parity_gate) yet none of the 141 is in `cache_union` (checked: 0 of 141). So "eval clips" are not in this pool.
3. Training tracks start at raw frame 2 (first two rows NaN); windows start at t = 35, so unaffected; K1 would show it.

## Stated guess (HYPOTHESIS)
ROWS-CARRY on both kinds: g_train 0.03 to 0.12, because g_eval is flat 0.03 to 0.06 on all arms and 4 seeds.
