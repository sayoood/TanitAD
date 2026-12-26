# RESULT ADD196 (SPEEDOVR): `SPEEDOVR-INVALID` as committed (control c4); with note A1 the readings are `M2-NULL` and `M3-CONFIRMS`

Card `PREREG_V8F_PROOF_ADD196.md` (sha256 56514e4b landed; the box-2 preflight checked the first frozen text bbcdd1c2, which differs only in one parenthesis, changed before any number). Box 2, evaluation only on the six ADD194 fine-tuned checkpoints, chain 11:22:43Z to 12:11:21Z (17 dumps). Tier T1-kin, never driving performance. Estimator: crossed bootstrap (one clip draw shared by all seeds), B 2,000, rng 0, three seeds. Tool `v8f_t1_eval_ovr.py` (sha256 3131b096).

## Controls

* c1 PASS: CTRL_DAG_s0 equals the ADD194 DAG_s0 dump exactly (max |cl difference| 0.0 m).
* c2 PASS: CTRL_FLATDAG_s0_V0 equals the ADD194 FLATDAG_s0 dump exactly (a cut arm cannot read T's speed cells).
* c3 PASS: every V0 / GT dump reports code overrides (DAG_s0_V0: 225 calls, 7,197 rows) and differs from its baseline; every CLAMP dump reports clamped rows (DAG_s0 835, FLATDAG_s0 808).
* **c4 FAIL as written:** of the windows changed by CLAMP (327 to 332 per run), **one window each in FLATDAG_s1 and FLATDAG_s2** is outside the card's scope rule.
* c5 PASS (2,399 windows; highway 23, class 3 n 7, class 2 n 14, intersection 26, urban 92). c6 PASS (checkpoint sha256 equal before and after).

By the card's rule the name is **`SPEEDOVR-INVALID`**.

## Why c4 failed (MEASURED, `diag_c4.py`) and note A1

Both are window 2362 (clip fe764229, logged speed 1.7 m/s throughout): a **runaway rollout** in which the flat arm accelerates to the 60 m/s executor envelope. Its step-mean executed speed over the first 4 s is 18.66 (s1) and 17.13 m/s (s2), but under that acceleration the speed O reads at the 4 s replan already exceeds 19.4 m/s: the clamp first changes the plan at step 20, by at most 0.038 m and 0.048 m. The card's rule tested step-mean speed, not the speed at the tick.

Note A1 (written after the failure): such a window is admitted when the clamp's first difference is at a replan step after which the executed speed exceeds 19.4 m/s. Both windows are admitted; with A1 the controls pass and the readings are `M2-NULL` / `M3-CONFIRMS`. The committed name stays INVALID; no reported number depends on the repair (the two windows move by < 0.05 m).

A runaway on a slow clip is now measured twice (ADD195: clip 3ef3dcc8, flat arm to 43.3 m/s; here clip fe764229 to 60 m/s), in the flat arm both times.

## P2 (mechanism 2, T's speed request): `M2-NULL`

Highway, DAG_V0 − DAG, speed MAE: **−0.270 m/s [−0.977, +0.592]**, seeds −0.46, −0.89, +0.54.

Beside it, the same override moves position a lot but costs heading elsewhere (DAG_V0 − DAG):

| row | highway | highway class 3 | intersection | urban | all |
|---|---|---|---|---|---|
| ADE6 m | **−2.724 [−4.359, −1.378]** | −5.931 [−8.618, −3.389] | +0.034 [−0.310, +0.309] | −0.069 [−0.194, +0.056] | −0.482 [−0.851, −0.177] |
| along-track m | −3.151 [−4.732, −1.739] | −6.862 | +0.175 | −0.071 | −0.527 |
| cross-track m | **+0.534 [+0.110, +1.164] worse** | +1.358 [+0.324, +2.486] worse | −0.181 [−0.320, −0.059] | −0.002 | +0.052 |
| heading deg | −0.296 [−2.815, +1.950] | −0.280 | **+3.877 [+1.695, +6.704] worse** | **+0.823 [+0.293, +1.505] worse** | **+1.196 [+0.474, +2.006] worse** |
| yaw rate deg/s | −5.50 | −10.16 | **+15.61 [+3.34, +29.71] worse** | +2.18 | +3.35 |
| joint decision error | −0.007 | +0.008 [+0.000, +0.029] | **+0.053 [+0.001, +0.108] worse** | +0.014 | +0.018 |

The ORACLE (T's speed cells set to the logged truth, descriptive only) shows the same shape: ADE6 better everywhere (all −1.031 m), heading worse at intersections (+3.644° [+2.477, +4.979]) and overall (+0.854°). O reads T's speed cells as part of its turning input, not only as a speed target, so overriding them, even with the truth, costs heading.

## P3 (mechanism 3, O's speed features): `M3-CONFIRMS`

Highway, mean of (DAG_CLAMP − DAG) and (FLATDAG_CLAMP − FLATDAG), ADE6: **−6.143 m [−8.582, −3.778]**, seeds −6.93, −6.08, −5.42.

| row (CLAMP − baseline) | DAG highway | DAG highway class 3 | FLATDAG highway | FLATDAG highway class 3 | urban (both) |
|---|---|---|---|---|---|
| ADE6 m | −5.754 [−9.045, −3.159] | −13.009 | −6.532 [−8.705, −4.345] | −12.235 | −0.004 / −0.008 |
| speed MAE m/s | −2.618 [−3.817, −1.518] | −5.765 | −2.980 [−3.928, −2.052] | −5.427 | ≈ 0 |
| heading deg | −4.537 [−9.152, −1.386] | −10.777 | −4.187 [−6.563, −2.135] | −8.951 | ≈ 0 |
| yaw rate deg/s | −25.94 | −65.60 | −20.99 | −46.99 | ≈ 0 |
| tactical ADE m | −8.451 | −19.548 | −9.543 | −17.908 | ≈ 0 |

All separated better on highway for both arms; intersection exactly 0 (no tick there reaches 19.4 m/s); urban within ±0.01. Clamping O's speed features at the urban training p99 removes most of both arms' fast-highway failure. It is the largest measured term in the hierarchy's highway problem, and it is not specific to the hierarchy.

Change of the hierarchy − flat gap under CLAMP: highway ADE6 +0.778 [−1.400, +2.692] (open); on class-2 highway clips the flat arm gains more (ADE6 +1.665 [+0.592, +2.635], speed +0.764, tactical ADE +2.613, separated worse for the hierarchy's relative standing). With both levers (DAG_V0CLAMP − FLATDAG_CLAMP) the hierarchy is worse on highway speed (+1.364 [+0.112, +2.811]) and on class-3 heading (+10.209° [+2.215, +18.140]), better on urban (ADE6 −0.129, heading −1.014) and on joint decision error (all −0.052).

## Gaps

LONGITUDINAL headway and TACTICAL stop-goal rows not re-read (card). STRATEGIC not a contrast of this card (stated, not skipped).

## Committed next step (card, M3-CONFIRMS)

A training card in which O's ego speed features are bounded (the clamp at the training-set speed p99, a training-set statistic) during the DAG and FLATDAG fine-tunes on the ADD194 parents, judged on the same held-out highway clips; launch-gate pass required (a new trainer lever needs its G-DVB check). M2 is NULL, and the V0 override also costs heading, so it is not carried. Until then, the inference clamp itself is a zero-training fix for speeds above the training range, admissible because its threshold comes from the training set.

## Where things are

* Dumps: `F:/TanitAD-scratch/v8proof/a196/pull/t1` (box-2 copy deleted after the pull, DELETIONS.log). Reader output `pull/RESULT_A196.json`, `pull/read_a196.log`; c4 diagnosis `diag_c4.py`.
