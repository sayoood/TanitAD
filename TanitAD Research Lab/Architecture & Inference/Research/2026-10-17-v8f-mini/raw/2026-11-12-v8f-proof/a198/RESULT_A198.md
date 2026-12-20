# RESULT ADD198 (TRAINCLAMP-R): TC-WORSE / HWY-NULL, all controls PASS

* Card: `a197/PREREG_V8F_PROOF_ADD198.md` (sha256 7b9711cc707e2b6c…), run 2026-12-20 12:41Z to 19:50Z on box 2, chain `a198/kit/b2_a198_chain.py`, rc 0.
* Reader: `a198/kit/read_a198.py`, output `a198/READ_A198.json`, log `a198/read_a198.log`.
* Tier: **T1-kin**, a kinematic rollout on the model's own actions over logged frames. It is never driving performance.
* Estimator: crossed bootstrap over seeds and clips (one clip draw shared by all seeds), B 2,000, rng 0, three seeds. Each primary is read at its own 95 %.
* Groups: 141 clips, 2,399 windows. Highway 23 clips (class 3: 7, class 2: 14), intersection 26, urban 92.
* Evidence class: MEASURED. Every number below comes from `READ_A198.json`.

## Controls

c1 (CPU identity and reach), c2 (bank sha256 equals ADD194's, all six banks), c3, c4, c5 (windows and clips), c6 (12 ADD194 checkpoints and R unchanged) and c7 (R's dumps hold the same 2,399 windows) all PASS. ⇒ the names are read.

## Floors (the replicate R, same flags and seed as ADD194 DAG_s0, flag off)

| floor | value |
|---|---|
| F1 = \|R_CLAMP − DAG_s0_CLAMP\|, highway ADE6 | **0.102 m** |
| F2 = \|R − DAG_s0\|, highway heading | **0.287°** |
| replicate separated-worse cells (clip bootstrap, one seed) | **6 of 132 (4.5 %)** |

⇒ The 4.5 % is this rig's measured false-positive rate for a single-seed separated row, close to the nominal 5 % (`H-ESTIM-SEED-1`). Five of the six are in the pooled "all" group's decision-error rates (+1.1 to +1.5 points), and one is a highway class-2 curvature cell.

## Primaries

| primary | D | 95 % | per seed | floor | name |
|---|---|---|---|---|---|
| P1: highway ADE6, mean of (DAGC − DAG_CLAMP) and (FLATDAGC − FLATDAG_CLAMP) | **+0.436 m** | [+0.241, +0.671] | +0.233 / +0.511 / +0.563 | F1 0.102, cleared | **TC-WORSE** |
| P2: highway heading, DAGC − FLATDAGC | +1.000° | [−1.212, +3.551] | −1.428 / +1.145 / +3.282 | F2 0.287 | **HWY-NULL** (interval spans 0) |

F2 (0.287) is below the ADD194 DAG − FLATDAG highway heading point (+0.894), so the "more seeds" clause does not fire.

⇒ **Training with O's speed bound is worse on highway than the zero-training inference clamp on the ADD194 fine-tunes.** The trained bound still removes most of the unclamped failure: DAGC − DAG (both without an inference clamp) is −5.194 m highway ADE6 [−8.577, −2.633]. But the inference clamp on the old checkpoint does better by another 0.56 m (HIER side) and 0.31 m (FLAT side).

## Four families, highway, D [95 %] (* = separated)

| family | metric | DAGC − DAG_CLAMP | FLATDAGC − FLATDAG_CLAMP | DAGC − FLATDAGC |
|---|---|---|---|---|
| longitudinal | speed MAE m/s | +0.339 [+0.159, +0.570]* | +0.264 [+0.187, +0.346]* | +0.671 [−0.068, +1.453] |
| longitudinal | along-track MAE m | +0.579 [+0.185, +0.994]* | +0.381 [+0.228, +0.538]* | +0.131 [−1.513, +1.590] |
| lateral | heading MAE ° | +0.427 [−0.032, +0.938] | −0.028 [−0.219, +0.162] | +1.000 [−1.212, +3.551] |
| lateral | cross-track MAE m | +0.070 [−0.077, +0.220] | −0.065 [−0.195, +0.045] | +0.060 [−0.487, +0.765] |
| lateral | curvature MAE 1/m | +0.001 [−0.004, +0.006] | +0.002 [−0.003, +0.009] | +0.002 [−0.015, +0.015] |
| lateral | yaw-rate MAE °/s | +1.736 [+0.348, +3.610]* | +0.383 [−0.329, +1.023] | **+7.172 [+2.108, +13.088]*** |
| tactical | lon decision error rate | +0.058 [+0.000, +0.130] | +0.017 [−0.004, +0.052] | −0.029 [−0.081, +0.017] |
| tactical | lat decision error rate | +0.003 [−0.042, +0.041] | +0.002 [−0.016, +0.020] | −0.014 [−0.162, +0.118] |
| tactical | joint decision error rate | +0.024 [−0.002, +0.061] | +0.015 [−0.003, +0.041] | −0.009 [−0.081, +0.047] |
| tactical | tactical-anchor ADE m | +0.814 [+0.188, +1.459]* | +0.450 [+0.268, +0.619]* | −0.128 [−2.737, +2.183] |
| strategic | — | not a contrast of this card (stated, not skipped) | | |

Gaps, per the card: headway and the stop decision were not re-read.

## The hierarchy off highway (DAGC − FLATDAGC, clamp-trained arms)

The hierarchy beats the flat arm on lateral control and on decisions in urban and intersection driving, far above the floor:

* heading: urban −1.720° [−2.623, −0.812], intersection −5.109° [−8.107, −2.385] (F2-type floor rows: −0.008 and +0.359);
* cross-track: urban −0.136 m [−0.211, −0.054], intersection −0.306 m [−0.481, −0.129];
* yaw rate: urban −4.284 °/s, intersection −10.800 °/s (both separated);
* joint decision error rate: urban −0.068, intersection −0.053 (both separated).

On highway it loses yaw rate by +7.172 °/s (separated) and is level elsewhere. Non-regression check (urban/intersection DAGC − DAG heading or ADE6, separated worse): **none**.

## Every separated-worse row

There are 81, listed in `READ_A198.json` → `separated_worse_rows`: 25 in P1's mean, 21 in DAGC − DAG_CLAMP, 17 in FLATDAGC − FLATDAG_CLAMP, 6 in DAGC − FLATDAGC, 5 in the gap change, 1 in FLATDAGC − FLATDAG and 6 in the floor rows.

## Committed next step, and the lever taken

* **TC-WORSE (as committed):** the inference clamp at 19.4 m/s stays the zero-training fix, and the trained bound is not carried into the recipe.
* **The hierarchy's highway problem is still open** (HWY-NULL, yaw rate separated worse). The card's own next lever for HWY-NULL is to make **T's speed targets relative to the current speed (v − v0)**. It was committed for the TC-BETTER/TC-NULL branch; taking it after TC-WORSE is a choice made after these data and gets its own card, **ADD199**, with the inference clamp kept on and the ADD198 floors reused.
