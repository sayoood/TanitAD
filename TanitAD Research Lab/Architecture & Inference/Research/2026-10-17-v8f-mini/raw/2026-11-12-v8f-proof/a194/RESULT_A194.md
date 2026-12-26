# RESULT ADD194 (ROADOUT): `ROADOUT-HOLDS`

Card `PREREG_V8F_PROOF_ADD194.md` (sha256 3bc2724e, frozen 2026-12-16 10:40Z). Box 2, RTX 4060, chain 2026-12-16 10:45:58Z to 2026-12-17 09:49:54Z (23.1 h). Tier T1-kin: kinematic rollout on the model's own actions over logged frames, never driving performance.

Estimator: crossed bootstrap (one clip draw per replicate shared by all seeds), B 2,000, rng 0, three seeds, one training run per arm and seed. Training: 2,927 urban clips (day and night), every highway and intersection clip removed. Judged: held-out 49 clips (highway 23, intersection 26) against seen 92 urban clips; all 141 (2,399 windows).

## Controls (all PASS, MEASURED)

* c1 base set = M2b_s0 train_sha256 37f4f9ee; 2,927 urban kept, 1,585 removed, 0 missing (before freezing).
* c2 every run: 2,927 clips, train_sha256 25f7e8af, done; 12,432 steps from scratch, 3,000 per fine-tune. `--o-interface cut` on FLAT and FLATDAG only.
* c3 tree: the a193 tree at 3e264bbf, pins equal (`state/A2`).
* c4 harness: BAL-NULL_s0 ADE6 2.2310727 m against 2.2310735 m (deviation 8.2e-7 m).
* c5 deliberate regression refused by the gate.
* c6 all twelve dumps hold the same 2,399 windows; clip counts 49 / 92 / 23 / 26.

## Primary

Held-out clips (highway + intersection), DAG − FLATDAG, heading error: **−2.689° [−5.042, −0.369]**, seeds −3.41, −0.87, −3.79. Upper bound below 0 and three of three seeds negative: `ROADOUT-HOLDS`.

Beside it (descriptive only, other machine and training set): the ADD192 arms trained on every road class read −2.539° [−3.856, −1.383] on the same rare-road clips.

## All rows, DAG − FLATDAG (negative = hierarchy better; * = interval excludes 0)

| row | held-out | seen (urban) | highway | intersection | all |
|---|---|---|---|---|---|
| ADE6 m | −0.554 [−1.199, +0.279] | −0.070 [−0.221, +0.084] | −0.898 [−2.100, +0.809] | −0.250 [−0.522, +0.031] | −0.238 [−0.517, +0.087] |
| speed MAE m/s | −0.086 [−0.449, +0.296] | +0.021 [−0.082, +0.117] | +0.234 [−0.275, +0.841] | −0.368 [−0.794, +0.002] | −0.016 [−0.182, +0.147] |
| along-track m | −0.474 [−1.165, +0.358] | +0.012 [−0.121, +0.157] | −0.988 [−2.237, +0.729] | −0.019 [−0.304, +0.265] | −0.157 [−0.444, +0.169] |
| cross-track m | −0.236 [−0.419, −0.025]* | −0.135 [−0.212, −0.053]* | −0.118 [−0.383, +0.234] | −0.339 [−0.534, −0.154]* | −0.170 [−0.267, −0.065]* |
| heading deg | −2.689 [−5.042, −0.369]* | −1.836 [−3.009, −0.837]* | +0.894 [−1.034, +3.800] | −5.871 [−9.266, −2.873]* | −2.128 [−3.318, −0.896]* |
| curvature 1/m | −0.015 [−0.038, +0.015] | −0.032 [−0.068, −0.004]* | +0.029 [−0.014, +0.098] | −0.054 [−0.106, −0.017]* | −0.026 [−0.049, −0.008]* |
| yaw rate deg/s | −4.67 [−14.74, +6.55] | −5.19 [−9.62, −1.92]* | +10.77 [−3.34, +28.89] | −18.58 [−31.15, −7.86]* | −5.01 [−9.14, −0.70]* |
| lon decision error | −0.000 [−0.036, +0.035] | −0.047 [−0.099, +0.012] | +0.039 [−0.027, +0.122] | −0.035 [−0.103, +0.028] | −0.031 [−0.070, +0.010] |
| lat decision error | −0.050 [−0.144, +0.044] | −0.058 [−0.111, −0.015]* | −0.008 [−0.161, +0.158] | −0.087 [−0.151, −0.032]* | −0.055 [−0.116, −0.005]* |
| joint decision error | −0.030 [−0.058, −0.002]* | −0.070 [−0.126, −0.010]* | +0.003 [−0.038, +0.047] | −0.059 [−0.118, −0.004]* | −0.056 [−0.095, −0.013]* |
| tactical ADE m | −0.943 [−1.957, +0.312] | −0.113 [−0.330, +0.113] | −1.584 [−3.441, +1.021] | −0.378 [−0.772, +0.036] | −0.401 [−0.831, +0.088] |

No DAG − FLATDAG row is separated worse in any group. Held-out minus seen: no row separated (heading −0.852 [−3.175, +1.491]).

⚠ **The held-out advantage is carried by the intersection clips.** On held-out highway alone no row is separated, and heading reads +0.894 [−1.034, +3.800], yaw rate +10.77 [−3.34, +28.89]: the advantage is not shown there, and a loss of up to 3.8° is not excluded. The ADD192 arms trained on highway read −0.676° [−1.057, −0.360] there.

## HIER − FLAT, from scratch, before the fine-tune (every separated-worse row listed)

Separated worse for the hierarchy: ADE6 held-out +0.593 [+0.015, +1.402], seen +0.143 [+0.001, +0.291], highway +1.245 [+0.193, +2.662], all +0.299 [+0.034, +0.612]; speed MAE held-out +0.634 [+0.326, +0.981], seen +0.192 [+0.064, +0.353], highway +1.245 [+0.817, +1.791], all +0.345 [+0.208, +0.498], held-out − seen +0.442 [+0.072, +0.833]; along-track held-out +0.565 [+0.020, +1.304], seen +0.179 [+0.058, +0.326], highway +1.150 [+0.180, +2.414], all +0.313 [+0.079, +0.597]; lon decision error seen +0.153 [+0.066, +0.242], all +0.109 [+0.048, +0.165]; lat decision error held-out +0.069 [+0.025, +0.121], intersection +0.065 [+0.026, +0.109], all +0.040 [+0.017, +0.064]; joint decision error held-out +0.035 [+0.004, +0.072], seen +0.142 [+0.068, +0.226], all +0.105 [+0.057, +0.158]; tactical ADE highway +1.747 [+0.071, +4.078], all +0.428 [+0.016, +0.928].

Separated better: heading seen −0.795 [−1.901, −0.060] and intersection −1.920 [−3.437, −0.607]; lon decision error held-out − seen −0.127 [−0.234, −0.033]; joint decision error held-out − seen −0.107 [−0.203, −0.017].

Without the own-state fine-tune the hierarchy is worse on speed and along-track, most of all on held-out highway (speed +1.245 m/s), and the speed gap grows off the training roads (held-out − seen +0.442 m/s). The fine-tune removes the separated speed loss (DAG − FLATDAG highway speed +0.234, open) but does not show a heading gain on highway.

## Post-hoc diagnostic (not a card result): highway here is a speed-extrapolation test

`diag/speed_by_class.py` on the DAG_s0 dump (ground-truth speeds, identical in every dump): initial speed median urban 10.1 m/s (p99 19.4), highway 23.5 m/s (p90 31.2, max 36.3), intersection 5.4 m/s (max 16.2). **79.5 % of highway windows start above the urban p99 speed; 0 % of intersection windows do.** Urban eval clips stand in for the urban training clips here (same strata, training speeds not read): a PROXY. So held-out highway mixes two shifts, road type and speed range, and the speed range is outside training; the intersection clips test road type at seen speeds, and there the advantage is the largest of any group (−5.871°). Output `pull/diag_speed_by_class.json`.

## Gap rows (`hierrep_gaps.py`, all 141 clips, not split by road class)

`pull/gaps/VERDICT_HIERGAP.md`. DAG − FLATDAG: signed gap −0.758 m [−1.140, −0.293] and stop AUROC at t0 +0.047 [+0.006, +0.095] labelled HIER; goal F1 −0.017 [−0.031, −0.003] labelled FLAT (hierarchy worse); others OPEN. HIER − FLAT: gap_abs +0.467 m [+0.195, +0.750], signed gap +0.488 m [+0.279, +0.729], time-gap error +0.259 s [+0.142, +0.377] and goal F1 −0.027 [−0.047, −0.009] labelled FLAT (hierarchy worse); others OPEN. ⚠ That tool's bootstrap draws clips per seed (the fault of row 287), so its intervals are too narrow and every labelled cell is EXPOSED; its shuffle control g1 is NOT-INFORMATIVE below four seeds. Controls g2, g3, g4 PASS. None is quoted as separated.

STRATEGIC: the two arms differ only in what O reads; S's route read is not a contrast of this card (stated, not skipped).

## Committed next step (from the card) and the next lever

Card, on HOLDS: a pod-scale run of the hierarchy (needs a PI go) and a paper section.

Next lever (Rule Zero, from the highway rows): the from-scratch hierarchy extrapolates speed worse than the flat arm (highway +1.245 m/s), and the fine-tuned pair shows no heading gain on fast unseen roads. Step 1 (0 GPU): find in source how the hierarchy's T and O carry target speed (`--speed-train refcv6_speed_max_v8_train.jsonl`, `v8f_mini_train.py`) and whether that path is bounded by the training speed range. Step 2: a card that separates speed range from road type (train on every road class with windows above the urban p99 speed removed; judge fast windows against slow ones), so a fix can be measured against it.

## Where things are

* Dumps, ticks and run records: `F:/TanitAD-scratch/v8proof/a194/pull/` (second copy; box 2 `D:/tanitad/a194/` holds the first). Checkpoints only on box 2 (12 × 83 MB), HF storage full: BANK_PENDING.
* Reader: `kit/read_a194.py`; output `pull/RESULT_A194.json`, log `pull/read_a194.log`.
