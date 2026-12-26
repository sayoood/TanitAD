# RESULT ADD193 (NIGHTOUT): `NIGHTOUT-HOLDS`

Card `PREREG_V8F_PROOF_ADD193.md` (sha256 adaae670, frozen 2026-12-15 14:50Z) and note N1 (own tree on box 2, no rule change). Box 2, RTX 4060, chain 2026-12-15 15:07Z to 2026-12-16 10:33Z (19.4 h). Tier T1-kin: kinematic rollout on the model's own actions over logged frames, never driving performance.

Estimator: crossed bootstrap (one clip draw per replicate shared by all seeds), B 2,000, rng 0, three seeds, one training run per arm and seed. Night 65 clips, day 76, all 141 (2,399 windows).

## Controls (all PASS, MEASURED)

* c1 base set = M2b_s0 train_sha256 37f4f9ee (before freezing).
* c2 every from-scratch run: 2,412 clips, train_sha256 2d8b87b5, done; 10,248 steps each.
* c3 tree: 881 files at 3e264bbf, pins equal (`state/A2`).
* c4 harness: BAL-NULL_s0 ADE6 2.2310727 m against 2.2310735 m (deviation 8.2e-7 m).
* c5 deliberate regression refused by the gate.
* c6 all twelve dumps hold the same 2,399 windows.

## Primary

Night windows, DAG − FLATDAG, heading error: **−1.755° [−2.829, −0.833]**, seeds −1.63, −2.44, −1.19. Upper bound below 0 and three of three seeds negative: `NIGHTOUT-HOLDS`.

The hierarchy with its own-state fine-tune keeps its heading advantage at night after training on no night clip. Beside it (descriptive only, other machine and training set): the ADD192 arms trained with night read −1.697° [−2.613, −0.986] at night. The size is the same.

## All rows, DAG − FLATDAG (negative = hierarchy better; * = interval excludes 0)

| row | night | day | all | night − day |
|---|---|---|---|---|
| ADE6 m | −0.143 [−0.285, −0.003]* | −0.179 [−0.342, −0.029]* | −0.162 [−0.268, −0.065]* | +0.037 [−0.183, +0.271] |
| speed MAE m/s | −0.222 [−0.394, −0.073]* | −0.134 [−0.342, +0.051] | −0.175 [−0.333, −0.033]* | −0.088 [−0.275, +0.115] |
| along-track m | −0.021 [−0.172, +0.138] | −0.079 [−0.217, +0.057] | −0.052 [−0.148, +0.043] | +0.059 [−0.159, +0.267] |
| cross-track m | −0.170 [−0.264, −0.075]* | −0.165 [−0.272, −0.068]* | −0.167 [−0.244, −0.100]* | −0.006 [−0.131, +0.121] |
| heading deg | −1.755 [−2.829, −0.833]* | −2.161 [−3.616, −1.003]* | −1.974 [−2.919, −1.155]* | +0.406 [−0.985, +1.943] |
| curvature 1/m | −0.029 [−0.073, +0.020] | −0.035 [−0.077, +0.003] | −0.032 [−0.069, +0.006] | +0.006 [−0.035, +0.043] |
| yaw rate deg/s | −4.93 [−10.83, −0.96]* | −5.32 [−11.54, −0.46]* | −5.14 [−9.96, −1.39]* | +0.38 [−4.61, +5.86] |
| lon decision error | −0.135 [−0.208, −0.066]* | −0.090 [−0.157, −0.025]* | −0.111 [−0.157, −0.062]* | −0.045 [−0.147, +0.050] |
| lat decision error | −0.029 [−0.066, +0.007] | −0.041 [−0.071, −0.013]* | −0.036 [−0.060, −0.013]* | +0.012 [−0.036, +0.058] |
| joint decision error | −0.142 [−0.212, −0.078]* | −0.090 [−0.153, −0.027]* | −0.114 [−0.160, −0.067]* | −0.052 [−0.151, +0.040] |
| tactical ADE m | −0.211 [−0.418, −0.011]* | −0.260 [−0.499, −0.037]* | −0.237 [−0.393, −0.097]* | +0.050 [−0.273, +0.389] |

No DAG − FLATDAG row is separated worse in any group. No night − day interaction is separated: the advantage at night is not measurably smaller than by day (heading: shrink of up to 1.94° not excluded).

## HIER − FLAT, from scratch, before the fine-tune (every separated-worse row listed)

Separated worse for the hierarchy: speed MAE day +0.331 [+0.133, +0.556] and all +0.258 [+0.089, +0.445]; along-track all +0.194 [+0.005, +0.403]; lon decision error day +0.111 [+0.035, +0.186] and all +0.094 [+0.038, +0.153]; lat decision error day +0.091 [+0.020, +0.153]; joint decision error night +0.082 [+0.015, +0.160], day +0.102 [+0.031, +0.167], all +0.093 [+0.037, +0.143]. Separated better: curvature night −0.034 [−0.071, −0.006]. Heading night −0.467 [−1.198, +0.182] is not separated. Without the own-state fine-tune the hierarchy is worse on speed and on decisions; the night advantage comes with the fine-tune, as in ADD11.

## Gap rows (`hierrep_gaps.py`, all 141 clips, not split by condition)

LONGITUDINAL and TACTICAL rows: `pull/gaps/VERDICT_HIERGAP.md`. DAG − FLATDAG: signed gap −0.378 m [−0.543, −0.200] and time-gap error −0.245 s [−0.428, −0.063] labelled HIER; every tactical row OPEN. HIER − FLAT: every row OPEN. ⚠ That tool's bootstrap draws clips per seed (the fault of row 287), so its intervals are too narrow and these two cells are EXPOSED; its shuffle control g1 is NOT-INFORMATIVE below four seeds (13 of 20 draws OPEN on both cells, the bar is 18). They are not quoted as separated. The completeness check was run without `--runs-root`, because it expects ADD11's 19,164 steps; c2 above checks the 10,248.

STRATEGIC: the two arms differ only in what O reads; S's route read is not a contrast of this card (stated, not skipped).

## Committed next step (from the card)

The price of the same test on the road-class split (highway and intersection out), and a pod-scale run of the hierarchy, each on its own card. The road-class card (ADD194) is next on box 2: 2,927 urban clips train, 49 held-out clips (23 highway, 26 intersection) judge. The pod-scale run needs a PI go.

## Where things are

* Dumps, ticks and run records: `F:/TanitAD-scratch/v8proof/a193/pull/` (second copy; box 2 `D:/tanitad/a193/` holds the first). Checkpoints only on box 2 (12 × 83 MB), HF storage full: BANK_PENDING.
* Reader: `kit/read_a193.py`; output `pull/RESULT_A193.json`, log `pull/read_a193.log`.
