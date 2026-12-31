# PREREG ADD196 (SPEEDOVR): is it T's speed request, or O's speed features, that fails the hierarchy above the training speed range?

Owner: v8proof coordinator fork. Frozen before any ADD196 number exists. Evaluation only, on the six ADD194 fine-tuned checkpoints (DAG and FLATDAG, seeds 0 to 2) on box 2; no training. Tier T1-kin (kinematic rollout on the model's own actions over logged frames), never driving performance.

## Why (MEASURED)

* ADD194 (row 290): trained on urban clips only (start-speed p99 19.4 m/s), the fine-tuned hierarchy keeps its heading advantage on held-out intersections but not on held-out highway (median start speed 23.5 m/s).
* ADD195 (row 291): mapping the never-trained 120 km/h class to 100 km/h does not restore it; on class-3 highway clips the hierarchy is still worse on speed (+1.865 m/s [+0.353, +3.383]).
* `a194/diag/SPEED_PATH_DIAG.md` (source at 3e264bbf, tick-0 measurements): (mechanism 2) T's speed cells stay near urban speeds above 22 m/s (T's end speed ~11 m/s against ~31 true) and the full-interface O follows them; (mechanism 3) O's residual, fed speed features that grow as v², pulls the plan back 41 m (flat) to 55 m (hierarchy) by 6 s above 27.8 m/s while the P10 prior is accurate.

## Levers (inference only), tool `v8f_t1_eval_ovr.py`

Built by `a196/mk_ovr.py` from the pinned `v8f_t1_eval.py` (sha256 61e140ed) with 11 counted replacements; copy sha256 3131b096. Options default off; off = byte-identical outputs (MEASURED on CPU: 104 arrays, 0 differ). Tests `a196/test_ovr.py`: 11 of 11 pass, both mutations red (`a196/test_ovr.log`).

* **V0** `--t-speed-override v0`: in the code O reads under `--o-interface full`, T's five speed cells (code indices 46, 56, 57, 58, 59: `lon_v_target_ms`, `v_a_ms`, `v_end_ms`, `v_lo_ms`, `v_hi_ms`) are set to the measured speed now (hold speed). Under `cut` O reads no code, so it changes nothing.
* **GT** `--t-speed-override gt`: the same cells set to the logged label (ORACLE, descriptive only, never named).
* **CLAMP** `--o-speed-feat-clamp 19.4`: the ego speed in O's ego-conditioning features (v, v², v·a, v·k, v²·k) is clamped at 19.4 m/s (the urban training p99); P10, S, T and the executor read the true speed.

Every run otherwise as ADD194: tree a193 at 3e264bbf, `--limit causal`, replan 10, nav deadreckon, scene logged, periodic, 2,399 windows.

## Dumps (box 2, sequential)

DAG s0..2 under V0, GT, CLAMP and V0+CLAMP; FLATDAG s0..2 under CLAMP; controls CTRL_DAG_s0 (no option) and CTRL_FLATDAG_s0_V0. 17 dumps. The baselines (no option) are the ADD194 dumps (`F:/TanitAD-scratch/v8proof/a194/pull/t1`).

## Primaries (two mechanisms, two names, each at its own 95 %; crossed bootstrap with one clip draw shared by all seeds, B 2,000, rng 0, three seeds; 23 held-out highway clips)

**P2 (mechanism 2):** speed MAE (m/s), DAG_V0 − DAG (paired, same windows). Negative = handing O the current speed instead of T's speed request helps the hierarchy.
* `M2-CONFIRMS`: upper bound < 0 and three of three seed means negative.
* `M2-REVERSES`: lower bound > 0.
* `M2-NULL`: otherwise.

**P3 (mechanism 3):** ADE6 (m), the mean of (DAG_CLAMP − DAG) and (FLATDAG_CLAMP − FLATDAG) (paired). Negative = bounding O's speed features helps both arms.
* `M3-CONFIRMS`: upper bound < 0 and three of three seed means negative.
* `M3-REVERSES`: lower bound > 0.
* `M3-NULL`: otherwise.

`SPEEDOVR-INVALID` (neither name is read) if any control fails.

Freezing record: the first frozen text (sha256 bbcdd1c2, the one the box-2 chain checked at its preflight) differed from this one only in the parenthesis of the line above; it was changed before any ADD196 number existed.

## Reported beside (never pooled; all four families' rows as in ADD194: ADE6, speed, along, cross, heading, curvature, yaw rate, lon / lat / joint decision error, tactical ADE)

For groups highway, highway class 3 (n 7), highway class 2 (n 14), intersection, urban, all: DAG_V0 − DAG; DAG_V0 − FLATDAG; DAG_CLAMP − DAG; FLATDAG_CLAMP − FLATDAG; (DAG_CLAMP − FLATDAG_CLAMP) − (DAG − FLATDAG); DAG_V0+CLAMP − FLATDAG_CLAMP; DAG_GT − DAG (ORACLE). Every separated-worse row is listed. Gap rows (headway, stop decision) not re-read. STRATEGIC: not a contrast of this card (stated, not skipped).

## Controls (must PASS)

* c1: CTRL_DAG_s0 equals the ADD194 DAG_s0 dump (g, ws, eid, clip_index, v0 equal; max |cl difference| ≤ 1e-3 m).
* c2: CTRL_FLATDAG_s0_V0 equals the ADD194 FLATDAG_s0 dump the same way (a cut arm cannot read T's speed cells).
* c3 reach: every V0 and GT dump differs from its baseline in ≥ 1 window and the tool's stats report `code_overrides` > 0; every CLAMP dump reports `clamp_rows` > 0.
* c4 clamp scope: every window whose CLAMP dump differs from its baseline (any |cl difference| > 1e-6 m) has a logged v0 > 19.4 m/s or an executed speed above 19.4 m/s within its first 4 s in the baseline or CLAMP run (the ego speed O reads at the ticks is the executed one; ADD195 note A1).
* c5: every dump holds the same 2,399 windows; clip counts highway 23 (class 3 n 7, class 2 n 14), intersection 26, urban 92.
* c6: checkpoint sha256 equal before and after.

## Committed next steps

* M2-CONFIRMS: a training card on box 2 in which T's speed targets are relative to the current speed (`v − v0` instead of absolute), fine-tune DAG and FLATDAG on the ADD194 parents, judged on the same held-out highway clips; launch-gate pass required.
* M3-CONFIRMS: a training card in which O's speed features are bounded or normalised (the clamp, or v / v_ref), the same design.
* Both CONFIRM: the larger of the two P effects is taken first (Rule Zero 5).
* Both NULL (or REVERSES): neither inference fix moves it; the remaining lever is high-speed training data, which is the pod-scale run on every road class (PI go); the from-scratch hierarchy's speed extrapolation is recorded as a named limitation.
* INVALID: repair the failed control and re-run.

## Disk

Box 2 D: 4.3 GB free; 17 dumps × 26 MB ≈ 0.45 GB, under `D:/tanitad/a196/`; pulled to `F:/TanitAD-scratch/v8proof/a196/pull/`, box-2 copy deleted after the pull is verified.
