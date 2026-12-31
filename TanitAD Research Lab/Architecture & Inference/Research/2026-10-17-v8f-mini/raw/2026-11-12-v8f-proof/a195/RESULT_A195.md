# RESULT ADD195 (LIMITCAP): `LIMITCAP-INVALID` as committed (control c2); with note A1 the reading is `LIMITCAP-NULL`

Card `PREREG_V8F_PROOF_ADD195.md` (sha256 55621888, frozen 2026-12-17 10:15Z, landed 64e6a112 before any number). Box 2, evaluation only on the twelve ADD194 checkpoints, chain 10:17:02Z to 10:55:54Z (13 dumps, 171 to 190 s each). Tier T1-kin, never driving performance. Estimator: crossed bootstrap (one clip draw shared by all seeds), B 2,000, rng 0, three seeds.

## Controls

* c1 copy PASS: the copy's `causal` re-dump of DAG_s0 equals the ADD194 dump exactly (max |cl difference| 0.0 m; g, ws, eid, clip_index, v0 equal).
* **c2 scope FAIL as written.** Ticks remapped 3 → 2: 538 / 531 / 550 (DAG s0..2), 513 / 505 / 506 (FLATDAG s0..2); windows that differ from the causal dump: 212 / 218 / 217 and 199 / 195 / 195. The card required every differing window to lie on a clip with a window of logged initial speed ≥ 20 m/s; **two do not** (FLATDAG_s0 and FLATDAG_s1, one window each).
* c3 windows PASS (2,399; highway 23, intersection 26, urban 92; highway class 3 n 7, class 2 n 14).
* c4 checkpoints PASS (sha256 equal before and after).

By the card's rule the name is **`LIMITCAP-INVALID`**.

## Why c2 failed (MEASURED) and note A1

The causal class reads the **executed** ego speed of the rollout, not the logged one (`v8f_t1_eval.py:250`, `causal_bucket(st.d["v"], ...)`, where T1's ego state is the model's own motion). The window outside the scope (FLATDAG_s0, urban clip 3ef3dcc8, v0 2.2 m/s, logged max 5.6 m/s over 0 to 4 s) is a runaway rollout: the flat arm's executed speed reaches **43.3 m/s**, which puts it in class 3. The control's proxy (logged speed) was too narrow; the mapping itself did what the card says.

Note A1 (written after c2 failed, before it was run; `c2_repaired.py`): a differing window is admitted when its clip has a window with logged v0 ≥ 20 m/s **or** the executed speed in the causal or cap2 run exceeds 27.78 m/s within the first 4 s. Result: **every differing window is explained** (all but two by the fast clip, two by executed speed only, 0 unexplained), PASS. With A1 the primary reads `LIMITCAP-NULL` (interval includes 0). The committed name stays INVALID; NULL is reported beside it because the outcome does not depend on the repair (CONFIRMS needed an upper bound below 0, and the interval reaches +1.80).

Reader: the landed `read_a195.py` (hold 214) read the remap count from the wrong key; the local copy reads `t1v8f.causal_bucket` (sha256 2d2f2e50), landed here.

## Primary

Highway (23 clips), (DAG − FLATDAG) under class 3 → 2 minus (DAG − FLATDAG) under the causal class, heading error: **−0.933° [−4.113, +1.804]**, seeds −3.17, −1.84, +2.22. Not separated; one seed positive.

## The mapping does not restore the hierarchy on fast highway (all rows: `pull/RESULT_A195.json`)

Change of DAG − FLATDAG when class 3 is mapped to 2 (negative = mapping helps the hierarchy):

| row | highway | highway class 3 (n 7) | highway class 2 (n 14) |
|---|---|---|---|
| ADE6 m | +0.640 [−0.296, +1.652] | +1.785 [−0.032, +3.696] | +0.159 [−0.649, +0.937] |
| speed MAE m/s | +0.058 [−0.245, +0.323] | +0.455 [−0.081, +1.017] | −0.132 [−0.485, +0.106] |
| along-track m | +0.710 [−0.227, +1.685] | **+1.987 [+0.146, +3.827]** worse | +0.172 [−0.611, +0.916] |
| heading deg | −0.933 [−4.113, +1.804] | −2.238 [−9.463, +3.931] | −0.378 [−2.522, +1.102] |
| tactical ADE m | +1.024 [−0.415, +2.605] | **+2.838 [+0.029, +5.890]** worse | +0.263 [−0.949, +1.447] |
| joint decision error | −0.009 [−0.051, +0.021] | +0.017 [+0.000, +0.067] | −0.024 [−0.083, +0.004] |

Intersection and urban: change exactly 0 (no tick there reaches class 3). Separated worse: along-track and tactical ADE on class-3 clips. No row separated better.

DAG − FLATDAG under the mapping, highway class 3: speed MAE **+1.865 m/s [+0.353, +3.383]** worse, ADE6 +3.137 [−0.338, +7.182]; highway class 2: ADE6 −1.949 [−3.495, −0.795], speed −0.440 [−1.000, −0.008], along-track −2.066, tactical ADE −3.132, all better. With a trained class token the hierarchy still loses on the fastest highway clips and still wins on the class-2 highway clips.

**Reading:** the never-trained class token is not what costs the hierarchy on fast highway; mapping it to a trained class makes the hierarchy's along-track and tactical path relatively worse there. What separates the class-3 clips is speed (median start speed well above the urban p99 of 19.4 m/s): the hierarchy's speed request (T's speed cells, `SPEED_PATH_DIAG.md` mechanism 2) or O's residual on out-of-range speed features (mechanism 3) remain the candidates.

## Secondary, descriptive only: class input switched off

Change of DAG − FLATDAG with the class input off: heading worse in every group with data (all +2.268° [+1.498, +3.046], urban +1.476, intersection +4.012), ADE6 and along-track better (all −0.393 m, −0.520 m). The hierarchy leans on the class input for its heading far more than the flat arm. ⚠ `off` is an input format no training clip had.

## Gaps

LONGITUDINAL headway and TACTICAL stop-goal rows not re-read (card). STRATEGIC not a contrast of this card (stated, not skipped).

## Committed next step

INVALID as written: the failed control is repaired by note A1 on the existing dumps (no re-run needed; the dumps are unchanged by the control). Under A1 the reading is NULL, whose committed next step is the inference-only check of mechanism 2 (T's speed cells in O's input overridden by v0 or by ground truth) and mechanism 3 (O's residual on out-of-range speed features), on the same checkpoints: card ADD196.

Also measured here, for its own card later: runaway rollouts exist (FLATDAG_s0 reaches 43.3 m/s from 2.2 m/s on an urban clip).

## Where things are

* Dumps: `F:/TanitAD-scratch/v8proof/a195/pull/t1` (box-2 copy deleted after the pull, see DELETIONS.log). Reader output `pull/RESULT_A195.json`, `pull/read_a195.log`; note A1 output `pull/c2_repaired.json`.
