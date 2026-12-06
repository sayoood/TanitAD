# PI card: the longitudinal lever after decision B (MM, 2026-12-06)

## Where it stands (MEASURED, T1-kin/hb0.2, aged P30 grid_p30, readout K, own-pose cells, episode-cluster bootstrap over 141 episodes)
* The aged state part of T6 is mostly along-track: **+5.90 m [5.01, 6.86]** (H-ST-STATEPART-2).
* **It is reachable** (H-ST-STATEPART-4, ALONG-REACHABLE): a planner starting from the model's own speed, accelerating no harder than the
  humans of these windows, could remove **+5.10 m [4.40, 5.86]** of it; only 0.80 m [0.45, 1.26] is forced by the carried speed. With a
  gentler envelope (human p5/p95) the reachable part is still +3.10 m [2.53, 3.70].
* **Mechanism:** the model plans at its own speed. It keeps 95 % of its own-vs-logged speed gap through the 2-6 s band (beta 0.946, R2 0.65).
* **The labels tried so far do not reach it** (H-ST-STATEPART-3, SPEEDLABEL-NO-EFFECT): speed_v1, kin_v1 and the own-state addition,
  all trained on the ROLLHIST bank, whose own states are at 2 s and 4 s, while the read is at 6 s.

## Options
| | what | cost (ESTIMATED from T6/T7) | my view |
|---|---|---|---|
| L1 | speed_v1 on T6's deep bank (own states at 2, 4 and 6 s), T8_s0 + T8_s1, nothing else moved (`PREREG_SPEEDDB.md`) | ~0.8 dev-box GPU-h for both seeds; ~3 h CPU for rollouts, replays and the read | **recommended**: cheapest, reuses a label and a bank that exist, and tests the one gap the NO-EFFECT left open (the age) |
| L2 | a longitudinal target design: a vision-predicted target speed (from the scene, never from the situation classifier) that conditions the planner | architecture + launch gate; several GPU-h | if L1 reads NO-EFFECT |
| L3 | ego-speed input perturbation (the trainer's existing `ego_perturb`) | ~0.8 GPU-h | **not recommended**: it teaches the model to read its speed from frame motion, which on logged frames is the T1-kin-only mismatch (option A's concern) |

## Caveat for L1, read before deciding
On logged frames the camera moves at the LOGGED speed. A speed-recovery gain could come from reading that motion (a T1-kin-only signal)
or from reading the scene (transferable). The pre-registered route read splits the plan's speed into own, camera and scene speed, and a
gain carried by the camera term is not read as better driving.

## Running now without a decision (CPU only)
The T8 build check: whether T7's trainer tree carries RL's speed_v1 label byte for byte, whether it labels tick-3 rows of T6's bank, and
the reachability proof (non-zero gradient with a zero control). Nothing trains, mints or launches.

## The question
Run L1 (T8_s0 + T8_s1, ~0.8 dev-box GPU-h, after the build check passes)?

## DECIDED 2026-12-06 (PI, in chat, verbatim): "Yes run L1." The go covers T8_s0 + T8_s1 as pre-registered in PREREG_SPEEDDB.md (training,
smoke, per-tick check, mint, rollouts, replays and the read); not a third seed, other doses or step counts, L2, L3 or a T2 check.

## RESULT of L1 (MEASURED 2026-12-06, `speeddb/RESULT_SPEEDDB.json`; T1-kin/hb0.2, aged P30, readout K; paired episode-cluster bootstrap, 141 episodes)
* **SPEEDDB-NO-EFFECT.** T8 - T6 on the aged along excess: **+0.0375 m [-0.027, +0.101]**, per seed +0.053 / +0.022. Bar 1.0 m, floor 0.248 m.
  My stated guess (-1.0 to -2.5 m) was wrong. Controls C1-C5 all PASS; a second run of the read is identical except its wall time.
* The mechanism did not move: T8 keeps 94.67 % of its own speed gap, T6 94.62 %. All four families (longitudinal, lateral, tactical,
  strategic), aged and fresh: every cell NOT-SEPARATED.
* **Dose:** every label arm so far (RL, T7, T8) ran `--dagger-p 0.1`. speed_v1 replaced 7.9 % of T8's training rows, and the 6 s rows are
  the smallest share of those (13 % of the probe's draws).

## Next lever: which limit binds? (running now, CPU, no decision needed)
A probe on the rows T8 trained on (`trainfit/`, pre-registered before data): does T8 fit its own speed_v1 target better than T6 does?
* **LABEL-NOT-LEARNED** means the dose is the limit. Next: **D1**, speed_v1 at a higher dose (`--dagger-p 0.3`), T9_s0 + T9_s1, nothing else
  moved. Cost (ESTIMATED from T8): ~1.1 dev-box GPU-h for both seeds plus ~1.5 h CPU for the read. Needs a T9 checker kind (CPU kit work).
* **LABEL-LEARNED** means the label is learned on bank states but does not change the rollouts. Next: **L2**, the vision-predicted target
  speed. As a first step that is a design and a CPU build check only; its GPU run comes on its own card.
* UNRESOLVED: I come back with the numbers.

## The question
Approve the arm the probe picks: D1 (two seeds, 3,000 steps, p 0.3) if NOT-LEARNED, or the L2 design and CPU build check if LEARNED?

## RESULT of the probe (MEASURED 2026-12-06, `trainfit/RESULT_TRAINFIT.json`, pre-registered in `trainfit/PREREG_TRAINFIT.md` before data)
* **LABEL-NOT-LEARNED.** On the 6 s rows T8 trained on, T8 fits its own speed_v1 target no better than T6: +0.283 m [+0.192, +0.368]
  (T8 slightly worse), against a mean error of 12.48 m for T6. All controls PASS (identity exactly 0.0, labels bit for bit, the trainer's
  per-age counts reproduced exactly, mutant RED).
* Committed meaning: at p 0.1 the dose is the binding limit. The probe picks **D1**.

## D1 as pre-registered (`PREREG_DOSE.md`, written before any D1 data)
T9_s0 + T9_s1 = T8 with `--dagger-p 0.5` (about 40 % of training rows relabelled), nothing else moved. I raised the dose from the 0.3
first written above to 0.5: a null at five times the dose rules the dose out, where a null at three times would leave "more dose" open.
Cost (ESTIMATED from T8): about 1.1-1.5 dev-box GPU-h for both seeds, ~2 h CPU for the reads. Names DOSE-LOWERS / NO-EFFECT / RAISES, the
same 1.0 m bar; the probe re-read on T9 says whether the dose taught the label; every fresh family cell where T9 drives worse is reported.
My guess (HYPOTHESIS): the label is partly learned, the along gap moves by 0.3-1.5 m, so LOWERS is not the most likely name.
Running now without a decision (CPU only): the T9 launch kit (checker kind with the dose pin, tests, mutants). Nothing trains or mints.

## The question
Run D1 (T9_s0 + T9_s1 at p 0.5)?

## DECIDED 2026-12-06 (PI, in chat, verbatim): "Yes, run D1". The go covers T9_s0 + T9_s1 as pre-registered in PREREG_DOSE.md (p 0.5;
smoke, per-tick check, mint, 3,000 steps each, rollouts, replays, the read and the trainfit re-read); not p 0.3 or another dose, a third
seed, other step counts, L2, L3 or a T2 check.
