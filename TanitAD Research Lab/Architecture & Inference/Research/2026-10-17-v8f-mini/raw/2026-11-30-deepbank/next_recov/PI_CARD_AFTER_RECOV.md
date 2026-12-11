# PI card after recov_v1 (MM, 2026-12-05 ~05:40Z)

## Where it stands (MEASURED, T1-kin/hb0.2, readout K, grid_p30; `read7/NAMES.json`)
* `H-ST-RECOVERYLABEL-1` (T7 - T6) is **RECOV-NO-GAIN**. Aged tactical track error D +0.062 m [-0.078, +0.234], floor 0.719. All four
  families are NOT-SEPARATED, aged and fresh, STRATEGIC included. The recovery label changed nothing measurable.
* `H-ST-OFFSETREPR-2`: T6 and T7 are both **REPR-BLIND**. The planner head's input at t0 does not carry the offset the model has accumulated,
  before or after the label.
* Sizes (beside cells, MEASURED): aged tactical error 16.6-17.3 m per seed; age cost (aged - fresh) +13.3 m; a perfect relative planner
  started from the carried pose still scores 8.25 m (the pose part). The carried offset at t0 is ~6.5 m and ~6 deg on average, unchanged by T7.

## What the card's outcome map says
T6 BLIND, T7 BLIND, RECOV-NO-GAIN => the next lever is **an input that exposes the odometry/frame mismatch**. That is an architecture change,
so it needs your decision.

## My concern with that lever (read before deciding)
On T1-kin the camera frames are the LOGGED ones. The only trace of the offset is the mismatch between the model's own motion and the
motion the logged frames show. `H-ST-OFFSETOBS-1` (MEASURED) found the offset recoverable almost entirely from that mismatch: the
offset accrued inside the 15-step window, with no fit, explains R2 0.79 (heading), 0.49 (lateral), 0.88 (along). The logged scene
alone explains 0.20 / ~0 / 0.06.
On a real car, and on T2, the frames follow the car's own motion, so this mismatch is about zero, and the drift shows up in the
frames themselves. **A mismatch input would teach a signal that exists only on this tier.** A T1-kin gain from it would not be
evidence of better driving.

## Options
| | what | cost | my view |
|---|---|---|---|
| A | build the mismatch input (own-odometry minus visual-motion residual into the history encoder), new arm pair vs T6 | architecture + launch gate; ~2 x 0.5 GPU-h dev box (ESTIMATED from T6/T7: 17-24 min training each) | only together with a T2 check; not as the next step |
| B | name the pose part a T1-kin tier limit: ADD an aged cell scored relative to the model's own pose (eval doctrine), and aim training levers at the state part | 0 GPU | **recommended**, once the state-part measurement below sizes the state part |
| C | provision T2 (re-perception) so the pose part becomes a real, reachable capability | spend / compute | the only tier where the 8.25 m pose part means something |

## Running now without a decision (zero training, CPU)
`PREREG_STATEPART.md`: how much of the +13.3 m age cost is the STATE part, i.e. the model planning worse even relative to where it
actually is. POSE-DOMINATED => no T1-kin training lever is left on the age cost, and B or C decides. STATE-PART (>= 1 m) => a
reachable, transferable lever exists, and it gets its own card.

## Update 2026-12-05 ~06:25Z: the state-part result is in (MEASURED, `statepart/RESULT_STATEPART.json`)
**STATE-PART** on T6: S +6.56 m [5.62, 7.58] (tactical band; all 30 steps +3.93 m [3.27, 4.63]); all controls pass. The aged error
splits roughly into 8.9 m of carried pose (unreachable on T1-kin) and +6.6 m of worse planning relative to the model's own pose
(reachable, and it would transfer). So B has a real target. Next, zero training: split that +6.6 m into along-track and cross-track
parts, and check how much follows the own speed at t0 differing from the logged speed. That split gets its own card before it is read.

## Update 2026-12-05 ~05:35Z UTC: the split is in (MEASURED, `statepart2/RESULT_STATEPART2.json`)
**ALONG-DOMINATED**: along-track +5.90 m [5.01, 6.86], cross-track +1.35 m [0.95, 1.83]. Half the along excess (R2 0.51) follows
the gap between the model's own speed and the logged speed at t0 (mean absolute gap 1.84 m/s). The reachable part is longitudinal:
after ageing, the model does not recover speed and progress. recov_v1 targeted lateral and heading offsets, so its NO-GAIN does not
test this part.
The programme already trained two speed-recovery labels on the ROLLHIST banks: speed_v1 (RECLAB) and kin_v1 (KINLAB). Both were
read only at T0 and T1, before this aged instrument existed. **Cheapest next step, zero training:** apply this aged state-part
instrument to their banked arms (RL, RK against RH), if aged P30 dumps exist or can be rolled on CPU. If a speed label lowers the along
part there, the lever is a dose or a combination on the T6 lineage. If not, the label route has been tried on the longitudinal part
too, and option B's next lever is a longitudinal input or target design (a PI card of its own).

## The question
A, B or C (B recommended: the reachable part is longitudinal, +5.9 m)?

## DECIDED 2026-12-05 (PI, in chat, verbatim): "B". Recorded in EVAL_DOCTRINE.md (amendment 2026-12-05) and GOALS_AND_CLAIMS.md. Next: the speed-label arms on the own-pose cells (PREREG_STATEPART3.md, CPU only); any training arm needs its own go.

## Update 2026-12-06 06:20Z UTC: the speed-label arms are read (MEASURED, `statepart3/RESULT_STATEPART3.json`)
**SPEEDLABEL-NO-EFFECT**: speed_v1 (RL) - RH on the aged along state part -0.04 m [-0.12, +0.03], floor 0.14 m; kin_v1 and the
own-state addition read the same (beside). All four families NOT-SEPARATED, aged and fresh. Every arm keeps an along state part of
~5.9 m. The card's next lever is a longitudinal input or target design, which is your call. Before writing that card, zero training:
`PREREG_STATEPART4.md` measures how much of the 5.9 m any planner starting from the model's OWN speed (no harder than the humans) could
still recover. The reference starts at the logged speed, so part of the along error may be forced by the carried speed, like the pose.

## Update 2026-12-06 ~06:15Z UTC: STATEPART-4 is in (MEASURED, `statepart4/RESULT_STATEPART4.json`)
**ALONG-REACHABLE**: +5.10 m [4.40, 5.86] of the along part is reachable from the model's own speed; 0.80 m is forced. The model keeps
95 % of its speed gap. The next decision is on its own card: `PI_CARD_LONGITUDINAL.md`.

## Update 2026-12-06 (SPEEDDB, MM)
L1 (speed_v1 on the deep bank, T8) read **SPEEDDB-NO-EFFECT**: +0.0375 m [-0.027, +0.101] against a 1.0 m bar; the speed gap kept is
unchanged (94.67 % vs 94.62 %). Next lever and its question: `PI_CARD_LONGITUDINAL.md`, sections "RESULT of L1" and "Next lever".
