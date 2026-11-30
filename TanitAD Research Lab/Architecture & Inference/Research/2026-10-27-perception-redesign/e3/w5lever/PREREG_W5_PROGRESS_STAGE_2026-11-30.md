# PRE-REGISTRATION: the committed lever if E3 fails W5 (ego-only floor): refcv9's own frozen progress stage (H2cn9)

**MM 4a3d05, 2026-11-30 ~03:40Z.** Written BEFORE E3's final read; no E3 number exists. Register row: `H-R9-W5-LEVER-1`. The instrument it depends on: `H-R9-W5-FLOORCLOCK-1` (landed 3413bf04).

## 1. Why

* **W5** (`REFCV9_DESIGN.md` §5.2, binding, PI): refcv9 must be separated BETTER than the EGO-ONLY FLOOR on `ade_m` and on each family's primary row, at inference seeds 0 and 1.
  * §5.4 commits only *"W4 or W5 FAIL → reported FIRST, no ship request"*. That is a reporting rule with no lever. This document adds the lever (Rule Zero).
* **The risk is MEASURED** (`H-R9-W5-FLOORCLOCK-1`): D1 − corrected-clock floor (T1, DEV 2,397 windows / 70 episodes, seeds 0 / 1).
  * `ade_m` +0.0168 / +0.0148: NOT separated better.
  * `LON_speed_mae` +0.030: separated WORSE.
  * LATERAL heading and TACTICAL lat-correct are separated BETTER.
  * ⇒ The deficit is LONGITUDINAL, the speed profile at ≤ 2 s.
* **Why refcv8 passed and refcv9 may not.**
  * refcv8's own RAW output is also worse than the floor: `ade` +0.0233 / +0.0262, separated (unshifted clock; the D1-W5 agent's calibration).
  * Its W5 PASS (`H-R9-ANTICHEAT-REF-1`) was refcv8 + **H2cn**, a frozen post-hoc PROGRESS stage. It holds per-surface progress heads that re-time the planner's path along its arc: 67,332 / 67,590 params, fitted on 297 FRESH clips disjoint from eval139 (`REG-R8-H2CN-STAGE-1`, stage sha256 `f293b7bd…6f32`).
  * REFCV9_DESIGN scores refcv9 RAW; H2cn is "reference only" (:250, :377).
  * ⇒ refcv9 is asked to beat, raw, a floor that refcv8 beat only with a fitted progress stage.

## 2. The lever: H2cn9

* **What.** The SAME stage recipe as refcv8's shipped `H2CN_DEPLOY8` (`R8-SHIP-H2CN-1`), refit on E3-final's own outputs:
  * builder `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/h2cn_freeze.py` and the `l1c_h2cn_confirm.py` fit exactly (S2 wd 0.1 / 27 epochs; S6 wd 0.1 / 19 epochs; the same input features);
  * the same 297-clip FRESH split, on the corrected pose clock.
  * ⛔ No hyperparameter is chosen from any eval139 number.
* **Freeze before reading.** The fitted stage is frozen and its sha256 REGISTERED (as `REG-R8-H2CN-STAGE-1` was) before any eval139 output of the staged arm exists.
* **Read** (the sealed E3 instruments, the same windows, inference seeds 0 and 1):
  * W5: refcv9 + H2cn9 vs the corrected-clock floor;
  * FAM-1: refcv9 + H2cn9 vs refcv8;
  * W1 / W2: refcv9 + H2cn9 vs refcv8 + H2cn (the §5.2 reference).
  * ⛔ **The RAW refcv9 read stays THE verdict as written.** A raw W5 miss is reported FAILED first. H2cn9 is the lever arm, read beside.
* **PASS** = W5's `ade_m` and every family-primary row separated better than the floor at both seeds, with no FAM-1 row outside its rule or margin.
  * Then ⛔ the **PI decides** whether the refcv9 deliverable carries a progress stage, as refcv8's did. The design currently says it does not.
* **FAIL** ⇒ the planner's short-horizon longitudinal output cannot be repaired post hoc. The next lever is TRAINED:
  * the planner's progress as a RESIDUAL over the ego-kinematic prior (`ha0_ext_pose`, the floor's own RESIDUAL parametrisation), in a decayed branch from E3's final (D1 schedule).
  * That is an architecture change and a PI decision.

## 2a. Amendment: W1 also triggers this lever (MM 4a3d05, 2026-11-30 ~05:00Z, BEFORE any E3-final number)

**Why.** The W1 / W2 clock fix (`H-R9-W12-CLOCK-1`) made the first corrected-clock W1 / W2 read possible. Its smoke read W1 as FAILING on E2's DEV windows, and the measured lever for that row is the same progress stage.

* **MEASURED** (`r9_e3_w12.py --b-gt-from-a`, E2 K2DC02 vs refcv8 + H2cn on the corrected GT, T1, DEV 70 episodes, 927 FD / 333 MD compliant windows; one training run; paired episode-cluster bootstrap over episodes; inference seeds 0 / 1; raw CI, then the conservative CI):

| row | seed 0 | seed 1 | reading |
|---|---|---|---|
| FD (false decelerations, lower is better) | +0.0496 [0.0050, 0.0999], cons [0.0060, 0.1009] | +0.0518 [0.0094, 0.1018], cons [0.0104, 0.1028] | separated WORSE ⇒ W1 fails |
| MD (missed decelerations, lower is better) | −0.0901 [−0.1712, −0.0062] | −0.0991 [−0.1837, −0.0136] | separated better ⇒ W2 passes |

* refcv9 at E2 decelerates too often and misses fewer decelerations: a cautious longitudinal bias.
* **refcv8's own measured effect on the same windows** (unshifted GT, `hold_r9_w12_clock/agent/clock_E2K2DC02_s0.json`):
  * the H2cn stage took FD from **0.151 to 0.068** (−0.083);
  * it cost MD **0.419 → 0.476** (+0.057).
  * ⇒ The progress stage is the largest measured lever on FD (Rule Zero 5), with a measured MD cost.
* ⚠️ Indicative only. E2 is one training run at 6,000 steps on DEV; E3's raw read is THE verdict.

**The amendment.**
* **Trigger:** E3's raw read FAILS **W5 or W1**. Section 2's freeze-before-read and read rules are unchanged.
* **PASS** = on refcv9 + H2cn9, at both seeds:
  * every bar that triggered the lever passes as written;
  * W1 and W2 on the conservative reading (`H-R9-W12-CLOCK-1`);
  * W5 as in section 2;
  * and no FAM-1 row outside its rule or margin.
* **Disclosed risk:** the stage cost refcv8 +0.057 MD. W2's non-inferiority guard catches the same on refcv9. refcv9's E2 MD lead over the baseline (−0.090 / −0.099) is the room it has.
* **FAIL:** unchanged (section 2): a TRAINED progress residual, which is an architecture change and a PI decision.
  * If the PI funds it, E3's stable-phase capture at step 60,500 (`PREREG_FAM1_LATERAL_LEVER` section 3a) is an admissible branch source for it.
* ⛔ **The deliverable question now covers W1 as well as W5.** Whether refcv9 may ship with a progress stage, as refcv8 did, is the PI's decision. It is asked now, before E3's read, because both rows may need it.

## 3. Build status and cost

* **Inputs.** Whether H2cn's fit rows come from battery-dump fields alone, or need model-internal features that require a roll, is determined by the build (`h2cn_freeze.py` inputs).
* **Cost, if a roll is needed:** E3-final on the 297 fresh clips is about 2-3 Thor-h (ESTIMATED from D1's ~82 min per arm on eval139's 139 clips). The fit and freeze run on CPU. The W5 / FAM-1 re-read is a CPU pass over E3's banked eval139 dumps with the stage applied, if the stage is a post-hoc re-timer on the dump (likely; confirm).
* ⛔ **Not built, not launched.** It triggers on an E3 W5 FAIL. Any Thor time needs a PI go.

## 4. Evidence class

* **MEASURED:** the D1 preview (T1, DEV, indicative: one training run, an early branch, DEV only) and the refcv8 facts (register rows cited).
* **HYPOTHESIS:** that a progress stage repairs refcv9's short-horizon longitudinal deficit as it did refcv8's.
