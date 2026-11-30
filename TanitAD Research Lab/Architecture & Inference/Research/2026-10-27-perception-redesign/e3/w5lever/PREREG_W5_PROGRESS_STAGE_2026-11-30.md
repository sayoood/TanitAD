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

## 3. Build status and cost

* **Inputs.** Whether H2cn's fit rows come from battery-dump fields alone, or need model-internal features that require a roll, is determined by the build (`h2cn_freeze.py` inputs).
* **Cost, if a roll is needed:** E3-final on the 297 fresh clips is about 2-3 Thor-h (ESTIMATED from D1's ~82 min per arm on eval139's 139 clips). The fit and freeze run on CPU. The W5 / FAM-1 re-read is a CPU pass over E3's banked eval139 dumps with the stage applied, if the stage is a post-hoc re-timer on the dump (likely; confirm).
* ⛔ **Not built, not launched.** It triggers on an E3 W5 FAIL. Any Thor time needs a PI go.

## 4. Evidence class

* **MEASURED:** the D1 preview (T1, DEV, indicative: one training run, an early branch, DEV only) and the refcv8 facts (register rows cited).
* **HYPOTHESIS:** that a progress stage repairs refcv9's short-horizon longitudinal deficit as it did refcv8's.
