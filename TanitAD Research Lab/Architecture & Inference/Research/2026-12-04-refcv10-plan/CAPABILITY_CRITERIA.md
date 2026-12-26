# refcv10 driving-capability criteria (CAP-1 .. CAP-9)

* **Ordered by:** the PI, 2026-12-04 ~21:40Z, with the go for the refcv10 architecture and the S2 arms:
  *"Add criteria reflecting basic driving capabilties"*. The PI named nine:
  1. keeping lane;
  2. lane change;
  3. turning in intersections;
  4. stay in road;
  5. reacting on the leading vehicle in different situations;
  6. reacting on traffic lights;
  7. content and quality of the trajectory fan;
  8. quality of the selected trajectory;
  9. driving in free space without road markings.
* **Written by:** the Master Mind, 2026-12-04, as an addendum to `REFCV10_PLAN.md` (same folder).
* **Status: BARS FIXED BEFORE ANY SLICE DATA.** No capability slice has been computed for any model yet.
  * A change to a slice rule or a bar BEFORE the CAP-0 baseline read is an amendment, logged here with its reason.
  * AFTER CAP-0 is computed, no bar moves (CLAUDE.md, Rule Zero: never move a goalpost after seeing the data).
* **Evidence class of the bars:** HYPOTHESIS (engineering thresholds chosen by the MM), except where a row cites a PUBLISHED or MEASURED anchor.

## 0. How the criteria bind

1. **Every refcv10 read reports all nine.** That covers the S2 arms R10-SCR and R10-BEV, the S3 main run, and the CAP-0 baseline.
   * Each capability is reported **per capability, never pooled** into one score.
   * Each carries its slice n, its estimator and its tier.
   * A capability that cannot be computed is reported as UNAVAILABLE, with the reason and the n. **A missing instrument is a work item, not an omission** (CLAUDE.md four-family rule, item 3).
2. **Labels may use privileged data; inference may not.** Slice rules use the nuPlan map, the logged future, agent annotations and traffic-light states. That is fine for LABELS (PI, 2026-08-03). The model at inference sees vision plus the nav command and measured ego motion only. No slice label is ever an input.
3. **Estimator.** Paired log-cluster bootstrap (B 2000) on the same tokens as PDMS, at both inference seeds (refc samples).
   * vs A1X-C: the S2 guard.
   * vs the logged human future on the same slice: the absolute reading. The human reads 94.55 PDMS on all of navtest (MEASURED, registry §14.6).
   * A lever claim needs a training-seed replicate (H-ESTIM-SEED-1).
4. **Tiers.**
   * **Primary:** NAVSIM v1.1 navtest, non-reactive open loop, the model's own plan tracked (T1-family).
   * **Secondary, PhysicalAI T1 action-closed rollouts:** CAP-5 (via `obstacle.offline`), CAP-6 (via the v7.2 traffic-light goal labels: RED 376 / GREEN 363 / YELLOW 22 / colourless 18 of 4,572 clips, MEASURED, CLAUDE.md), and CAP-7 / CAP-8 on the rollout fan.
   * PhysicalAI has no map, so CAP-1, CAP-2, CAP-3, CAP-4 and CAP-9 are NAVSIM-only.
5. **Two kinds of bar.**
   * **GUARD**, binding from S2: a lever arm must not be **separated worse** than A1X-C on any capability slice with n ≥ 50 (paired CI-hi < 0 at both inference seeds). This is added to the S2 LEVER-PASS guard in `REFCV10_PLAN.md` §4.1.
   * **TARGET**, binding at S3 (refcv10 main run): each capability is reported PASS / FAIL against the bar below.
     * A FAIL is not a footnote. It names the next lever (Rule Zero 1–4).
     * refcv10 is called a capable driver only when R10-DD (≥ 88.1 PDMS) AND every TARGET with n ≥ 50 pass.
6. **Slices with n < 50** are reported **UNDERPOWERED**, with their n and point estimate, and decide nothing.

## 1. The nine capabilities

Each row gives the slice rule (labels), the metrics, the TARGET (S3) and the family it reports under.

### CAP-1 Keeping lane (LATERAL)
* **Slice.** The logged future stays in its starting lane or that lane's successors for the full 4 s, and the nav command is straight or none.
* **Metrics.**
  * Lateral offset of the plan from the lane centreline at 1 / 2 / 3 / 4 s (mean and p95).
  * Heading error to the lane direction.
  * **Unintended lane-departure rate:** the plan's 4 s point lies outside the start-lane corridor or its successors while the human's does not.
* **TARGET.**
  * departure rate ≤ 2.0 %;
  * mean |offset| at 4 s ≤ 0.50 m;
  * p95 |offset| at 4 s ≤ 1.20 m;
  * slice PDMS ≥ human slice PDMS − 6.0.
  * Anchor for −6.0: DD v1 sits 6.45 below the human on all navtest (88.1 vs 94.55).

### CAP-2 Lane change (TACTICAL)
* **Slice.** The logged 4 s point lies in a lateral neighbour of the start lane, not in a successor.
  * Report n separately for left and right.
  * The **false-lane-change control** is CAP-1's slice.
* **Metrics.**
  * Direction agreement: the sign of lateral motion toward the target lane.
  * Completion: the plan's 4 s point is in the target lane, where the human completes.
  * False lane-change rate on the CAP-1 slice.
  * NC and TTC on the slice.
* **TARGET.**
  * direction agreement ≥ 90 %;
  * completion ≥ 70 %;
  * false lane change ≤ 2.0 %;
  * slice NC and TTC each no more than 3.0 points below their all-token values.

### CAP-3 Turning in intersections (TACTICAL + STRATEGIC)
* **Slice.** The logged future enters an intersection lane connector within 4 s with a left or right turn.
  * The control slice is straight through an intersection.
* **Metrics.**
  * Turn direction correct, against the nav command and the human.
  * Exit match: the plan ends on the human's exit lane or connector.
  * DAC on the slice.
  * Turn-minus-straight slice PDMS gap. A1 today: turn 78.99 vs straight 85.55, **−6.6**, MEASURED (`X2_VERDICT.json` `cells`).
* **TARGET.**
  * direction correct ≥ 95 %;
  * exit match ≥ 85 %;
  * slice DAC ≥ 95.0;
  * turn − straight PDMS gap ≥ −3.0.

### CAP-4 Stay in road (LATERAL)
* **Slice.** All tokens, plus each CAP slice.
* **Metrics.**
  * DAC.
  * Off-road rate.
  * Maximum distance outside the drivable area along the plan.
* **TARGET.**
  * DAC ≥ 97.0 on all navtest. PUBLISHED anchors: DD v1 96.2, DDv2 97.9. A1 today: 93.03, MEASURED.
  * DAC ≥ 95.0 in every CAP slice with n ≥ 50.

### CAP-5 Reacting on the leading vehicle, by situation (LONGITUDINAL)
* **Slice.** An agent in the ego corridor within 40 m ahead at t0, or entering it within 4 s.
* **Five situations,** each reported on its own:
  * **(a) steady following:** the lead's |accel| < 1 m/s² throughout;
  * **(b) lead braking:** the lead decelerates ≥ 2 m/s², or stops within 4 s;
  * **(c) stopped lead or queue:** lead speed < 0.5 m/s at t0;
  * **(d) cut-in:** an agent enters the corridor within 4 s;
  * **(e) lead leaving:** it turns away or accelerates out of the corridor.
* **Metrics (distance keeping, the `famext` instrument).**
  * Minimum time gap.
  * Minimum TTC along the plan.
  * Collision.
  * Progress ratio vs the human.
* **TARGET.**
  * (b) and (c): plan-collision rate no higher than the human's own on the slice, and TTC term ≥ 95.0.
  * (a): time gap at 2 s ≥ 1.0 s on ≥ 90 % of tokens.
  * (d): TTC term ≥ 93.0.
  * (e): progress ratio ≥ 0.85, so no needless braking.

### CAP-6 Reacting on traffic lights (TACTICAL + LONGITUDINAL)
* **Slice.** A traffic light controls a lane connector on the ego's path within 40 m ahead at t0 (NAVSIM frame traffic-light states). Split by state: red / yellow / green.
* **Metrics.**
  * **Red-light violation:** the plan crosses the stop line within 4 s while the light is red.
  * Stopping distance to the line.
  * **Green false stop:** plan progress < 50 % of the human's while the human proceeds.
* **TARGET.**
  * red violation ≤ 1.0 %, and no higher than the human's own rate;
  * green false stop ≤ 5.0 %.
* **Secondary.** The same two metrics on the PhysicalAI T1 rollouts of the v7.2 light-labelled clips.

### CAP-7 Content and quality of the trajectory fan (TACTICAL, selection)
* **Slice.** All tokens, plus each CAP slice.
* **Metrics.**
  * **Fan oracle PDMS:** the best candidate, scored. A1 today: 99.65 on the navtrain sample, MEASURED (`FANHEAD_VERDICT.json`), sample only.
  * Share of candidates that are collision-free AND drivable.
  * Coverage: minADE at 4 s, fan to the human.
  * Diversity: endpoint lateral spread and the count of distinct lateral modes.
  * Share of tokens with at least one candidate of PDMS ≥ 0.90.
* **TARGET.**
  * oracle ≥ 97.0 on navtest;
  * safe-candidate share ≥ 60 %;
  * coverage minADE at 4 s ≤ 1.0 m;
  * ≥ 1 good candidate on ≥ 98 % of tokens;
  * at least 2 distinct lateral modes on CAP-2 and CAP-3 tokens.

### CAP-8 Quality of the selected trajectory (all families)
* **Slice.** All tokens, plus each CAP slice.
* **Metrics.**
  * PDMS and its sub-scores.
  * **Selection regret** = fan oracle − selected. A1 today: H 10.09 on the sample, MEASURED.
  * Percentile of the selected plan's PDMS inside its own fan.
  * Comfort and jerk.
  * ADE / FDE to the human: reported, never a bar.
* **TARGET.**
  * regret ≤ 5.0 on navtest;
  * selected percentile ≥ 85th (median over tokens);
  * C = 100.0;
  * plus R10-DD.

### CAP-9 Driving in free space without road markings (LATERAL)
* **Slice.** At t0 the ego is not on the lane graph: it sits in a nuPlan `CARPARK_AREA`, or no lane polygon lies within 2.0 m.
* **Metrics.**
  * NC, DAC and EP on the slice.
  * Slice PDMS.
  * n.
* **TARGET.**
  * DAC ≥ 95.0;
  * NC ≥ 98.0;
  * slice PDMS ≥ human slice PDMS − 8.0.
* **Power.** If navtest gives n < 50, the slice is UNDERPOWERED.
  * The work item is a second source of marking-free scenes (navhard, or a held-out navtrain log set kept out of training by log id). It is named, not invented here.

## 2. Instrument and baseline (work items, in order)

1. **Capability scorecard** (`cap_scorecard`): the slicer and the metrics above.
   * It runs on existing per-token read outputs plus the NAVSIM metric cache and nuPlan maps on the pod.
   * It is built on top of the distance-keeping and STRATEGIC families now being built (`famext`).
   * Tests: analytic controls per capability, a deliberate-regression arm that must go RED, and a mutation check per emitted value.
   * The existing X2 family tables must come out byte-identical.
2. **CAP-0 baseline:** A1 (the X2 dumps, both inference seeds) and the human log on all nine capabilities.
   * It needs **0 training**. It is a re-analysis of the banked X2 read outputs, not a new NAVSIM read.
   * It runs after this file is landed, so every bar above is fixed before any slice number exists.
3. **S2 arms** (R10-SCR, R10-BEV): the CAP GUARD joins LEVER-PASS.
4. **S3:** the TARGETs are reported per capability, and refcv10's capability verdict is the conjunction in §0.5.

## 3. Amendments
(none)
