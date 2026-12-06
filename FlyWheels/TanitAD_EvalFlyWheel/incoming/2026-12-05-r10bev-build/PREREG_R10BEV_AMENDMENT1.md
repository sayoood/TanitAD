# PREREG R10-BEV — AMENDMENT 1: the dose clamp contradicts the sealed dose target (MM 4a3d05, 2026-12-06)

**Status.** Written AFTER the sec. 8 S2.2 calibration and BEFORE any R10-BEV bind, mint, training step or read. It is declared as
post-calibration on purpose: the calibration is the input the dose rule was built to consume, and it showed that two sealed numbers
cannot both hold for this term. Nothing that judges the arm moves. The target (0.10 of the `trunk` gradient), the DOSE-MEAN band
[0.05, 0.15], the controller design (`--r10-bev-share-every 500`, clamp [0.833, 1.167] × w_cal), the five outcomes and their named next
arms, the bars and the read all stay as sealed in `PREREG_R10BEV.md`. This is the same defect, and the same amendment, as
`PREREG_R10WPS_AMENDMENT1.md` (sealed d85583cd, landed edb62ab0). The seal of this file is its sha256 in `PREREG_R10BEV_AMENDMENT1.sha256`.

## 1. The evidence (MEASURED)

* Record: `r10bev_cal_record.json` in this package. sha256 `86e507c0fe7c136c321d37bfa35d2ad60f84769ac64ae701e5eb5a4101a0a925`, equal to
  Thor's `/home/nvidia/r8ns/nt/r10_cal/r10bev_cal_record.json`. It was produced by `r10bev_calibrate.py` on tree 34619d27, through the
  import wrapper after `D-R10-CAL-ENTRY-1`, from A1's step-12,478 `ckpt.pt`. 6 readings; run 16:20–16:35Z, rc 0, wall 908 s.
* The six `r10_bev_sem` trunk shares at the fixed weight 1.0: −0.00061, +0.00038, −0.00009, −0.00030, −0.00056, −0.00070.
  Mean −0.00031, sd 0.00041. The term's trunk gradient norm is 0.37–0.71 against a total of 67–112.
* The sealed solve (target 0.10, outer [0.1, 10]) finds no root inside the range and returns **w_cal 0.1, clipped at the LOWER bound**.
  The predicted share there is −0.00004. Launched as sealed, the arm would start at 0.1 (one tenth of the calibration weight) with the
  controller clamped to [0.0833, 0.117].

## 2. Why this is a contradiction, not a noisy reading

* At every weight in [0.1, 10] the predicted share is ≤ ~0 (−0.00013 at w = 10), far below the DOSE-MEAN band's 0.05. An arm launched as
  sealed is therefore **INVALID-DOSE by construction**, at a cost of ~35–40 Thor-h.
* The sealed INVALID-DOSE next arm ("re-calibrate on 12 readings and relaunch") cannot close it under the sealed bound. With the clamp
  lifted, the same solve on each reading's own triple needs w = 130.6 / 54.2 / 71.4 / 38.7 / 51.5 / 45.3. All six are above 3.8 times the
  clamp.
* On the mean triple the predicted share at w = 1 / 10 / 30 / 50 is −0.00035 / −0.00013 / 0.022 / 0.070.
* **The cause is the model family, not this head.** A1X-C's own grad-share telemetry (`/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0/metrics.jsonl`,
  steps 18,700 and 24,950, MEASURED) shows every auxiliary term near zero on the trunk at weight 1:
  * `tac_v6` +0.00018 and −0.00031 (norm 0.35–0.41 against 91–132);
  * `map_hires` exactly 0.0;
  * the rest 0.9998–1.0003.

  The [0.1, 10] range and K2DC02cl's narrow [2.5, 3.5] came from refcv9, whose map term did reach the trunk (INHERITED). In the A1 lineage
  a 10 % trunk share needs a weight of order 50–100. R10-WPS reads the same: w_cal 93.4.

## 3. The amendment

**A1. The outer bound of the R10-BEV dose solve is [0.1, 1000].** 1000 is a numerical guard, not a dose choice: the solve is unclamped at
59.31 for every ceiling from 100 to 10,000 (MEASURED, same tool).
* w_cal and its clamp are RE-DERIVED from the **same six banked readings** by the unchanged `r10bev_calibrate.calibrate()` with
  `outer=(0.1, 1000)`, the sealed [0.833, 1.167] × w_cal rule and 3 significant digits. There is no new GPU reading.
* Tool: `r10bev_rederive.py`. Its control must first reproduce the banked record exactly under the sealed bound (w_cal 0.1, clipped lo,
  the same `launch_gate__R10B_DOSE_CAL`).
* Result (MEASURED, `r10bev_cal_record_A1_derived.json`): **w_cal = 59.31 → "59.3"; clamp "49.4,69.2"**; predicted share 0.100; not clipped.
* `_R10B_DOSE_CAL = {"w": "59.3", "bounds": "49.4,69.2"}` and the argv are written from the DERIVED record, in the same commit as this
  amendment. Both records are banked in the repo.
* Reachability: neither the trainer nor the controller caps the weight. `map_dose_ctl.parse_bounds` requires only 0 < LO ≤ HI, finite;
  `bev_dose_ctl` has no ceiling. The 0.1–10 range lived only in `r10bev_calibrate.py` `OUTER`.

**A2. An added G-LIVE control (at mint, before launch), the same as R10-WPS's A2.** The trainer clips the global gradient norm at 10.0
(`refc_v3_train.py:12331`). That clip is active on every step: the trunk alone reads 67–112. On one batch, at the initial weight w_cal and
with the term at 0, report:
1. the global pre-clip gradient norm;
2. the BEV head's share of the global squared norm.

If the head's share is **> 0.5**, the arm does not launch until an Amendment 2 records the MM's decision. At ≤ 0.5 it launches, and both
numbers are reported beside the read. G-LIVE's existing check (`dcb_w_eff` inside the S2.3 bounds) is unchanged.

**A3. The sealed INVALID-DOSE next arm keeps its form** (re-calibrate on 12 readings and relaunch), now under the amended outer bound,
where it can act.

## 4. What does NOT change

The target 0.10; the `trunk` group; the controller and its every-500 cadence; the [0.833, 1.167] × w_cal clamp rule; the DOSE-MEAN band and
its read; LEVER-PASS, the CAP GUARD, NULL / ADVERSE / FAIL-BUILD / INVALID-DOSE and their named next arms (ADVERSE's "a lower BEV dose
target" stands); the read against A1X-C; the replicate rule.

## 5. What not to conclude

* A weight of 59.3 is not "59 times more BEV supervision than planned". The plan registered a 10 % trunk share, and this is the weight that
  gives it on this model. The 0.1–10 range was a guard copied from a model where the share came cheaply.
* It does not show that 10 % is the right share. That is what the arm tests, and ADVERSE has a named next arm (a lower target).
