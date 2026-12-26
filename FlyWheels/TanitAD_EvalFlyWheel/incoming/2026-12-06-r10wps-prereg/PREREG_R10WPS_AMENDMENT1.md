# PREREG R10-WPS — AMENDMENT 1: the dose clamp contradicts the sealed dose target (MM 4a3d05, 2026-12-06)

**Status.** Written AFTER the sec. 2 / S2.1 calibration and BEFORE any R10-WPS training step, mint or read. It is declared as
post-calibration on purpose: the calibration is the input the dose rule was built to consume, and it showed that two sealed numbers
cannot both hold for this term. Nothing that judges the arm moves: the target, the DOSE-MEAN band, the five outcomes, LEVER-PASS, the
CAP GUARD, the read and the replicate rule stay exactly as sealed in `PREREG_R10WPS.md`. The seal of this file is its sha256 in
`PREREG_R10WPS_AMENDMENT1.sha256`, written in the same commit.

## 1. The evidence (MEASURED)

* Record: `r10wps_cal_record.json` in this package. sha256 `4df5cbfbda996eec58b793fc639fca02459ed7be19fb4ea4708a8b448c8f0f86`,
  equal to Thor's `/home/nvidia/r8ns/nt/r10_cal/r10wps_cal_record.json`. It was produced by `r10wps_calibrate.py` on tree 34619d27,
  from A1's step-12,478 `ckpt.pt`, 6 readings, the waiter's run of 2026-12-06 16:05–16:20Z (rc 0, wall 921 s).
* The six `r10_wps` trunk shares at the fixed weight 1.0: −0.00033, −0.00033, −0.00054, +0.00005, +0.00052, +0.00070.
  Mean 1.18e-5, sd 5.0e-4. The term's trunk gradient norm is 0.27–0.37 against a trunk total of 67–112.
* The sealed solve (`map_dose_ctl.solve`, target 0.10, outer [0.01, 10]) returns **w_cal 10.0, clipped at the upper bound**. The
  predicted share there is **0.00056**.

## 2. Why this is a contradiction, not a noisy reading

* The sealed DOSE-MEAN band (S2.3) requires the in-run mean share in [0.05, 0.15]. At every weight the clamp allows (≤ 10), the
  predicted share is ≤ 0.00056. An arm launched as sealed is therefore **INVALID-DOSE by construction**, at a cost of ~35 Thor-h.
* The adopted INVALID-DOSE next arm ("re-calibrate on 12 readings") cannot close it. With the clamp lifted, the same solve on each
  reading's own triple needs w = 64.6 / 66.1 / 87.9 / 102.4 / 109.9 / 117.5 (MM, `C:/Users/Admin/r10fill/wps_unclamped_solve.py`).
  Every reading needs more than six times the clamp, so no number of readings brings the solve inside it.
* On the mean triple the predicted share at w = 10 / 30 / 50 / 100 is 0.00056 / 0.0097 / 0.029 / 0.113.
* The clamp's upper end (10) was set for R10-BEV ("10 = TransFuser's weight", `r10bev_calibrate.py` `OUTER`) and copied to R10-WPS.
  The WPS term's gradient is about 300 times smaller than the total, so a TransFuser-scale ceiling cannot reach a 10 % share.

## 3. The amendment

**A1. The outer bound of the R10-WPS dose solve is [0.01, 1000].** 1000 is a numerical guard, not a dose choice: the solve is
unclamped at 93.4 for every ceiling from 100 to 10,000 (MEASURED, same tool). w_cal is RE-DERIVED from the **same six banked readings**
by the unchanged `r10wps_calibrate.calibrate()` with `outer=(0.01, 1000)`. There is no new GPU reading. Tool:
`r10wps_rederive.py` in this package. Before it writes anything, its control must reproduce the banked record exactly with the sealed
bound (w_cal 10.0, clipped hi, the same `launch_gate__R10W_DOSE_CAL`).
* Result (MEASURED, `r10wps_cal_record_A1_derived.json`): **w_cal = 93.42 → "93.4" (3 sf)**, predicted share 0.100, not clipped.
* `_R10W_DOSE_CAL = {"w": "93.4"}` and `--w-r10-wps 93.4` are written from the DERIVED record when the R10-WPS pins are filled.
  Both records are banked in the repo.

**A2. An added G-LIVE control (at mint, before launch).** The trainer clips the global gradient norm at 10.0
(`refc_v3_train.py:12331`), and the trunk alone already reads 67–112, so clipping is active on every step. A large term weight also
scales the WPS heads' own gradients. On one batch, with the term at w_cal and with the term at 0, report:
1. the global pre-clip gradient norm;
2. the WPS heads' share of the global squared norm.

**Committed reading:** if the heads' share of the global squared norm is **> 0.5**, the arm does **not** launch until an Amendment 2
records the MM's decision. The reason: the clip would then mostly rescale the rest of the model, which is a confound beyond the lever.
At ≤ 0.5 the arm launches, and both numbers are reported beside the read.

**A3. If the in-run DOSE-MEAN still misses the band** (the arm is INVALID-DOSE under S2.3), the named next arm is sec. 2's alternative:
the P4 controller ON for `r10_wps`, initial weight w_cal, band [0.05, 0.15], damping 0.5, upper clamp 1.167 × w_cal. It replaces the
"re-calibrate on 12 readings" arm, which sec. 2 of this amendment shows cannot help.

## 4. What does NOT change

The target share 0.10; the DOSE-MEAN band [0.05, 0.15]; the six in-run reading rows (S2.2); the bars, outcomes and predictions of
sec. 2–3; the read (S4); the replicate rule; the order (R10-WPS trains after R10-SCR and R10-BEV). R10-BEV's calibration and bounds are
not touched by this amendment.

## 5. What not to conclude

* The tiny share is not evidence that the WPS supervision is useless. It says the term's gradient on the trunk is small at weight 1,
  so the sealed design needs a weight near 93 to give it the planned 10 % voice.
* A weight of 93.4 is not "93× more WPS". It is the weight at which the term takes 10 % of the trunk gradient, the same share R10-BEV
  is dosed to.
