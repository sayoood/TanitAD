# PREREG R10-BEV — AMENDMENT 2: the INVALID-DOSE re-calibration reads the trained head, from the stopped run's own controller rows (MM 4a3d05, 2026-12-07 ~21:48Z; timestamp corrected at 21:52Z, first seal 704f9ef2 carried a wrong time)

**Status:** written and sha256-sealed BEFORE the MM reads the stopped run's controller rows after step 17,000. Rows up to 17,000 (10 firings) were read at ~15:00Z for the stop decision; they are the "seen" part and are named below.

## Why an amendment is needed (MEASURED)
* R10-BEV (`nt-r10bev-s0`) ran 12,478 -> 19,901 with w_cal 59.3, clamp [49.4, 69.2] (Amendment 1). Its DOSE-MEAN over the 8 readings after the first 2 firings (steps 13,500-17,000) is **0.330**, outside the sealed band [0.05, 0.15]. The PI stopped it (2026-12-07, "Stop it, start R10-SCR (Recommended)"); outcome INVALID-DOSE (projected), an ops outcome (sec. 1 S2.4), not a refutation.
* **Cause:** the sealed calibration (S2.2, Clarification 1, Amendment 1) read six shares at w = 1.0 on the WARM-RESTART state, where the BEV head is freshly initialised. Those shares were −0.0006 … +0.0004 (noise around 0), and w_cal 59.3 was a ~60x extrapolation of the share curve from them. In-run, once the head trains, the same weight gives a far larger share (0.035 at the first firing, 0.18-0.68 from the third). A fresh head is not the state the dose is held in.
* The sealed next arm (S2.4, kept by Amendment 1 A3): **"re-calibrate on 12 readings and relaunch."** It does not say on which state. This amendment fixes that, and nothing else.

## A1. The 12 readings are the stopped run's LAST 12 in-run controller readings
* Source: Thor `/home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/metrics.jsonl`, rows carrying `dcb_w_before`; the firings are every 500 steps from 12,500.
* Take the **last 12 firings** logged before the stop. The first 2 firings (12,500 and 13,000) are excluded whatever happens, as in the DOSE-MEAN rule. If fewer than 12 firings remain after that exclusion, use all that remain and report the count (no new GPU reading is taken).
* Each reading's triple is recovered with the UNCHANGED `map_dose_ctl.recover(norm_r10_bev_sem, norm_total, proj_r10_bev_sem, w_before)` from the logged `dcbp_trunk_*` fields.
* w_cal = `solve(0.10, mean(a1sq), mean(a1b), mean(B2), 0.1, 1000)` (Clarification 1 form, Amendment 1 outer bound), rounded to 3 significant digits; clamp = [0.833, 1.167] x w_cal, each to 3 significant digits.
* Report: every reading (step, w, share, triple, its own solo solve), the mean triple, w_cal, the clamp, the predicted share at w_cal on the mean triple, and the mean of the per-reading shares at w_cal.
* Tool: `rederive_inrun.py` (zero GPU). Its control must reproduce every logged `dcb_share_read` from the recovered triple at `dcb_w_before` to 1e-6.

## A2. Seen before sealing (stated so it cannot be hidden)
* The 10 firings to step 17,000 were read. On the 8 after the first two, the same procedure gives w_cal 21.8 (clamp [18.2, 25.4]); on all 10, 20.4. These are NOT the sealed calibration: A1's last-12 window decides.

## A3. A gate on the relaunch, before Thor time is spent
* The predicted share at the new w_cal on the mean triple must lie in [0.05, 0.15], and the mean of the per-reading shares at w_cal must lie in [0.05, 0.15]. Otherwise no relaunch; the MM writes the cause and the next arm.

## A4. Nothing that judges the arm moves
The target 0.10; the `trunk` group; the controller, its every-500 cadence and its single-reading action; the [0.833, 1.167] x w_cal clamp rule; the DOSE-MEAN band [0.05, 0.15] and its window (after the first 2 firings); LEVER-PASS, the CAP GUARD, the metric guard, NULL / ADVERSE / FAIL-BUILD / INVALID-DOSE and their named next arms; the control A1X-C; the read rules (incl. the MM ruling of 2026-12-07 that every R10 arm is read at A1X-C's read step). The relaunch starts again from A1's step-12,478 `ckpt.pt` (same init as A1X-C), not from the stopped run.

## A5. What the relaunch still needs
* A launch-gate PASS at a commit whose `_R10B_DOSE_CAL` and argv carry the new w_cal and clamp (G-DVB), and a PI cost approval for the relaunch's Thor hours (the 2026-12-06 approval was for the first launch).
* Thor is running R10-SCR (PI 2026-12-07); the relaunch queues behind it.

## A6. R10-WPS (same controller design, w_cal 93.4 from a fresh-head calibration, INHERITED from its Amendment 1)
* Same defect class expected. Before its launch: one of (a) a short warm-up and then its calibration on the trained head, or (b) the ratio measured here applied as a prior and checked by its own in-run DOSE-MEAN. Decision recorded in an R10-WPS amendment before its launch; not decided here.
