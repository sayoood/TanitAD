# PREREG R10-BEV — pre-data clarification 1 (MM 4a3d05, 2026-12-05; no R10-BEV training step, label or read exists)

**Scope:** one sentence of the sealed card's sec. 8 S2.2. The sealed card's git blob is `f40878bd4ccfc2d809d228532c0653ab520a61fa`, pinned as `launch_gate._R10B_PREREG_BLOB`. **No bar, outcome, target, bound rule or validity check changes.**

**Sealed text.** "w_cal = the controller's own `solve` at target 0.10 from (s_cal, 1.0)."

**Why it is under-specified.**
* The controller's `solve` (`map_dose_ctl.solve`, imported unchanged by `bev_dose_ctl.py`) takes the controller's recovered triple `(a1sq, a1b, B2)` (`map_dose_ctl.recover` at the reading's weight), not a share.
* The share at a fixed weight is one nonlinear function of that triple. A root cannot be computed from s_cal alone.

**Reading adopted (the controller's own input, averaged).**
* w_cal = `solve(0.10, mean(a1sq), mean(a1b), mean(B2), 0.1, 10)` over the six readings' recovered triples at w = 1.0.
* This is what one firing would compute if its one-batch reading noise were averaged out over six batches. That noise is the defect `H-R9-E2-DOSECTL` measured.
* `solve`'s own clamp to the nearer end, when no root lies in [0.1, 10], IS the sealed clip, and it is reported.

**Reported beside it:**
* s_cal (the mean of the six shares);
* the share the mean triple predicts at w = 1.0 (they differ only by the share's nonlinearity in the triple);
* the predicted share at w_cal;
* all six readings and their sd.

**Implementation.** `stack/scripts/r10bev_calibrate.py::calibrate` (tests `stack/tests/test_r10bev_calibrate.py`, 10 pass on a toy model, Thor CPU). Lands with the R10 stack merge.
