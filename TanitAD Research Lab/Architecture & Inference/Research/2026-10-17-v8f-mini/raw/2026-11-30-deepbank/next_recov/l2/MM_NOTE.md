# MM note on L2_SURVEY.md (2026-12-06)

The survey left open whether a LEVEL arm was ever trained. It was: the register (tip a67e229a, `Project Steering/GOALS_AND_CLAIMS.md`)
holds H-LEVELHEAD-1 (arm CL, read 2026-11-05) and H-LEVELHEAD-2 (arms CLR, LLR). MEASURED there, T0 sensitivity read: O-INSENSITIVE at both
seeds in all three arms; a +3 m/s shift of O's level input moved the plan's mean speed over 0-3 s by -0.00043 / +0.00051 (CL),
+0.0005 / +0.0021 (CLR) and +0.0160 / +0.0049 m/s (LLR, token wiring); v_hat tracking PARTIAL (R2 0.780). So option (a) of the survey,
`--level-head on`, is a measured failure as a speed lever, and the survey's "smaller option" is not offered.
Next step taken: PREREG_PRIORSPLIT.md (does O's residual correct the frozen prior's own-speed carry at all?), instrument in priorsplit/.

## 2026-12-07 MM check of L2_PRIOR_PATH_SURVEY.md (Sonnet, read-only)
Three load-bearing claims re-read from source by the MM, MEASURED-FROM-SOURCE:
* P10Prior.forward = `base + net(standardise(f8)).reshape(-1, k, 2) + ym` with weights frozen (`requires_grad_(False)`), v8f_mini.py:327-364.
* `base` = `kdx_base(kin3)`, a kd_x path from (v0, a0, steer0) on the 30 x 0.2 s grid, v8f_mini_data.py:390-401. It is built in the data path from logged kin3, outside the model, so no head can move it.
* The level head's label is the logged speed NOW, `kin3[:, 0]`, v8f_mini_train.py:2294-2300. So v_hat is a current-speed estimate, never a target.
Consequence for the L2 card: own-speed carry sits in `base` (kinematic extrapolation at v0, a0) plus a frozen MLP correction. Option A (speed into p10f) reaches only the MLP part, needs a new future-speed label and a rebuild of 5 of 8 features. Option B (vision-only dv_hat * t_k along the heading, zero-init, after upsample_prior(p30) + res) bypasses O and the prior; the survey ranks it smaller (~8 touch points) and less likely to be ignored (HYPOTHESIS). B is the card's candidate; it is an architecture change, so it goes to the PI after D1 and PRIORSPLIT report.
