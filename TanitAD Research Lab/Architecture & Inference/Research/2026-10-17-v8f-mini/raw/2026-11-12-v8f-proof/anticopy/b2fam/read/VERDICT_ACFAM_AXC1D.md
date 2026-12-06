# VERDICT_ACFAM_AXC1D -- ADD178, bars 1-4 (no card name written here)

TIER: families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0. Evidence: MEASURED (ours). Artifacts: RESULT_ACFAM_AXC1D.json.

Controls (A3/A4, q3, strategic s1-s9, headway h1-h6 incl. floor): ALL PASS = True.

Bars 1/2/3/4 pass (AXC1D vs RKHI; bar 3 vs CTL) = [False, False, False, False] ; failing [1, 2, 3, 4] ; unknown []

## Bar 3 (no family or headway cell separated worse than CTL; pooled paired interval, B 2,000, bases 0+1)

* AXC1D-CTL [FAIL]: separated-worse cells: LATERAL:yaw_rate_mae_degps, LONGITUDINAL:speed_mae_mps
* AXC1D-RKHI [PASS]: separated-worse cells: none
* AXC1D-AXC1 [FAIL]: separated-worse cells: LATERAL:yaw_rate_mae_degps, LONGITUDINAL:along_mae_m, LONGITUDINAL:speed_mae_mps, TACTICAL:ade_tac_m
* AXC1D-AXRK4 [FAIL]: separated-worse cells: LATERAL:curvature_mae_1pm, LATERAL:yaw_rate_mae_degps, LONGITUDINAL:speed_mae_mps, TACTICAL:joint_err_rate

Headway cells (U unsafe, C contact, F falls-behind rate; higher is worse), lower bound > 0 means separated worse:
* AXC1D-CTL: F
* AXC1D-RKHI: none
* AXC1D-AXC1 (beside): F
* AXC1D-AXRK4 (beside): F
* floor CTLb-CTL: none

## Contrasts beside (AXC1D minus AXC1, AXRK4), deciding nothing: see dose_cells_beside, dose_contrast_A3A4_beside and dose_contrast2_A3A4_beside in the JSON

