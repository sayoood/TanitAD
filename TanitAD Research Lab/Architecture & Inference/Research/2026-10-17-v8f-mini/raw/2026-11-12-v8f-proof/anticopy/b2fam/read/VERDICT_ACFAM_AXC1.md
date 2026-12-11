# VERDICT_ACFAM_AXC1 -- ADD177, bars 1-4 (no card name written here)

TIER: families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0. Evidence: MEASURED (ours). Artifacts: RESULT_ACFAM_AXC1.json.

Controls (A3/A4, q3, strategic s1-s9, headway h1-h6 incl. floor): ALL PASS = True.

Bars 1/2/3/4 pass (AXC1 vs RKHI; bar 3 vs CTL) = [False, False, True, False] ; failing [1, 2, 4] ; unknown []

## Bar 3 (no family or headway cell separated worse than CTL; pooled paired interval, B 2,000, bases 0+1)

* AXC1-CTL [PASS]: separated-worse cells: none
* AXC1-RKHI [PASS]: separated-worse cells: none
* AXC1-AXRK4 [PASS]: separated-worse cells: none
* AXC1-AXRK [PASS]: separated-worse cells: none

Headway cells (U unsafe, C contact, F falls-behind rate; higher is worse), lower bound > 0 means separated worse:
* AXC1-CTL: none
* AXC1-RKHI: C
* AXC1-AXRK4 (beside): C
* AXC1-AXRK (beside): none
* floor CTLb-CTL: none

## Contrasts beside (AXC1 minus AXRK4, AXRK), deciding nothing: see dose_cells_beside, dose_contrast_A3A4_beside and dose_contrast2_A3A4_beside in the JSON

