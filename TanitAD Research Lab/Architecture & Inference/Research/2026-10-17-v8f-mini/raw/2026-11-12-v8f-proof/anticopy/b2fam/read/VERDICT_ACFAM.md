# VERDICT_ACFAM -- ADD156 and ADD174, bars 1-4 and proposed names

TIER: families T1-kin/hb0.2 (diagnostic, never driving performance); A3/A4 T0. Evidence: MEASURED (ours). Artifacts: see RESULT_ACFAM.json.

Controls (A3/A4, q3, strategic s1-s9, headway h1-h6): ALL PASS = True.

## Proposed names

* **ADD156 RKHI: ANTICOPY-FAIL-A4**  bars 1/2/3/4 pass = [False, True, True, False]
* **ADD156 RKLO: ANTICOPY-FAIL-A4 (own name for RKLO, beside)**  bars 1/2/3/4 pass = [False, True, True, False]
* **ADD174 AXRK: AUXIMAG-FAIL-NOTLEARNED**  bars 1/2/3/4 pass = [False, False, True, False]
* **ADD174 AX1: AUXIMAG-FAIL-NOTLEARNED**  bars 1/2/3/4 pass = [False, False, True, False]

## Bar 3 (no cell separated worse than CTL; pooled paired interval, B 2,000, bases 0+1)

* RKHI-CTL: separated-worse cells in LONGITUDINAL/LATERAL/TACTICAL/STRATEGIC cell tables: none
* RKLO-CTL: separated-worse cells in LONGITUDINAL/LATERAL/TACTICAL/STRATEGIC cell tables: none
* AXRK-CTL: separated-worse cells in LONGITUDINAL/LATERAL/TACTICAL/STRATEGIC cell tables: none
* AX1-CTL: separated-worse cells in LONGITUDINAL/LATERAL/TACTICAL/STRATEGIC cell tables: none
* AXRK-RKHI: separated-worse cells in LONGITUDINAL/LATERAL/TACTICAL/STRATEGIC cell tables: none

Headway cells (U unsafe rate, C contact rate, F falls-behind rate; higher is worse), lower bound > 0 means separated worse:
* RKHI-CTL: none
* RKLO-CTL: none
* AXRK-CTL: none
* AX1-CTL: none
* AXRK-RKHI: C
* floor CTLb-CTL: none

Observation, beside only (the card's bar 3 reads against CTL): AXRK-RKHI headway cell C D +0.0031, interval [+0.0007, +0.0065] has its lower bound above 0; the engine reads it INSIDE-SPREAD; AXRK-CTL on the same cell is [-0.0007, +0.0072].
RKLO-CTL LATERAL yaw_rate_mae_degps reads BETTER (D -0.0885, [-0.1880, -0.0166]); no other cell is separated either way. Floor CTLb-CTL (seed 0) sits beside every cell in RESULT_ACFAM.json.

## Bars 1, 2, 4 (from READ_A3A4.json, T0)

* ADD156 RKHI (plain bin): bar1 False, bar2 True, bar4 False
* ADD156 RKLO (plain bin): bar1 False, bar2 True, bar4 False
* ADD174 AXRK_vs_RKHI_bar4 (near bin): bar1 False, bar2 False worse cells L1|k10|lead_gap, bar4 False
* ADD174 AX1_vs_CTL_bar4 (near bin): bar1 False, bar2 False worse cells L1|k5|lead_gap, L1|k10|lead_gap, bar4 False

## Floor fix

hw_floor rc 2: control h2 (planted 0.5 m/s advance must read WORSE on U) had spread_max NaN because --spread-seeds 0 gives one seed, so no spread; rerun with --spread-seeds 0,1 (spread arm AC_CTL, pairs seed 0 only) -> hw_floor2, all six controls PASS. Arguments only, engine unedited.

