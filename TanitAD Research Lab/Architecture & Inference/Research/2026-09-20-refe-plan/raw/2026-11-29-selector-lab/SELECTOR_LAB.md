# SELECTOR LAB (descriptive; no rule adopted; MM pre-registers before any navtest decision read)

Evidence: MEASURED, CPU-only. T1 = navtest, C1 64-proposal harness-exact table, 12,146 tokens / 136 logs (`vetodiag.py` loaders; control: argmax match 12,146/12,146, ship PDMS 92.5548). T0 = navtrain 185-log cache, 11,813 tokens, out-of-fold, rebuilt-cache labels (approximate, not harness-exact; control: C1 zeroed picks = HEADDIAG_DS_T0 n_zeroed). Estimator for every CI: paired log-cluster bootstrap, 10,000 draws, seed 20260927 (T1 136 logs, T0 185 logs), 95 % percentile. Artifacts: `PART_A.json`, `PART_B.json`, `PART_C.json`, `SELECTOR_LAB.json` (all under `E:/Projects/TanitAD-artifacts/selector_lab/`); code `lab_common.py`, `partA.py`, `partB.py`, `partC.py`.
Anti-snooping: Part C was tuned and scored on navtrain only; **no navtest PDMS was computed for any tuned rule**. Parts A and B are descriptive navtest decompositions/ceilings (like FILTER_ORACLE). Inference-admissible inputs only for rules: C1 logits.

## Headline
1. **Top 3 scene types by points lost (T1, cmd x speed, points of the 92.555 aggregate; oracle = best-of-64 99.353, total regret 6.798):** STRAIGHT/MID 2.485 [2.103, 2.904] (37 % of regret), TURN/MID 1.261 [0.977, 1.551] (19 %), TURN/SLOW 0.945 [0.692, 1.229] (14 %). On T0 the same two lead (STRAIGHT/MID 1.426, TURN/SLOW 0.971, TURN/MID 0.904). Mid-speed (4-9 m/s) STRAIGHT+TURN = 55 % of T1 regret. Regret by cause (T1): NC/DAC zeros 2.72, EP shortfall 2.64, TTC/C 1.41, NC-partial multiplier 0.03. EP shortfall is mostly SPEED (pick covers <85 % of the best proposal's arc): 2.01 of 2.51 points; PATH 0.40; other 0.10.
2. **B, veto unlock at gamma=0 (T1 ceiling, oracle checker NC&DAC):** +2.823 [2.370, 3.305] (vs +2.340 [1.927, 2.791] with agg32, control reproduced exactly). With realistic checker errors (i.i.d. per proposal, 5 seeds) at gamma=0, checker NC&DAC: e_miss 0.1 -> +1.50 (e_fa 0), +1.37 (e_fa 0.2); e_miss 0.25 -> +0.78 / +0.62; e_miss 0.5 -> +0.22 / 0.00. **The tempered ranking only pays when the checker misses almost nothing:** at e_miss 0.25 agg32 (+0.86) and gamma 0.25 (+0.94) beat gamma 0 (+0.78); gamma=0 also trades DAC (-0.30 at e_miss 0.5). Without a veto, tempering alone is not a gain (T1 ranking-only dPDMS: g=0.5 -0.06, g=0 -0.37, p_ep only -3.5).
3. **C, navtrain rules with CI-lo > 0:** only **R4a conservative switch on tempered agg32** (gamma=0.25, delta=0.005 in fold 0): dPDMS +0.117 [+0.019, +0.222], switch rate 8.8 %, no NC/DAC/TTC/EP/C separated worse, **but DDC separated worse (-0.110 [-0.202, -0.020]; DDC is not in PDMS)**; strict criterion (incl. DDC) therefore NOT cleared. It does not survive Bonferroni at k=6 (see JSON `lo_bonf`). No other rule has CI-lo > 0.

## Scene types (fixed in code before any result was looked at)
- **cmd x speed** (label-free, both tiers): command (STRAIGHT; TURN = left or right; navtest/navtrain carry no UNKNOWN) x ego speed at t0 (STOP <0.5, SLOW [0.5,4), MID [4,9), FAST >=9 m/s). Navtest: `navtest_inputs.json.gz` last ego status (cross-checked against trk_c1 `s0` speed); navtrain: dump `cmd`, `ego[:,6]`.
- **future** (T1 only; privileged; human future poses 8 x 0.5 s): FUT_HOLD (end disp <=1 m), FUT_START (v0<0.5 and disp>3 m), FUT_TURN (|end heading|>0.35 rad), FUT_MOVE (rest). Not available in the T0 cache (no human-future in the 185-log cache): UNVERIFIED whether another source exists.
- **crowd** (label-derived; circular with the NC bucket, descriptive only): fraction of the 64 tracked proposals with NC<1: CLEAR (0), SOME (0, 0.25], DENSE (>0.25). Agent density from raw data was not available.

## A. Where points are lost (full tables incl. T0 and per-bucket splits: PART_A.json)
Decomposition is exact per token: zeros = whole regret on tokens where C1's pick has NC=0 or DAC=0; for safe picks, a Shapley split (multiplier NC*DAC vs weighted EP/TTC/C terms) of best-of-64 minus pick. Points are contributions to the aggregate (x100).

T1 navtest (c1 / oracle PDMS; points lost [CI]; zeros / EP / TTC+C):
| type | n | C1 | oracle | lost | zeros | EP | TTC+C |
|---|---|---|---|---|---|---|---|
| STRAIGHT/MID | 3,869 | 91.67 | 99.47 | 2.485 [2.103, 2.904] | 0.899 | 1.022 | 0.552 |
| TURN/MID | 2,009 | 91.19 | 98.81 | 1.261 [0.977, 1.551] | 0.551 | 0.443 | 0.263 |
| TURN/SLOW | 1,635 | 92.39 | 99.41 | 0.945 [0.692, 1.229] | 0.328 | 0.475 | 0.142 |
| STRAIGHT/FAST | 1,499 | 91.80 | 99.16 | 0.909 [0.652, 1.217] | 0.522 | 0.257 | 0.121 |
| STRAIGHT/SLOW | 2,168 | 94.76 | 99.66 | 0.875 [0.689, 1.088] | 0.285 | 0.362 | 0.225 |
| TURN/STOP, STRAIGHT/STOP, TURN/FAST | 966 | | | 0.32 total | | | |
Other families (T1): FUT_MOVE lost 4.645 (68 %), FUT_TURN 1.885 (28 %), FUT_START 0.232, FUT_HOLD 0.036. Crowd: DENSE C1 86.94 (lost 2.313 on 19 % of tokens), SOME 2.305, CLEAR 2.181 (CLEAR = no proposal has NC<1, so its 1.033 zero points are DAC failures).
EP shortfall (safe pick, best-of-64 has EP higher by >0.05; T1 3,921 tokens): SPEED 2,359 tokens / 2.006 pts, PATH 1,197 / 0.403, OTHER 365 / 0.097. Speed dominates at SLOW/MID, path share rises at STRAIGHT/FAST (371 of 556). Caveat: T1 arc length is from the TRACKED execution, T0's from the PLANNED proposal; sub-score check not used (geometry only).

## B. Veto unlock (T1 ceilings; PART_B.json)
Oracle checker survivors (tracked NC>0 and DAC>0; all vetoed -> C1 pick), dPDMS x100 [CI] / dEP / n switched:
| ranking | dPDMS | dEP | n sw |
|---|---|---|---|
| agg32 (control) | +2.340 [1.927, 2.791] | +2.55 | 336 |
| p_nc^.5 p_dac^.5 * prog | +2.543 [2.116, 3.008] | +3.14 | 2,403 |
| gamma 0.25 | +2.692 [2.255, 3.166] | +3.47 | 3,572 |
| gamma 0 = (5ep+5ttc+2c)/12 | +2.823 [2.370, 3.305] | +3.91 | 4,812 |
| p_ep only | +0.696 [-0.026, 1.466] | +6.36 (TTC -7.2) | 10,225 |
DAC-only oracle: agg32 +1.532, gamma 0 +1.889; NC-only oracle: agg32 +0.808 (control values match FILTER_ORACLE.json to 1e-9; DAC_SENSITIVITY tracked/agg32 grid reproduced exactly).
Decay with checker error (NC&DAC checker, dPDMS; e_miss = failing proposal passed, e_fa = passing proposal rejected; i.i.d., a first-order guide only, real map errors are correlated):
| e_miss / e_fa | agg32 | gamma 0.25 | gamma 0 |
|---|---|---|---|
| 0 / 0 | +2.34 | +2.69 | +2.82 |
| 0.1 / 0 ; 0.1 / 0.2 | +1.40 ; +1.32 | +1.55 ; +1.43 | +1.50 ; +1.37 |
| 0.25 / 0 ; 0.25 / 0.2 | +0.86 ; +0.74 | +0.94 ; +0.77 | +0.78 ; +0.62 |
| 0.5 / 0 ; 0.5 / 0.2 | +0.45 ; +0.28 | +0.48 ; +0.24 | +0.22 ; 0.00 |
Misses matter far more than false alarms: the agg32/gamma-0 unlock falls to about 60 % of the ceiling at e_miss 0.1 and to about 35 % at 0.25. Full grid (e_miss x e_fa x ranking x {NC&DAC, DAC}) in PART_B.json `realistic`.

## C. Navtrain selection rules (T0, 5-fold log CV, 185 logs; PART_C.json). C1 OOF PDMS 94.844.
Tuning objective: mean tr_pdms on the 4 train folds. Delta = OOF minus C1, x100, [95 % CI]. "sep. worse" = CI-hi < 0 among NC, DAC, TTC, EP, C; DDC reported separately.
| rule | OOF PDMS | dPDMS | switch % | sep. worse (5 scores) | DDC | CI-lo > 0 |
|---|---|---|---|---|---|---|
| R1 Hydra weighted log-sum (coord. search) | 94.877 | +0.032 [-0.073, +0.139] | 27.0 | TTC (-0.169) | -0.034 ns | no |
| R2 agg32 safety temper gamma (0.25 fold 0) | 94.964 | +0.120 [-0.025, +0.261] | 27.4 | DAC (-0.135), TTC (-0.186) | -0.165 worse | no |
| R3 isotonic-calibrated agg32 | 94.887 | +0.043 [-0.023, +0.111] | 30.0 | none | -0.089 ns | no |
| R4a switch on tempered agg32 (gamma, delta) | 94.962 | +0.117 [+0.019, +0.222] | 8.8 | none | -0.110 [-0.202, -0.020] worse | yes (not Bonferroni) |
| R4b switch on isotonic agg32 (delta) | 94.852 | +0.007 [-0.052, +0.067] | 24.1 | none | -0.106 worse | no |
| R5 p_fail veto, tau (vetodiag Q3 form) | 94.831 | -0.013 [-0.034, -0.000] | 0.1 | EP | +0.008 | no |
Reading: tempering buys EP (+0.42 to +0.69) at the price of DAC/TTC/DDC; the conservative margin keeps most of the EP (+0.423) and removes the DAC/TTC separated-worse flags (DAC -0.017, TTC -0.093, both not separated) at 8.8 % switching; its remaining cost is DDC. R4a switched 676 better / 55 worse. Per-fold tuned parameters in JSON (`fold_params`); R1 weights fold 0: nc .25, dac .25, ep .5, ttc 1, c 4, ddc 0. T0 gains are ~0.1 point on a 94.8 base; T0 labels are approximate and T0 C1 (94.84) is not T1 C1 (92.55), so the size does not transfer by default.

## Not done / UNVERIFIED
- Human-future descriptors for T0 and agent density: not available; crowd is label-derived (circular).
- Speed/path geometry differs between tiers (tracked vs planned arcs); the EP shortfall classification uses fixed thresholds (0.85 arc ratio, 2 m end distance) set before the run.
- Part B checker errors are i.i.d.; no spatial correlation.
- Nothing here has been run on navtest for the tuned rules; R4a's navtest behaviour is unknown and is the MM's pre-registered read.
