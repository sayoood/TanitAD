# V0 RESULT: PREREG_R9_PROGRESS_RESIDUAL rung V0 (zero training, CPU, banked dumps)

Prereg sha256 `ee4657ae8fdc5b415820bcfbbe32573a400eee03caf3b1e62825db440233b202` (verified by the driver before any read). Tier: **T1 self-action open loop on logged eval139 frames, never driving performance.** Estimator: paired episode-cluster bootstrap, B 2000, seed 0, over episodes (`taniteval/ci.py` via the sealed readers); W1 / W2 with the conservative clock CI. It answers *another draw of EPISODES* only (H-ESTIM-SEED-1); the E3 dumps are one training run, inference seeds 0 and 1 are read separately, never pooled.

## Verdicts

| id | rule (sealed) | seed 0 | seed 1 | value |
|---|---|---|---|---|
| **V0-go-W1** | V0-D FD separated LOWER than refcv8+H2cn at both seeds (w12 ci_conservative) | True | True | **PASS** |
| **V0-go-W5** | V0-D ade_m separated BETTER than the floor at both seeds | True | True | **PASS** |

**Ladder decision: CONTINUE to V1** (rule: continue to V1 iff V0-go-W1 OR V0-go-W5).

Reading of the oracle: V0-D re-times E3's own path to the ground-truth arc length, so it is the ceiling of any progress lever. It is close to an identity on FD / MD (the class is read from the 5-6 s chord, which the oracle sets to the GT chord), so V0-go-W1 is a weak test of the PATH; V0-go-W5 (ade_m, LAT and TAC rows) is the informative one. Both are as sealed.

## Identity controls (V0 is refused if any fails)

* **IC1** retime(plan, arc(plan)) == plan at the 8 knots: max |diff| 0.00e+00 m over S2 and S6, both seeds (bar 1e-5). PASS.
* **IC2** dump `os` == `plan_full_nav_true` sub-sampled (S2 knots 0-3, S6 knots 1,3,4,5,6,7): max |diff| 0.00e+00 m. PASS.
* **IC3** V0-A equals the banked documents. W1: `w12_s0/1.json`, 15946 numeric leaves each, **0 mismatches, all bit-equal**; `r9_e3_w12 --verify-baseline` rc 0 (FD 0.060345 n 1,856, MD n 639). W5: `egofloor_s0/1.json`, 258 leaves each, **8 / 8 leaves per seed are not bit-equal**: the `a_mean` / `b_mean` of the three LATERAL heading / curvature / yaw-rate rows, relative diff <= 3.3e-08 (float32 round-off scale); every delta, CI bound, n, flag, LON, TAC and ade_m leaf is bit-equal. **PASS under the reading in `AMBIGUITIES.md` A10 (floats at relative 1e-6). If the MM reads "exactly" as bit-for-bit this control FAILS and V0 is REFUSED: overrule A10 and discard this document.**
* **IC5** (mine) GT at the 8 knots in the ego frame reproduces the dump `g`: max 2.4e-05 m. IC8: ego_t0 v0 == dump v0 (0.0).
* **IC6b** (mine, disclosed) the rebuilt prior (floor's clock, A1b) vs the dump's steer echo `ha0_ext`: S2 mean 0.028 m (median 0.009); S6 mean over the 1-2 s knots 0.038 m. The corrected-clock block (A1a) is 0.22 m / 1.58 m off: see AMBIGUITIES A1 amendments.

## Cells, W1 (S6, compliant windows, vs refcv8 + H2cn; delta = cell - baseline; lower is better; conservative CI)

| cell | seed | FD rate | FD delta [CI] | n / eps | FD vs baseline | MD rate | MD delta [CI] | MD vs baseline |
|---|---|---|---|---|---|---|---|---|
| V0-A  E3 raw (control) | 0 | 0.1842 | +0.1238 [+0.0721, +0.1773] | 1857 / 135 | separated WORSE | 0.4568 | -0.0768 [-0.1691, +0.0195] | not separated |
| V0-A  E3 raw (control) | 1 | 0.1885 | +0.1281 [+0.0758, +0.1822] | 1857 / 135 | separated WORSE | 0.4553 | -0.0769 [-0.1706, +0.0173] | not separated |
| V0-B  floor (control) | 0 | 0.1782 | +0.1179 [+0.0912, +0.1465] | 1857 / 135 | separated WORSE | 0.4286 | -0.1051 [-0.1739, -0.0346] | separated BETTER |
| V0-B  floor (control) | 1 | 0.1782 | +0.1179 [+0.0912, +0.1465] | 1857 / 135 | separated WORSE | 0.4286 | -0.1036 [-0.1724, -0.0331] | separated BETTER |
| V0-D  E3 path + GT progress (oracle) | 0 | 0.0005 | -0.0598 [-0.0803, -0.0414] | 1857 / 135 | separated BETTER | 0.0000 | -0.5336 [-0.5975, -0.4723] | separated BETTER |
| V0-D  E3 path + GT progress (oracle) | 1 | 0.0005 | -0.0598 [-0.0803, -0.0414] | 1857 / 135 | separated BETTER | 0.0000 | -0.5321 [-0.5960, -0.4708] | separated BETTER |
| V0-C  E3 path + prior progress (ds = 0), prior on the floor's clock (A1b) | 0 | 0.1782 | +0.1179 [+0.0912, +0.1465] | 1857 / 135 | separated WORSE | 0.4286 | -0.1051 [-0.1739, -0.0346] | separated BETTER |
| V0-C  E3 path + prior progress (ds = 0), prior on the floor's clock (A1b) | 1 | 0.1782 | +0.1179 [+0.0912, +0.1465] | 1857 / 135 | separated WORSE | 0.4286 | -0.1036 [-0.1724, -0.0331] | separated BETTER |
| V0-E  E3 path + scalar-only residual, cross-fitted (diagnostic) | 0 | 0.1136 | +0.0533 [+0.0314, +0.0742] | 1857 / 135 | separated WORSE | 0.5699 | +0.0362 [-0.0228, +0.0985] | not separated |
| V0-E  E3 path + scalar-only residual, cross-fitted (diagnostic) | 1 | 0.1136 | +0.0533 [+0.0314, +0.0742] | 1857 / 135 | separated WORSE | 0.5699 | +0.0377 [-0.0213, +0.1000] | not separated |
| sens. C_ego  as V0-C, prior from the corrected-clock t0 block (A1a) | 0 | 0.2348 | +0.1744 [+0.1331, +0.2184] | 1857 / 135 | separated WORSE | 0.3815 | -0.1521 [-0.2248, -0.0778] | separated BETTER |
| sens. C_ego  as V0-C, prior from the corrected-clock t0 block (A1a) | 1 | 0.2348 | +0.1744 [+0.1331, +0.2184] | 1857 / 135 | separated WORSE | 0.3815 | -0.1506 [-0.2233, -0.0763] | separated BETTER |
| diag. P  the rebuilt prior path itself (A1b), no E3 path | 0 | 0.1782 | +0.1179 [+0.0912, +0.1465] | 1857 / 135 | separated WORSE | 0.4286 | -0.1051 [-0.1739, -0.0346] | separated BETTER |
| diag. P  the rebuilt prior path itself (A1b), no E3 path | 1 | 0.1782 | +0.1179 [+0.0912, +0.1465] | 1857 / 135 | separated WORSE | 0.4286 | -0.1036 [-0.1724, -0.0331] | separated BETTER |
| diag. P_ego  the rebuilt prior path itself (A1a) | 0 | 0.2348 | +0.1744 [+0.1331, +0.2184] | 1857 / 135 | separated WORSE | 0.3815 | -0.1521 [-0.2248, -0.0778] | separated BETTER |
| diag. P_ego  the rebuilt prior path itself (A1a) | 1 | 0.2348 | +0.1744 [+0.1331, +0.2184] | 1857 / 135 | separated WORSE | 0.3815 | -0.1506 [-0.2233, -0.0763] | separated BETTER |

Baseline refcv8 + H2cn: FD 0.0609 (n 1857), MD 0.5353 (n 637). FD / MD are LONGITUDINAL-family decision rows; W2 / MD is the sealed guard G1, read beside here.

## Cells, W5 (S2, all 4,754 windows, vs the ego-only floor; delta = cell - floor)

Row direction: `ade_m` and LAT / LON primaries are lower-is-better, `TAC_traj_lat_correct` higher-is-better; the word is the judge's own `row_read` verdict.

| cell | seed | ade_m [CI] | LONGITUDINAL (LON_speed_mae_mps) | LATERAL (LAT_heading_mae_deg) | TACTICAL (TAC_traj_lat_correct) |
|---|---|---|---|---|---|
| V0-A  E3 raw (control) | 0 | +0.0577 [+0.0403, +0.0762] **separated WORSE** | +0.0901 [+0.0698, +0.1113] **separated WORSE** | -0.2329 [-0.3253, -0.1525] **separated BETTER** | +0.0341 [+0.0225, +0.0457] **separated BETTER** |
| V0-A  E3 raw (control) | 1 | +0.0549 [+0.0370, +0.0734] **separated WORSE** | +0.0856 [+0.0651, +0.1065] **separated WORSE** | -0.2401 [-0.3321, -0.1594] **separated BETTER** | +0.0334 [+0.0219, +0.0451] **separated BETTER** |
| V0-B  floor (control) | 0 | +0.0000 [+0.0000, +0.0000] **not separated** | +0.0000 [+0.0000, +0.0000] **not separated** | +0.0000 [+0.0000, +0.0000] **not separated** | +0.0000 [+0.0000, +0.0000] **not separated** |
| V0-B  floor (control) | 1 | +0.0000 [+0.0000, +0.0000] **not separated** | +0.0000 [+0.0000, +0.0000] **not separated** | +0.0000 [+0.0000, +0.0000] **not separated** | +0.0000 [+0.0000, +0.0000] **not separated** |
| V0-D  E3 path + GT progress (oracle) | 0 | -0.1623 [-0.1791, -0.1452] **separated BETTER** | -0.2348 [-0.2539, -0.2165] **separated BETTER** | -0.2411 [-0.3360, -0.1585] **separated BETTER** | +0.0353 [+0.0236, +0.0472] **separated BETTER** |
| V0-D  E3 path + GT progress (oracle) | 1 | -0.1620 [-0.1791, -0.1450] **separated BETTER** | -0.2348 [-0.2539, -0.2165] **separated BETTER** | -0.2447 [-0.3372, -0.1614] **separated BETTER** | +0.0341 [+0.0221, +0.0463] **separated BETTER** |
| V0-C  E3 path + prior progress (ds = 0), prior on the floor's clock (A1b) | 0 | +0.0127 [+0.0004, +0.0252] **separated WORSE** | +0.0229 [+0.0123, +0.0340] **separated WORSE** | -0.2294 [-0.3195, -0.1510] **separated BETTER** | +0.0353 [+0.0238, +0.0469] **separated BETTER** |
| V0-C  E3 path + prior progress (ds = 0), prior on the floor's clock (A1b) | 1 | +0.0130 [+0.0005, +0.0257] **separated WORSE** | +0.0229 [+0.0123, +0.0340] **separated WORSE** | -0.2327 [-0.3222, -0.1555] **separated BETTER** | +0.0341 [+0.0225, +0.0459] **separated BETTER** |
| V0-E  E3 path + scalar-only residual, cross-fitted (diagnostic) | 0 | -0.0145 [-0.0241, -0.0052] **separated BETTER** | -0.0045 [-0.0125, +0.0032] **not separated** | -0.2325 [-0.3227, -0.1535] **separated BETTER** | +0.0347 [+0.0233, +0.0461] **separated BETTER** |
| V0-E  E3 path + scalar-only residual, cross-fitted (diagnostic) | 1 | -0.0140 [-0.0240, -0.0048] **separated BETTER** | -0.0045 [-0.0125, +0.0032] **not separated** | -0.2353 [-0.3248, -0.1562] **separated BETTER** | +0.0332 [+0.0217, +0.0450] **separated BETTER** |
| sens. C_ego  as V0-C, prior from the corrected-clock t0 block (A1a) | 0 | +0.1290 [+0.0873, +0.1747] **separated WORSE** | +0.1517 [+0.1016, +0.2067] **separated WORSE** | -0.1782 [-0.2590, -0.1041] **separated BETTER** | +0.0355 [+0.0242, +0.0478] **separated BETTER** |
| sens. C_ego  as V0-C, prior from the corrected-clock t0 block (A1a) | 1 | +0.1295 [+0.0885, +0.1750] **separated WORSE** | +0.1517 [+0.1016, +0.2067] **separated WORSE** | -0.1810 [-0.2625, -0.1087] **separated BETTER** | +0.0347 [+0.0231, +0.0467] **separated BETTER** |
| diag. P  the rebuilt prior path itself (A1b), no E3 path | 0 | +0.0308 [+0.0201, +0.0416] **separated WORSE** | +0.0229 [+0.0123, +0.0340] **separated WORSE** | -0.0110 [-0.0821, +0.0540] **not separated** | +0.0076 [-0.0006, +0.0162] **not separated** |
| diag. P  the rebuilt prior path itself (A1b), no E3 path | 1 | +0.0308 [+0.0201, +0.0416] **separated WORSE** | +0.0229 [+0.0123, +0.0340] **separated WORSE** | -0.0110 [-0.0821, +0.0540] **not separated** | +0.0076 [-0.0006, +0.0162] **not separated** |
| diag. P_ego  the rebuilt prior path itself (A1a) | 0 | +0.1300 [+0.0871, +0.1761] **separated WORSE** | +0.1516 [+0.1015, +0.2067] **separated WORSE** | -0.1492 [-0.2006, -0.1016] **separated BETTER** | +0.0130 [+0.0050, +0.0221] **separated BETTER** |
| diag. P_ego  the rebuilt prior path itself (A1a) | 1 | +0.1300 [+0.0871, +0.1761] **separated WORSE** | +0.1516 [+0.1015, +0.2067] **separated WORSE** | -0.1492 [-0.2006, -0.1016] **separated BETTER** | +0.0130 [+0.0050, +0.0221] **separated BETTER** |

V0-B row reads zero by construction (floor vs itself); it is the W5 control of the floor's own rows (IC3 covers V0-A against the banked JSON, and V0-B's rows equal the banked `b_mean` of V0-A's: see raw/egofloor_B_s*.json vs raw/egofloor_A_s*.json).

## Four metric families (where the instruments give them)

LONGITUDINAL, LATERAL, TACTICAL are the family primaries above (full row tables in `raw/egofloor_<cell>_s<S>.json`, `all_rows`). FD / MD above are longitudinal decision rows. Count of separated rows per family (all rows of the egofloor document, vs floor):

* V0-D seed 0: ADE: 2 rows, 2 separated better, 0 separated worse; LATERAL: 5 rows, 5 separated better, 0 separated worse; LONGITUDINAL: 5 rows, 5 separated better, 0 separated worse; TACTICAL: 3 rows, 3 separated better, 0 separated worse
* V0-D seed 1: ADE: 2 rows, 2 separated better, 0 separated worse; LATERAL: 5 rows, 5 separated better, 0 separated worse; LONGITUDINAL: 5 rows, 5 separated better, 0 separated worse; TACTICAL: 3 rows, 3 separated better, 0 separated worse
* V0-C seed 0: ADE: 2 rows, 1 separated better, 1 separated worse; LATERAL: 5 rows, 5 separated better, 0 separated worse; LONGITUDINAL: 5 rows, 0 separated better, 2 separated worse; TACTICAL: 3 rows, 2 separated better, 0 separated worse
* V0-C seed 1: ADE: 2 rows, 0 separated better, 1 separated worse; LATERAL: 5 rows, 5 separated better, 0 separated worse; LONGITUDINAL: 5 rows, 0 separated better, 2 separated worse; TACTICAL: 3 rows, 2 separated better, 0 separated worse

**STRATEGIC: not recomputed, PAUSED-style report only, never a pass.** Re-timing the selected path leaves the strategic decision and goal untouched; E3 trains `--no-strategic` so its S-DEC is NOT-COMPUTABLE by design (n 0), and S-GOAL is report-only beside FAM-1 (banked `strategic_s0.json`: S-GOAL.plan.nav_true E3 vs comparator -0.0625 [-0.1163, -0.007], n 352 / 29 episodes, T1*, INHERITED, not re-verified here).

## V0-C and V0-E, both readings stated (sealed)

* **Does E3's path, at the floor's speed, beat the floor?** Reading: every P2 row separated better at both seeds = **False**; rows separated better per seed: {"ade_m": [false, false], "LONGITUDINAL": [false, false], "LATERAL": [true, true], "TACTICAL": [true, true]}. FD of that cell is identical to the floor's (it is the same speed profile up to the chord), so on W1 it is 0.1782 = the floor's 0.1782: the false decelerations are the prior's progress, as the prereg HYPOTHESIS says.
* **Do scalars alone clear W1?** (V0-E, cross-fitted, diagnostic only) FD separated lower than refcv8 + H2cn at seeds 0 / 1: [False, False]; ade_m separated better than the floor: [True, True].
  * S2: n 4754, knots [0, 1, 2, 3], L1 of dS: prior-only 0.226 m vs cross-fit 0.194 m; per-knot R2 [0.477, 0.111, 0.041, 0.045]; per-fold (wd, epochs) [(0.1, 20), (0.1, 165), (0.1, 115), (0.01, 71), (0.01, 37)]
  * S6: n 3668, knots [1, 3, 4, 5, 6, 7], L1 of dS: prior-only 2.479 m vs cross-fit 2.266 m; per-knot R2 [0.114, 0.057, 0.096, 0.128, 0.161, 0.19]; per-fold (wd, epochs) [(0.1, 86), (0.0001, 158), (0.1, 89), (0.1, 110), (0.1, 148)]

## Evidence classes

MEASURED (ours, this package `raw/`): every cell, control and rate above, from the banked E3 S2 / S6 dumps (seeds 0 and 1) and `floor_dump`, scored by the sealed instruments at tip ee797111. INHERITED (not re-verified): the refcv8 + H2cn plan table and its S6 dump (reproduced by `--verify-baseline` and IC3), the E3 `strategic_s0.json`. ESTIMATED: none. HYPOTHESIS: that the oracle's gain is reachable by a trained residual (that is V1 / V2's question). Post-cap emulation: no second `plan_vmax_clamp` (the fed ceiling is not in the dumps), the 8-knot `plan_full` is re-timed and then sub-sampled, as the prereg discloses.

