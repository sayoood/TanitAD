# PI card: after the B-s read (S-NO-EFFECT + HEAD-PARTIAL), run B-s at a larger W? (MM, 2026-12-11)

## What the read says (MEASURED, `next_recov/bsr/RESULT_BS.json`, PREREG_L2_BS sha da9f8c0d + AM1 sha 22fa0c27)
Tier T1-kin/hb0.2, aged P30, readout K, own-pose cells; paired episode-cluster bootstrap over 141 episodes, B 2000, rng 0,
seeds pooled (episode question only, H-ESTIM-SEED-1). Controls P0, C1-C5 all PASS; C1: the re-rolled T9 control reproduces
D_T9r exactly (-0.5472 / -0.5363 m, difference 0.0); C3: the head is trained in both checkpoints.

| | value | 95 % CI | seed 0 / seed 1 | name |
|---|---|---|---|---|
| D_S = BS - T9r, aged along excess | **-0.363 m** | [-0.521, -0.194] | -0.467 / -0.260 | **S-NO-EFFECT** (the whole CI inside +/-1.0 m) |
| r = median abs(dv_hat) / median abs(dv) | 0.143 / 0.036 | | | **HEAD-PARTIAL** (not >= 0.25 both, not < 0.05 both) |

* The committed bar was a lowering of more than 1.0 m. B-s lowered the excess by 0.36 m: the interval excludes 0, both seeds are
  below 0 and the size is beyond the seed floor F 0.248 m, but it is a third of the bar, so the name is S-NO-EFFECT.
* The head speaks more than before but still too little: r 0.143 / 0.036 against B-hd 0.019 / 0.021 and L2B 0.014 / 0.010.
  The seed whose head speaks more (s0) lowered more (-0.467 against -0.260); two points only, so a HYPOTHESIS.
* Stated guess before data: HEAD-PARTIAL, D_S -0.3 to +0.1 m, S-NO-EFFECT. The two names matched; D_S fell just below the range.

Beside (names nothing):
* BS - BHD aged along excess -0.378 m [-0.540, -0.201]; BS - T6 -0.905 m [-1.216, -0.619] (T9's dose plus B-s together).
* The plan still carries most of the gap: beta on dv * t_k 0.894 (BS) against 0.931 (T9r), R2 0.64.
* Training cost BS - BHD (the read's trunk-cost cell, mean of the last 50 log lines): ade +0.145 / +0.093 m, lon +0.008 / +0.001.
* Four families BS - T9r (floor = T9r's seed spread):
  * aged: LONGITUDINAL speed MAE -0.097 m/s [-0.159, -0.047] (F 0.071) and along MAE -0.315 m [-0.603, -0.072] (F 0.302),
    both BETTER beyond the floor; headway NOT-SEPARATED; LATERAL, TACTICAL (ade_tac -0.363 m [-0.778, +0.005]) and STRATEGIC
    all NOT-SEPARATED.
  * fresh: LONGITUDINAL, TACTICAL, STRATEGIC (arcs 30 / 50 / 80 m) NOT-SEPARATED; LATERAL MIXED (yaw-rate MAE -0.699 deg/s
    [-1.066, -0.357], BETTER beyond F 0.228).
  * Fresh guard: none separated worse (9 cells).

## What it means (committed in PREREG_L2_BS before data)
"The supervised term at W 1.0 does not make the head speak from O's read: next B-s on all windows (option 2) or a larger W
(PI card)."

## Options (each 2 arms on the dev box, ~35 min training each, then the CPU read; T9r's rollouts are reused as the control)
| # | arm | what it tests | cost | needs |
|---|---|---|---|---|
| 1 | **B-s at W 4.0 (recommended)**: BS4_sK = BS_sK argv with `--w-along-sup 4.0` | does a head that speaks more lower the excess past the 1.0 m bar? | ~0.7 GPU-h + kit + read | your go |
| 2 | B-s on all windows (`--along-sup-windows all`, W 1.0): logged rows learn dv 0 | the same, with the head also taught to stay quiet on the logged path | same | your go |
| 3 | not now | | | |

Why option 1: the head speaks too little, not too much. Option 2 adds rows whose target is 0, which pulls dv_hat toward 0. At
W 1.0 the term is about 3 % of the final logged total (0.64 / 0.80 of 23.4 / 24.6); W 4.0 would make it about 10-12 %. The cost to watch is
the trunk: at W 1.0 the training ade rose by 0.09 to 0.15 m against BHD, and a larger W may raise it; the fresh guard and the
four families read that.

Next steps on a go: freeze PREREG_L2_BS4 (primary D_S4 = BS4 - T9r, the same names, bar 1.0 m and F 0.248 m; secondary r with
the same bars; beside BS4 - BS), build kit13 from kit12 (one changed argv value, G-DVB entry for its value), launch gate, train,
read. Not covered by this card: a third seed, the head-only (`h.detach`) arm, a per-knot head.
