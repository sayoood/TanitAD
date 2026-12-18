# PREREG: does RW's aged gain need the readout to READ h, or does RW's constant part alone give it? (constant-offset control for H-ST-RH-2, MM, 2026-12-18)

Frozen after RW's read and before any RC rollout. CPU only: no training, no GPU, no new checkpoint, no new fit. It changes no name of
H-ST-RH-1 or H-ST-RH-2. Registered as H-ST-RH-3.

## Why (MEASURED, known before this file)
* `ridgehead_w/RESULT_RW.json` (H-ST-RH-2, all controls pass): name **W-LOWERS**. Aged part RW - BS -0.747 m [-1.215, -0.270], seeds
  -0.561 / -0.932; fresh part +0.027 m [-0.167, 0.227], non-inferior; no fresh cell separated worse. Aged families RW - BS: speed MAE -0.240 m/s,
  along MAE -0.890 m, yaw-rate MAE -3.515 deg/s, ade_tac -0.992 m, all separated better.
* The same file: both fits chose lambda 10^4 (the grid top) with out-of-fold skill -0.025 / -0.050 on the training rows; intercepts
  b' +0.262 / +0.190 m/s. On eval aged first calls the readout's Pearson is 0.281 / 0.187 and skill 0.073 / 0.019; its mean output is
  +0.338 / +0.196 m/s on aged and +0.205 / +0.166 m/s on fresh first calls.
* So the readout is a small h-dependent part on top of a positive constant. Which of the two carries the aged gain decides what the mask
  arm (card option 1) would be buying: a head that reads the gap, or a speed bias.

## Arms
* **RC_sK** (K = 0, 1) = BS_sK's checkpoint with `along_head(h)` replaced at the same swap point by the CONSTANT c_K = b'_K, RW's fitted
  intercept (= the mean of r'_K over RW's own training rows, because h is standardised by those rows). Built as RW's readout file
  `ridgehead_w/out/readout_s{K}.npz` (sha256 3b4e9fa9... / 217fc5af...) with w set to zero and mu, sd, b unchanged. Folder kind `RGC`.
* Rollouts: RC x {aged RR50E1P30, fresh RR50E1} x seeds 0, 1 = 4 CPU rollouts through `ridgehead_w/rw_roll.py` (sha256 bfa944b8...,
  unchanged), only the readout file, kind, tag and out / record paths changed.
* **Control of the primary** = RW's rollouts, REUSED: `ridgehead_w/out/t1/I10RGW_{RR50E1P30,RR50E1}_s{K}`. BS's banked rollouts for the
  beside cells.

## Primary
D_H = mean over (seed, window) of REL_along_aged_w(RW) - REL_along_aged_w(RC): the aged part as in H-ST-RH-2, paired by (seed, window) over
windows valid in both, seeds pooled; episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile. Floor F = 0.248 m.
(D_H < 0 means the h-dependent part of the readout lowers the aged error beyond its constant.)

## Names
| name | condition |
|---|---|
| H-READS | D_H <= -0.248 m AND its interval below 0 AND both seeds' D_H below 0 |
| H-OFFSET | the whole D_H interval inside +/- 0.248 m |
| H-HURTS | D_H >= +0.248 m AND its interval above 0 AND both seeds' D_H above 0 |
| UNRESOLVED | otherwise |

## Controls (a failure makes the name BLOCKED)
* P0 this file's sha256 equals `PREREG_RIDGEHEAD_C.sha256`.
* C1 code path unchanged: sha256 of `ridgehead_w/rw_roll.py` at the RC run equals bfa944b8379e1e9386f90eb719a687b1616537ec7f63006ecfc57a22d911a338.
* C2 the constant runs as built: at the first scored call of every eval window, aged AND fresh, both seeds, the dv_hat the rollout used equals
  c_K to 1e-6 m/s.
* C3 the RC readout file equals RW's in mu, sd and b exactly, w is all zero, and RW's file sha256 equals the values above.
* C4 RC's window keys equal RW's (aged and fresh, both seeds).
* C5 RC's rollout argv equals RW's except the tag and the paths.

## Beside (names nothing)
D_C = RC - BS on the aged part and D_H + D_C = RW - BS (additivity residual); the fresh part for RW - RC and RC - BS; four families RC - BS and
RW - RC, aged and fresh (`bsr/bs_engine.py` route as in `ridgehead_w/rw_engine.py`; STRATEGIC in full, with the reason per family where a cell is
not computed); the fresh guard for RC - BS (every fresh cell separated worse is listed).

## Meaning (committed)
* H-READS: RW's aged gain needs the readout's h-dependent part, not only its constant: the mask arm (card option 1) is buying a head that reads
  the gap, and it stays first on the card.
* H-OFFSET: a constant speed offset of about b' m/s gives the same aged gain as RW: the measured floor is a bias, not gap reading. The card
  adds a bias-only lever beside option 1 (a constant at inference, or a bias trained only on own-code rows), and option 1 keeps its own
  argument (a head trained where it drives would also learn that bias).
* H-HURTS: the h-dependent part costs: the constant alone does better, and the card puts the bias-only lever first.
* UNRESOLVED: both stay on the card with these numbers; the next CPU step is a fit-seed replicate of RW (other fold rng), not more windows.
* BLOCKED: fix the failed control and re-read; no new training.

## Stated guess (HYPOTHESIS)
D_C -0.4 to -0.8 m; D_H -0.3 to +0.2 m. Name H-OFFSET or UNRESOLVED.

Evidence class of the result: MEASURED (CPU, T1-kin/hb0.2 logged frames, no T2 claim). The interval answers the EPISODE question only
(H-ESTIM-SEED-1): one training run per seed, one fit per seed.
