# PREREG: fitted on EVERY scored call where it drives (not first calls only), does the readout lower the aged along error further, and does it clear the 1.0 m bar against T9r with no training? (MM, 2026-12-18)

Frozen after H-ST-RH-3's read and before any every-call h is recorded or any RE rollout. CPU only: no training, no GPU, no new checkpoint.
It changes no name of H-ST-RH-1, -2 or -3. Registered as H-ST-RH-4.

## Why (MEASURED, known before this file)
* `ridgehead_w/RESULT_RW.json` (H-ST-RH-2, W-LOWERS): RW - BS aged part -0.747 m [-1.215, -0.270], fresh non-inferior; RW - T9r aged part
  -1.098 m [-1.646, -0.530]: past 1.0 m on the point, but the interval does not clear the bar. RW's fit used first scored calls only
  (1,271 aged + 2,399 fresh rows) and chose lambda 10^4, the grid top, at out-of-fold skill -0.025 / -0.050.
* `ridgehead_c/RESULT_RC.json` (H-ST-RH-3, H-READS): RW - RC (its own constant) aged part -1.328 m [-1.929, -0.741]; the constant alone is
  worse than BS (+0.582 m). The gain comes from the part of the readout that follows h.
* So the readout reads the gap usefully when it drives, while the first-call fit criterion scores it below zero. The readout drives at every
  call; fitting and choosing lambda on every call aligns the fit with where it acts.

## Arms
* **RE_sK** (K = 0, 1) = BS_sK's checkpoint with `along_head(h)` replaced at RW's swap point by r'''_K(h) = ((h - mu) / sd) . w + b, fitted as
  below. Through `ridgehead_w/rw_roll.py` (sha256 bfa944b8..., unchanged) or a wrapper that imports it; folder kind `RGE`.
* RE x {aged RR50E1P30, fresh RR50E1} x seeds 0, 1 = 4 CPU rollouts with BS's rollout argv; only readout file, kind, tag and paths change.
* Controls reused: RW's rollouts (`ridgehead_w/out/t1/I10RGW_*`) for the primary, BS's banked rollouts for the fresh clause, T9r's for the bar.

## Fit (numpy, before any RE rollout)
* Rows: EVERY scored call (every model call whose output enters the scored plan) of every window of the 141 TRAINING clips of
  `next_recov/trainclip/SELECTION.json`, aged (the 1,271-window training grid) and fresh (`ridgehead_w/FIT_GRID_FRESH.json`, 2,399 windows),
  recorded with BS_sK's own along_head driving (identity mode, recording only). Per row: h (float32 [1024]), clip, window, tick, own speed
  and logged speed at that call. Target y = logged speed minus own speed at that call, as recorded. The row counts are written to
  `FIT_ROWS.json` before any fit.
* Ridge as RW (h standardised by the training rows' own mean and sd, sd floor 1e-6, with intercept), lambda from 10^-2 ... 10^6 (9 values),
  chosen by out-of-fold smooth-L1 skill over 5 folds by CLIP (rng 0; all rows of a clip, both forms, in one fold). Refit on all rows at the
  chosen lambda. ⛔ Nothing is fitted, chosen or scaled on an eval row.

## Primary
D_E = mean over (seed, window) of REL_along_aged_w(RE) - REL_along_aged_w(RW), the aged part as in H-ST-RH-2, paired by (seed, window)
over windows valid in both, seeds pooled; episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile. Floor F = 0.248 m.
Fresh clause: RE - BS on the fresh part, non-inferior when its interval upper end is below +0.248 m.
Bar clause: RE - T9r on the aged part CLEARS when its interval upper end is below -1.0 m, its point is <= -0.248 m and both seeds' D are
below 0 (the rule of PREREG_L2_BS as coded in `ridgehead_w/rw_read.py`).

## Names
| name | condition |
|---|---|
| E-CLEARS | the bar clause clears AND the fresh drive is non-inferior |
| E-LOWERS | not E-CLEARS; D_E <= -0.248 m AND its interval below 0 AND both seeds' D_E below 0 AND the fresh drive non-inferior |
| E-TRADES | the bar clause clears or the D_E part of E-LOWERS holds, AND the fresh drive is not non-inferior |
| E-NO-EFFECT | none of the above, and the whole D_E interval inside +/- 0.248 m |
| E-RAISES | D_E >= +0.248 m AND its interval above 0 AND both seeds' D_E above 0 |
| UNRESOLVED | otherwise |

## Controls (a failure makes the name BLOCKED)
* P0 this file's sha256 equals `PREREG_RIDGEHEAD_E.sha256`.
* C1 code path unchanged: sha256 of `ridgehead_w/rw_roll.py` equals bfa944b8379e1e9386f90eb719a687b1616537ec7f63006ecfc57a22d911a338 at the
  RE run; if the every-call recording needs a new hook in the rollout path, the identity run over the FULL aged grid of seed 0 through that
  path reproduces BS's banked aged dumps with max abs difference 0.0.
* C2 the readout runs as fitted: at the first scored call of every eval window, aged and fresh, both seeds, the dv_hat used equals r'''_K(h)
  recomputed offline to 1e-4 m/s.
* C3 fit hygiene: training and eval clip sets disjoint; every target equals logged_v - own_v from the record (<= 1e-5); the recording runs
  used BS's own along_head; lambda chosen on training folds only; at least one training row per window of both grids.
* C4 RE's window keys equal RW's and BS's (aged and fresh, both seeds).
* C5 RE's rollout argv equals BS's except the readout file, tag and paths.

## Beside (names nothing)
RE - BS aged and fresh parts; RE - T9r on the aged part and on the excess; four families RE - BS and RE - RW, aged and fresh (STRATEGIC in
full, the reason per family where a cell is not computed); the fresh guard for RE - BS; the fit's lambda, out-of-fold skill by lambda, b, row
counts per form; the readout on eval first calls (slope g, Pearson, skill, mean output) per form.

## Meaning (committed)
* E-CLEARS: a linear readout of own-code h, fitted where it drives, clears the 1.0 m bar against T9r with no training and the fresh drive
  non-inferior. The card adds it as a candidate zero-training head beside option 1, and option 1 (the mask arm) gets a higher floor to beat.
* E-LOWERS: every-call fitting adds to RW but does not clear the bar: option 1 stays first with RE as its floor.
* E-TRADES: the gain costs the fresh drive: RW stays the floor; both on the card with these numbers.
* E-NO-EFFECT or E-RAISES: fitting on every call adds nothing to RW: RW stays the floor and option 1 stays first.
* UNRESOLVED: both stay with these numbers; the next CPU step is a fit-seed replicate (other fold rng), not more windows.
* BLOCKED: fix the failed control and re-read; no new training.

## Stated guess (HYPOTHESIS)
Lambda inside the grid (10^2 to 10^5); D_E -0.5 to +0.1 m; RE - T9r aged part -1.0 to -1.6 m with the interval not clearing. Name E-LOWERS
or UNRESOLVED.

Evidence class of the result: MEASURED (CPU, T1-kin/hb0.2 logged frames, no T2 claim). The interval answers the EPISODE question only
(H-ESTIM-SEED-1): one training run per seed, one fit per seed.
