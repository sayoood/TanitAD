# PREREG: does a linear readout of O's read h under T's own code, fitted on TRAINING clips WHERE IT DRIVES (aged and fresh first calls), lower the aged along error with the fresh drive non-inferior? (zero-training proxy for the supervision mask, second form, MM, 2026-12-18)

Frozen before any fresh training-clip h is recorded and before any RW rollout. CPU only: no training, no GPU, no new checkpoint. It changes no name of
H-ST-RH-1, H-ST-BS-1, H-ST-BS4-1, H-ST-CODE-1 or PREREG_HPROBE. Registered as H-ST-RH-2.

## Why (MEASURED, known before this file)
* `ridgehead/RESULT_RH.json` (H-ST-RH-1, read under AMEND A1, all controls pass): name **R-LOWERS**, D_R = RH - BS aged along excess -1.464 m
  [-2.391, -0.482], seeds -1.671 / -1.257.
* `ridgehead/RH_PARTS.json` (post-hoc split of that excess, names nothing): the excess is aged part minus fresh part. Aged part (REL_along_aged)
  RH - BS +0.511 m [-0.558, 1.734], seeds +1.085 / -0.062. Fresh part (F_along_fresh) RH - BS **+1.975 m [1.570, 2.414]**, seeds +2.756 / +1.195.
  The excess fell because the fresh drive got worse; the aged drive did not improve.
* `ridgehead/out/readout_s{0,1}.npz`: intercept b +0.757 / +0.550 m/s, fitted on AGED first calls only. On eval aged first calls the readout's
  skill is -0.038 / -0.130 and its Pearson 0.008 / 0.084 (`RESULT_RH.json` beside). On a fresh start the gap is near zero, so a constant
  offset of that size moves the plan's speed; the seed with the larger b lost more on fresh (HYPOTHESIS: the intercept carries the fresh loss).
* `ridgehead/BS_PARTS.json` (same split for BS - T9r): aged part -0.351 m [-0.521, -0.163], fresh part +0.012 m [-0.046, 0.073]. BS's earlier
  -0.363 m is an aged gain, not a fresh loss.
* Question: fitted on rows from both forms it drives in, does the readout still lower anything, and does it leave the fresh drive alone?

## Arms
* **RW_sK** (K = 0, 1) = BS_sK's checkpoint, unchanged, with ONE inference change, exactly H-ST-RH-1's swap point: in `V8FMini._along_shift`,
  `self.along_head(h.float())` is replaced by r'_K(h) = ((h - mu'_K) / sd'_K) . w'_K + b'_K (m/s, shape [B, 1]). Every other path, input and argv
  value is BS's. Folder kind `RGW` (the build checks it is unused).
* **Control** = BS_sK's banked rollouts, REUSED: `next_recov/bsr/out/t1/I10BS_RR50E1P30_s{K}` (aged) and `I10BS_RR50E1_s{K}` (fresh).
* RW x {aged RR50E1P30, fresh RR50E1} x seeds 0, 1 = 4 CPU rollouts with BS's rollout argv (from the argv.txt on disk); only the readout file,
  tag and out / log paths change.

## Fit (numpy, before any RW rollout)
* Rows, all from the 141 TRAINING clips frozen in `next_recov/trainclip/SELECTION.json`, both from BS_sK's own head driving:
  * aged: the 1,271 first scored calls H-ST-RH-1 used (`ridgehead/out/rec` h files, unchanged);
  * fresh: the first scored call of every fresh window of those 141 clips, with the window rule of BS's fresh eval argv (`RR50E1`) applied to
    them, recorded by a run of BS_sK's own along_head (identity mode, recording only). The keys that ran are written to `FIT_ROWS.json`
    before any fit.
* Target y = logged speed minus own speed at that call, as recorded (not assumed zero on fresh rows).
* Ridge on h standardised by the training rows' own mean and sd (sd floor 1e-6), with intercept; lambda from 10^-2 ... 10^4 (7 values), chosen
  by out-of-fold smooth-L1 skill over 5 folds by EPISODE inside the training rows (rng 0); aged and fresh rows of one clip share a fold.
  Refit on all training rows at the chosen lambda. ⛔ Nothing is fitted, chosen or scaled on an eval row.
* Written to `ridgehead_w/out/readout_s{K}.npz` (mu, sd, w, b, lambda, fold skills, row counts per form, sha256 of each h file).

## Primary
D_A = mean over (seed, window) of REL_along_aged_w(RW) - REL_along_aged_w(BS): the AGED PART of H-ST-RH-1's excess (statepart2.decompose over
knots 10-29, own-pose reference), aged P30, readout K, paired by (seed, window) over windows valid in both, seeds pooled; episode-cluster bootstrap
over the 141 episodes, B 2000, rng 0, 95 % percentile. Seed floor F = 0.248 m.
Fresh clause: D_F = the same for F_along_fresh (the fresh part), same pairing and bootstrap. The fresh drive is NON-INFERIOR when D_F's interval
upper end is below +0.248 m.

## Names
| name | condition |
|---|---|
| W-LOWERS | D_A <= -0.248 m AND its interval below 0 AND both seeds' D_A below 0 AND the fresh drive non-inferior |
| W-TRADES | the D_A part of W-LOWERS holds AND the fresh drive is not non-inferior |
| W-NO-EFFECT | the whole D_A interval inside +/- 0.248 m |
| W-RAISES | D_A >= +0.248 m AND its interval above 0 AND both seeds' D_A above 0 |
| UNRESOLVED | otherwise |

## Controls (a failure makes the name BLOCKED)
* P0 this file's sha256 equals `PREREG_RIDGEHEAD_W.sha256`.
* C1 the swap point is the only change, on RW's own code: with the readout replaced by a wrapper that calls BS's own `along_head`, RW's code
  path over the FULL aged grid of seed 0 (141 clips, the banked batches) reproduces BS's banked aged dumps, max abs difference 0.0 (H-ST-RH-1's
  C1-A1 form, rerun because the build adds a fresh recording hook).
* C2 the readout runs as fitted: at the first scored call of every eval window, aged AND fresh, the dv_hat the rollout used equals r'_K(h)
  recomputed offline from the recorded h to 1e-4 m/s (both seeds).
* C3 fit hygiene: training and eval clip sets disjoint (0 shared clip ids); every target equals logged_v - own_v from the record (max abs
  difference <= 1e-5); the fresh recording run used BS's own along_head; lambda chosen on training folds only (the fit log names no eval file).
* C4 RW's window keys equal BS's (aged and fresh, both seeds).
* C5 RW's rollout argv equals BS's except the readout file, tag and paths.

## Beside (names nothing)
H-ST-RH-1's primary (the aged along excess, D_A - D_F) for comparison; four families RW - BS aged and fresh (`bsr/bs_engine.py`; STRATEGIC in
full, with the reason per family where a cell is not computed), with the fresh guard (every fresh cell separated worse is listed); RW - T9r on
the aged part and on the excess against the 1.0 m bar of PREREG_L2_BS; on eval first scored calls, aged and fresh apart: the readout's slope g,
Pearson and skill against the target, r = median |dv_hat| / median |dv|, mean dv_hat; the intercept b' and the training-fold skill per seed.

## Meaning (committed)
* W-LOWERS: a readout fitted where it drives lowers the aged along error with the fresh drive non-inferior, with no training. The supervision
  mask (card option 1) has a measured floor and goes to the PI first; if RW - T9r on the aged part also clears the 1.0 m bar, the card adds the
  readout itself as a candidate head.
* W-TRADES: the aged gain comes with a fresh loss, so the readout acts partly as an offset. Option 1 gets no floor from it; both options stay
  on the card with these numbers; the next CPU step is a readout fitted on every scored call, not first calls only.
* W-NO-EFFECT or W-RAISES: a linear readout of own-code h, fitted on training clips where it drives, does not lower the aged along error. The
  zero-training proxy gives option 1 no floor: the card moves the gap-carrying input (option 2) first, and option 1 keeps only its own argument
  (a head trained where it drives).
* UNRESOLVED: both stay on the card with these numbers; the next CPU step is a seed replicate of the fit (other fold rng), not more windows.
* BLOCKED: fix the failed control and re-read; no new training.

## Stated guess (HYPOTHESIS)
|b'| <= 0.3 m/s. Readout skill on eval aged first calls -0.05 to +0.05. D_A -0.3 to +0.3 m; D_F -0.1 to +0.4 m. Name W-NO-EFFECT or UNRESOLVED.

Evidence class of the result: MEASURED (CPU, T1-kin/hb0.2 logged frames, no T2 claim). The interval answers the EPISODE question only
(H-ESTIM-SEED-1): one training run per seed, one fit per seed.
