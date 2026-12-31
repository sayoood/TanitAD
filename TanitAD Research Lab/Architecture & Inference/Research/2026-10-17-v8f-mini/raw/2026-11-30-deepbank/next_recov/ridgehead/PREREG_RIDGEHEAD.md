# PREREG: does a linear readout of O's read h under T's own code, fitted on TRAINING clips, lower the aged along excess in place of the along head? (zero-training proxy for the supervision mask, MM, 2026-12-18)

Frozen before any recorded training-clip h and before any RH rollout. CPU only: no training, no GPU, no new checkpoint. It changes no name of
H-ST-BS-1, H-ST-BS4-1, H-ST-CODE-1, PREREG_HPROBE or PREREG_TRAINCLIP. Registered as H-ST-RH-1.

## Why (MEASURED, known before this file)
* `codecarry/RESULT_CODECARRY_{BS,BS4}.json` (name BLOCKED by C3, `C3_DIAG.md`): the true code hands O the logged speed 2 s ahead; with it the head reads
  g 0.25 to 0.41, with T's own code 0.03 to 0.06.
* `codecarry/RESULT_HPROBE_{BS,BS4}.json` (H-PART): a probe of h under T's own code, held out by episode ON EVAL, reads slope g 0.17 to 0.22 and skill
  0.08 to 0.13: about 4 times what the trained head reads from the same h. That probe was fitted on eval folds, so it cannot drive an eval read.
* `bsr/RESULT_BS.json`: BS lowered the aged along excess by 0.363 m against T9r (S-NO-EFFECT at the 1.0 m bar); the seed whose head spoke more lowered more.
* Question: if the head read from own-code h what h holds, would the excess fall? A readout fitted on training clips only answers it with zero training.

## Arms
* **RH_sK** (K = 0, 1) = BS_sK's checkpoint, unchanged, with ONE inference change: in `V8FMini._along_shift`, `self.along_head(h.float())` is replaced by
  the readout r_K(h) = ((h - mu_K) / sd_K) . w_K + b_K (m/s, shape [B, 1]). Every other path, input and argv value is BS's.
* **Control** = BS_sK's banked rollouts, REUSED: `next_recov/bsr/out/t1/I10BS_RR50E1P30_s{K}` (aged) and `I10BS_RR50E1_s{K}` (fresh).
* RH x {aged RR50E1P30, fresh RR50E1} x seeds 0, 1 = 4 CPU rollouts with BS's rollout argv (read from the argv.txt on disk), only the readout file, tag
  and out / log paths changed.

## Fit (numpy, before any RH rollout)
* Rows: the first scored call of each aged window of the 141 TRAINING clips frozen in `next_recov/trainclip/SELECTION.json` (1,271 windows), replayed
  with `trainclip/argv/BS_s{K}.txt` through `codecarry/codecarry.py` (recording only; its `_h.npz` gives `h_own` and `dv`). Target y = -dv
  (dv_tgt = logged speed minus own speed at NOW; sign checked against the record's own_v and logged_v, control C3).
* Ridge on h standardised by the training rows' own mean and sd (sd floor 1e-6), with intercept; lambda from 10^-2 ... 10^4 (7 values), chosen by
  out-of-fold smooth-L1 skill over 5 folds by EPISODE inside the training rows (rng 0). Refit on all training rows at the chosen lambda.
  ⛔ Nothing is fitted, chosen or scaled on an eval row.
* Written to `ridgehead/out/readout_s{K}.npz` (mu, sd, w, b, lambda, fold skills, sha256 of the h file).

## Primary
D_R = mean over (seed, window) of along_excess_w(RH) - along_excess_w(BS); aged P30, readout K, own-pose cells, decomposed exactly as `bsr/bs_read.py`
(statepart2.decompose over knots 10-29, REL_along_aged - F_along_fresh), paired by (seed, window), seeds pooled; episode-cluster bootstrap over the
141 episodes, B 2000, rng 0, 95 % percentile. Seed floor F = 0.248 m (the registered floor of PREREG_L2_BS).

## Names
| name | condition |
|---|---|
| R-LOWERS | D_R <= -0.248 m AND its interval below 0 AND both seeds' D below 0 |
| R-NO-EFFECT | the whole interval inside +/- 0.248 m |
| R-RAISES | D_R >= +0.248 m AND its interval above 0 AND both seeds' D above 0 |
| UNRESOLVED | otherwise |

## Controls (a failure makes the name BLOCKED)
* P0 this file's sha256 equals `PREREG_RIDGEHEAD.sha256`.
* C1 the swap point is the only change: with the readout replaced by a wrapper that calls BS's own `along_head`, the RH code path reproduces BS's banked
  aged dumps of seed 0 on the first 10 clips exactly (every plan and every scored cell, max abs difference 0.0).
* C2 the readout runs as fitted: at the first scored call of every eval aged window, the dv_hat the rollout used equals r_K(h) recomputed offline from the
  recorded h to 1e-4 m/s.
* C3 fit hygiene: the training and eval clip sets are disjoint (0 shared clip ids); the training target's sign equals logged minus own on every row
  (max abs |y - (logged_v - own_v)| <= 1e-5); lambda was chosen on training folds only (the fit log names no eval file).
* C4 RH's window keys equal BS's (aged and fresh, both seeds).
* C5 RH's rollout argv equals BS's except the readout file, tag and paths.

## Beside (names nothing)
Four families RH - BS (`bsr/bs_engine.py`; STRATEGIC in full) aged and fresh, with the fresh guard (every fresh cell separated worse is listed); RH - T9r
aged along excess against the 1.0 m bar of PREREG_L2_BS (= D_R + D_S, paired, from the same resamples); on eval first scored calls: the readout's slope g,
Pearson and skill against dv_tgt, and r = median |dv_hat| / median |dv| next to BS's head (0.143 / 0.036); the training-fold skill per seed.

## Meaning (committed)
* R-LOWERS: reading more of the gap from own-code h lowers the excess with no training. The supervision mask (card option 1) has a measured floor and
  goes to the PI first; if RH - T9r also clears the 1.0 m bar, the card adds the readout itself as a candidate head.
* R-NO-EFFECT or R-RAISES: reading more of the gap from h at this size does not lower the excess. The card moves the gap-carrying input (option 2) first,
  and the mask arm keeps only its own argument (a head trained where it drives).
* UNRESOLVED: both stay on the card, with these numbers; the next CPU step is a seed replicate of the fit (other fold rng), not more windows.

## Stated guess (HYPOTHESIS)
Readout on eval: g 0.08 to 0.20, r 0.15 to 0.40. D_R -0.4 to 0.0 m. Name UNRESOLVED or R-NO-EFFECT; fresh guard: no fresh cell separated worse.
